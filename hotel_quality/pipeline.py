from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from hotel_quality.active_learning import build_active_learning_queue
from hotel_quality.aggregation import aggregate_attribute_scores, assign_tiers
from hotel_quality.attributes import detect_attributes
from hotel_quality.config import PipelineConfig
from hotel_quality.data import load_reviews
from hotel_quality.fairness import build_fairness_report
from hotel_quality.features import FeatureBackend
from hotel_quality.labeling import weak_sentiment_label
from hotel_quality.preprocessing import clean_text, split_sentences
from hotel_quality.report import write_html_report
from hotel_quality.sentiment import train_sentiment_model


logger = logging.getLogger(__name__)


def build_sentence_dataset(reviews: pd.DataFrame) -> pd.DataFrame:
    logger.info("Splitting %s reviews into sentences.", len(reviews))
    rows = []
    for record in reviews.to_dict(orient="records"):
        for sentence_idx, sentence in enumerate(split_sentences(record["review_text"])):
            normalized = clean_text(sentence)
            if not normalized:
                continue
            matches = detect_attributes(normalized)
            weak = weak_sentiment_label(normalized, record["rating"])
            rows.append(
                {
                    "hotel_id": record["hotel_id"],
                    "hotel_id_source": record["hotel_id_source"],
                    "hotel_category": record["hotel_category"],
                    "hotel_geography": record["hotel_geography"],
                    "review_id": record["review_id"],
                    "sentence_id": f"{record['review_id']}_S{sentence_idx + 1:02d}",
                    "sentence": normalized,
                    "rating": record["rating"],
                    "detected_attributes": ",".join(match.attribute for match in matches),
                    "weak_sentiment": weak.sentiment,
                    "weak_confidence": weak.confidence,
                    "weak_reason": weak.reason,
                }
            )
    sentences = pd.DataFrame(rows)
    with_attributes = 0
    if not sentences.empty:
        with_attributes = int((sentences["detected_attributes"] != "").sum())
    logger.info(
        "Built %s sentence rows; %s mention at least one target attribute.",
        len(sentences),
        with_attributes,
    )
    return sentences


def generate_signals(sentences: pd.DataFrame, model) -> pd.DataFrame:
    logger.info("Generating structured attribute/sentiment signals.")
    rows = []
    for record in sentences.to_dict(orient="records"):
        matches = detect_attributes(record["sentence"])
        if not matches:
            continue
        sentiment = model.predict_one(record["sentence"], record["rating"])
        for match in matches:
            confidence = round(float((sentiment.confidence + match.confidence) / 2), 4)
            rows.append(
                {
                    "hotel_id": record["hotel_id"],
                    "hotel_id_source": record["hotel_id_source"],
                    "hotel_category": record["hotel_category"],
                    "hotel_geography": record["hotel_geography"],
                    "review_id": record["review_id"],
                    "sentence_id": record["sentence_id"],
                    "sentence": record["sentence"],
                    "rating": record["rating"],
                    "attribute": match.attribute,
                    "matched_terms": ",".join(match.matched_terms),
                    "sentiment": sentiment.sentiment,
                    "confidence_score": confidence,
                    "sentiment_source": sentiment.source,
                }
            )
    signals = pd.DataFrame(rows)
    if signals.empty:
        logger.warning("No attribute signals generated from sentences.")
    else:
        logger.info(
            "Generated %s signals across %s hotels and %s attributes.",
            len(signals),
            signals["hotel_id"].nunique(),
            signals["attribute"].nunique(),
        )
    return signals


def make_review_predictions(reviews: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    if signals.empty:
        logger.warning("Skipping review-level prediction pivot because signals are empty.")
        return reviews.copy()

    pivot = (
        signals.assign(value=signals["sentiment"].map({"positive": 1, "neutral": 0, "negative": -1}).fillna(0))
        .groupby(["review_id", "attribute"])["value"]
        .mean()
        .unstack(fill_value=0)
        .reset_index()
    )
    rename = {
        column: f"{column}_prediction"
        for column in pivot.columns
        if column != "review_id"
    }
    pivot = pivot.rename(columns=rename)
    return reviews.merge(pivot, on="review_id", how="left").fillna(0)


def run_pipeline(
    input_path: str | Path,
    config: PipelineConfig | None = None,
    output_dir: str | Path | None = None,
    backend: FeatureBackend | None = None,
) -> dict[str, Path]:
    config = (config or PipelineConfig()).with_output_dir(output_dir)
    logger.info("Starting hotel quality pipeline.")
    logger.info("Input=%s output_dir=%s", input_path, config.output.output_dir)
    output = config.output.output_dir
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / config.output.model_dir_name
    model_dir.mkdir(parents=True, exist_ok=True)

    reviews = load_reviews(
        input_path=input_path,
        review_col=config.review_col,
        rating_col=config.rating_col,
        hotel_id_col=config.hotel_id_col,
        category_col=config.category_col,
        geography_col=config.geography_col,
        synthetic_group_size=config.synthetic_group_size,
    )
    logger.info(
        "Loaded %s reviews across %s hotels using hotel_id_source=%s.",
        len(reviews),
        reviews["hotel_id"].nunique(),
        ",".join(sorted(reviews["hotel_id_source"].unique())),
    )
    sentences = build_sentence_dataset(reviews)
    if sentences.empty:
        logger.error("No usable sentences found in input reviews.")
        raise ValueError("No usable sentences found in input reviews.")

    logger.info("Training sentiment model from weak labels.")
    model = train_sentiment_model(
        sentences["sentence"].tolist(),
        sentences["weak_sentiment"].tolist(),
        minilm_model_name=config.minilm_model_name,
        backend=backend,
    )
    signals = generate_signals(sentences, model)
    logger.info("Aggregating attribute scores with min_attribute_evidence=%s.", config.min_attribute_evidence)
    attribute_scores = aggregate_attribute_scores(
        signals,
        min_attribute_evidence=config.min_attribute_evidence,
    )
    logger.info("Assigning tiers with min_total_evidence=%s.", config.min_total_evidence)
    tiers = assign_tiers(attribute_scores, signals, min_total_evidence=config.min_total_evidence)
    review_predictions = make_review_predictions(reviews, signals)
    logger.info("Building active learning queue with limit=%s.", config.active_learning_limit)
    active_learning = build_active_learning_queue(signals, limit=config.active_learning_limit)
    logger.info("Running fairness audit across available hotel metadata.")
    fairness_report = build_fairness_report(reviews, tiers)

    paths = {
        "sentence_signals": output / config.output.sentence_signals_file,
        "hotel_attribute_scores": output / config.output.hotel_attribute_scores_file,
        "hotel_tiers": output / config.output.hotel_tiers_file,
        "review_predictions": output / config.output.review_predictions_file,
        "labeled_sentence_sample": output / config.output.labeled_sentence_sample_file,
        "active_learning_queue": output / config.output.active_learning_file,
        "fairness_report": output / config.output.fairness_report_file,
        "ui_report": output / config.output.ui_report_file,
        "sentiment_model": model_dir / config.output.sentiment_model_file,
    }

    logger.info("Writing artifacts to %s.", output)
    signals.to_csv(paths["sentence_signals"], index=False)
    attribute_scores.to_csv(paths["hotel_attribute_scores"], index=False)
    tiers.to_csv(paths["hotel_tiers"], index=False)
    review_predictions.to_csv(paths["review_predictions"], index=False)
    sentences.head(250).to_csv(paths["labeled_sentence_sample"], index=False)
    active_learning.to_csv(paths["active_learning_queue"], index=False)
    fairness_report.to_csv(paths["fairness_report"], index=False)
    write_html_report(tiers, fairness_report, paths["ui_report"])
    joblib.dump(model, paths["sentiment_model"])
    logger.info("Pipeline complete. Wrote %s artifacts.", len(paths))

    return paths
