from __future__ import annotations

import numpy as np
import pandas as pd

from hotel_quality.aggregation import aggregate_attribute_scores, assign_tiers
from hotel_quality.attributes import detect_attributes
from hotel_quality.config import OutputConfig, PipelineConfig
from hotel_quality.labeling import weak_sentiment_label
from hotel_quality.pipeline import run_pipeline


class DummyMiniLMBackend:
    def fit_transform(self, texts: list[str]):
        return self.transform(texts)

    def transform(self, texts: list[str]):
        rows = []
        for text in texts:
            lower = text.lower()
            rows.append(
                [
                    float(len(lower)),
                    float("clean" in lower or "spotless" in lower),
                    float("dirty" in lower or "slow" in lower or "noisy" in lower),
                    float("staff" in lower or "service" in lower),
                ]
            )
        return np.array(rows)


def test_attribute_detection_maps_wifi_and_cleanliness() -> None:
    matches = detect_attributes("The room was spotless but the wifi was slow.")
    attributes = {match.attribute for match in matches}
    assert "cleanliness" in attributes
    assert "wifi_quality" in attributes


def test_weak_label_handles_negative_sentence() -> None:
    label = weak_sentiment_label("The bathroom was dirty and noisy.", rating=1)
    assert label.sentiment == "negative"
    assert label.confidence > 0.6


def test_aggregation_assigns_insufficient_evidence() -> None:
    signals = pd.DataFrame(
        [
            {
                "hotel_id": "H1",
                "attribute": "cleanliness",
                "sentiment": "positive",
                "confidence_score": 0.8,
                "sentence": "Clean room.",
            }
        ]
    )
    scores = aggregate_attribute_scores(signals)
    tiers = assign_tiers(scores, signals, min_total_evidence=5)
    assert tiers.loc[0, "tier"] == "Insufficient Evidence"


def test_pipeline_runs_on_sample(tmp_path) -> None:
    output_dir = tmp_path / "artifacts"
    config = PipelineConfig(
        synthetic_group_size=4,
        output=OutputConfig(output_dir=output_dir),
    )
    paths = run_pipeline("data/sample_reviews.csv", config=config, backend=DummyMiniLMBackend())
    assert paths["sentence_signals"].exists()
    assert paths["hotel_tiers"].exists()
    tiers = pd.read_csv(paths["hotel_tiers"])
    assert not tiers.empty
