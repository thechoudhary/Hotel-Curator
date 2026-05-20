from __future__ import annotations

import json

import pandas as pd

from hotel_quality.attributes import ATTRIBUTES


SENTIMENT_VALUE = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}


def aggregate_attribute_scores(signals: pd.DataFrame, min_attribute_evidence: int = 2) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame(
            columns=[
                "hotel_id",
                "attribute",
                "evidence_count",
                "positive_count",
                "negative_count",
                "neutral_count",
                "attribute_score",
                "low_evidence",
            ]
        )

    rows = []
    grouped = signals.groupby(["hotel_id", "attribute"], dropna=False)
    for (hotel_id, attribute), group in grouped:
        values = group["sentiment"].map(SENTIMENT_VALUE).fillna(0.0)
        weights = group["confidence_score"].clip(lower=0.05, upper=1.0)
        weighted = float((values * weights).sum() / weights.sum()) if float(weights.sum()) else 0.0
        normalized = round((weighted + 1.0) / 2.0, 4)

        rows.append(
            {
                "hotel_id": hotel_id,
                "attribute": attribute,
                "evidence_count": int(len(group)),
                "positive_count": int((group["sentiment"] == "positive").sum()),
                "negative_count": int((group["sentiment"] == "negative").sum()),
                "neutral_count": int((group["sentiment"] == "neutral").sum()),
                "attribute_score": normalized,
                "low_evidence": len(group) < min_attribute_evidence,
            }
        )

    return pd.DataFrame(rows)


def assign_tiers(
    attribute_scores: pd.DataFrame,
    signals: pd.DataFrame,
    min_total_evidence: int = 5,
) -> pd.DataFrame:
    if attribute_scores.empty:
        return pd.DataFrame()

    rows = []
    for hotel_id, group in attribute_scores.groupby("hotel_id"):
        total_evidence = int(group["evidence_count"].sum())
        enough = group[~group["low_evidence"]]
        if total_evidence < min_total_evidence or enough.empty:
            overall = None
            tier = "Insufficient Evidence"
        else:
            overall = round(float(enough["attribute_score"].mean()), 4)
            min_attr = float(enough["attribute_score"].min())
            if overall >= 0.85 and min_attr >= 0.65:
                tier = "Elite"
            elif overall >= 0.70:
                tier = "Superior"
            elif overall >= 0.55:
                tier = "Premium"
            else:
                tier = "Fail"

        hotel_signals = signals[signals["hotel_id"] == hotel_id].copy()
        hotel_signals["impact"] = hotel_signals["sentiment"].map({"positive": 1, "neutral": 0, "negative": -1}).fillna(0)
        hotel_signals["rank_value"] = hotel_signals["impact"].abs() * hotel_signals["confidence_score"]
        evidence = (
            hotel_signals.sort_values(["rank_value", "confidence_score"], ascending=False)
            .head(5)[["sentence", "attribute", "sentiment", "confidence_score"]]
            .to_dict(orient="records")
        )

        score_map = {
            attribute: None
            for attribute in ATTRIBUTES
        }
        score_map.update(
            {
                row["attribute"]: float(row["attribute_score"])
                for row in group.to_dict(orient="records")
            }
        )

        rows.append(
            {
                "hotel_id": hotel_id,
                "overall_score": overall,
                "tier": tier,
                "total_evidence_count": total_evidence,
                "attribute_scores_json": json.dumps(score_map, sort_keys=True),
                "top_evidence_json": json.dumps(evidence, ensure_ascii=True),
            }
        )

    return pd.DataFrame(rows).sort_values(["tier", "hotel_id"]).reset_index(drop=True)

