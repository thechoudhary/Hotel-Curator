from __future__ import annotations

import pandas as pd


def build_active_learning_queue(signals: pd.DataFrame, limit: int = 50) -> pd.DataFrame:
    columns = [
        "priority_rank",
        "priority_score",
        "why_label_next",
        "hotel_id",
        "review_id",
        "sentence_id",
        "sentence",
        "attribute",
        "predicted_sentiment",
        "confidence_score",
        "rating",
    ]
    if signals.empty:
        return pd.DataFrame(columns=columns)

    queue = signals.copy()
    queue["predicted_sentiment"] = queue["sentiment"]
    queue["uncertainty"] = 1.0 - (queue["confidence_score"] - 0.5).abs().clip(0, 0.5) * 2.0
    attribute_counts = queue["attribute"].value_counts()
    queue["attribute_rarity"] = queue["attribute"].map(lambda attr: 1.0 / float(attribute_counts[attr]))
    queue["rating_disagreement"] = (
        ((queue["rating"] >= 4) & (queue["sentiment"] == "negative"))
        | ((queue["rating"] <= 2) & (queue["sentiment"] == "positive"))
    ).astype(float)
    queue["low_confidence"] = (queue["confidence_score"] < 0.65).astype(float)
    queue["priority_score"] = (
        0.45 * queue["uncertainty"]
        + 0.25 * queue["low_confidence"]
        + 0.20 * queue["rating_disagreement"]
        + 0.10 * queue["attribute_rarity"]
    ).round(4)

    def explain(row: pd.Series) -> str:
        reasons = []
        if row["confidence_score"] < 0.65:
            reasons.append("low model confidence")
        if row["rating_disagreement"]:
            reasons.append("sentence sentiment conflicts with overall rating")
        if row["attribute_rarity"] >= queue["attribute_rarity"].quantile(0.75):
            reasons.append(f"underrepresented attribute: {row['attribute']}")
        if not reasons:
            reasons.append("near decision boundary; useful for calibration")
        return "; ".join(reasons)

    queue["why_label_next"] = queue.apply(explain, axis=1)
    queue = queue.sort_values(["priority_score", "confidence_score"], ascending=[False, True]).head(limit).copy()
    queue["priority_rank"] = range(1, len(queue) + 1)

    return queue[
        [
            "priority_rank",
            "priority_score",
            "why_label_next",
            "hotel_id",
            "review_id",
            "sentence_id",
            "sentence",
            "attribute",
            "predicted_sentiment",
            "confidence_score",
            "rating",
        ]
    ]
