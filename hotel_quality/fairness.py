from __future__ import annotations

import pandas as pd


def build_fairness_report(reviews: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dimension",
        "group",
        "hotel_count",
        "review_count",
        "avg_overall_score",
        "fail_rate",
        "insufficient_evidence_rate",
        "tier_distribution",
        "audit_note",
    ]
    if tiers.empty:
        return pd.DataFrame(columns=columns)

    hotel_metadata = (
        reviews[["hotel_id", "hotel_category", "hotel_geography", "review_id"]]
        .groupby(["hotel_id", "hotel_category", "hotel_geography"], dropna=False)
        .agg(review_count=("review_id", "count"))
        .reset_index()
    )
    audit_base = tiers.merge(hotel_metadata, on="hotel_id", how="left")
    reports = []

    for dimension, source_col in [
        ("hotel_category", "hotel_category"),
        ("hotel_geography", "hotel_geography"),
    ]:
        if source_col not in audit_base.columns or audit_base[source_col].isna().all():
            reports.append(
                {
                    "dimension": dimension,
                    "group": "UNAVAILABLE",
                    "hotel_count": 0,
                    "review_count": int(reviews["review_id"].nunique()),
                    "avg_overall_score": None,
                    "fail_rate": None,
                    "insufficient_evidence_rate": None,
                    "tier_distribution": "{}",
                    "audit_note": f"No {dimension} metadata found; pass the column in config/CLI to audit this dimension.",
                }
            )
            continue

        grouped = audit_base.assign(**{source_col: audit_base[source_col].fillna("UNKNOWN")}).groupby(source_col)
        for group_name, group in grouped:
            tier_distribution = group["tier"].value_counts(normalize=True).round(4).to_dict()
            reports.append(
                {
                    "dimension": dimension,
                    "group": group_name,
                    "hotel_count": int(group["hotel_id"].nunique()),
                    "review_count": int(group["review_count"].sum()),
                    "avg_overall_score": round(float(group["overall_score"].dropna().mean()), 4)
                    if group["overall_score"].notna().any()
                    else None,
                    "fail_rate": round(float((group["tier"] == "Fail").mean()), 4),
                    "insufficient_evidence_rate": round(
                        float((group["tier"] == "Insufficient Evidence").mean()),
                        4,
                    ),
                    "tier_distribution": str(tier_distribution),
                    "audit_note": "Compare score/tier gaps across groups; investigate large gaps before using tiers operationally.",
                }
            )

    return pd.DataFrame(reports, columns=columns)
