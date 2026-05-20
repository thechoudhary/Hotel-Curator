from __future__ import annotations

from pathlib import Path

import pandas as pd


COMMON_CATEGORY_COLUMNS = ("hotel_category", "category", "hotel_type", "property_type", "segment")
COMMON_GEOGRAPHY_COLUMNS = ("hotel_geography", "geography", "city", "region", "country", "location")


def _resolve_optional_column(df: pd.DataFrame, requested: str | None, candidates: tuple[str, ...]) -> str | None:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Optional metadata column not found: {requested}. Available: {list(df.columns)}")
        return requested
    lower_lookup = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]
    return None


def load_reviews(
    input_path: str | Path,
    review_col: str = "Review",
    rating_col: str = "Rating",
    hotel_id_col: str | None = None,
    category_col: str | None = None,
    geography_col: str | None = None,
    synthetic_group_size: int = 25,
) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    missing = [col for col in [review_col, rating_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Available: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "review_id": [f"R{i + 1:06d}" for i in range(len(df))],
            "review_text": df[review_col].fillna("").astype(str),
            "rating": pd.to_numeric(df[rating_col], errors="coerce").fillna(0).astype(float),
        }
    )

    if hotel_id_col and hotel_id_col in df.columns:
        out["hotel_id"] = df[hotel_id_col].fillna("UNKNOWN").astype(str)
        out["hotel_id_source"] = "provided"
    else:
        group_size = max(1, int(synthetic_group_size))
        out["hotel_id"] = [f"H{(i // group_size) + 1:04d}" for i in range(len(out))]
        out["hotel_id_source"] = "synthetic"

    resolved_category = _resolve_optional_column(df, category_col, COMMON_CATEGORY_COLUMNS)
    resolved_geography = _resolve_optional_column(df, geography_col, COMMON_GEOGRAPHY_COLUMNS)
    out["hotel_category"] = df[resolved_category].fillna("UNKNOWN").astype(str) if resolved_category else pd.NA
    out["hotel_geography"] = df[resolved_geography].fillna("UNKNOWN").astype(str) if resolved_geography else pd.NA

    return out
