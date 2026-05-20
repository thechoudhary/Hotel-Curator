# Hotel Review Quality Pipeline

End-to-end ML/NLP pipeline for turning hotel review text into structured hotel quality attributes, explainable evidence, and hotel-level quality tiers.

The project is designed for the TripAdvisor Hotel Reviews Kaggle dataset, whose typical columns are:

| Review | Rating |
| --- | --- |
| nice hotel | 4 |
| ok nothing special | 2 |

Because the Kaggle file does not include `hotel_id`, the pipeline can create synthetic hotel groups deterministically.

## What It Does

1. Cleans and sentence-splits reviews.
2. Detects hotel attributes mentioned in each sentence:
   - cleanliness
   - wifi_quality
   - staff_service
   - noise_level
   - room_size
3. Predicts sentiment for each attribute mention.
4. Emits structured review-level signals:

```json
{
  "hotel_id": "H0001",
  "review_id": "R000001",
  "sentence": "wifi was slow",
  "attribute": "wifi_quality",
  "sentiment": "negative",
  "confidence_score": 0.84
}
```

5. Aggregates signals into hotel attribute scores.
6. Handles low-evidence hotels explicitly.
7. Assigns quality tiers: `Elite`, `Superior`, `Premium`, `Fail`, or `Insufficient Evidence`.
8. Stores top evidence sentences for explainability.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m scripts.run_pipeline --input data/sample_reviews.csv --output-dir artifacts_sample
```

Outputs:

- `artifacts_sample/pipeline.log`
- `artifacts_sample/sentence_signals.csv`
- `artifacts_sample/hotel_attribute_scores.csv`
- `artifacts_sample/hotel_tiers.csv`
- `artifacts_sample/review_predictions.csv`
- `artifacts_sample/labeled_sentence_sample.csv`
- `artifacts_sample/active_learning_queue.csv`
- `artifacts_sample/fairness_report.csv`
- `artifacts_sample/hotel_quality_report.html`
- `artifacts_sample/models/sentiment_model.joblib`

## Using Kaggle Data

Download the TripAdvisor Hotel Reviews CSV from Kaggle and run:

```bash
python -m scripts.run_pipeline --input path/to/tripadvisor_hotel_reviews.csv --output-dir artifacts_kaggle
```

If your columns are named differently:

```bash
python -m scripts.run_pipeline \
  --input path/to/reviews.csv \
  --review-col Review \
  --rating-col Rating \
  --output-dir artifacts_kaggle
```

## Logging

The CLI writes stage-level logs to the console and to `<output-dir>/pipeline.log` by default:

```bash
python -m scripts.run_pipeline --input data/sample_reviews.csv --log-level DEBUG
```

To choose a specific log path:

```bash
python -m scripts.run_pipeline --input data/sample_reviews.csv --log-file logs/pipeline.log
```

## Synthetic Hotel Grouping

The source data has no hotel identifier. By default, reviews are grouped into deterministic synthetic hotels in batches of 25 rows. This default lives in [hotel_quality/config.py](hotel_quality/config.py):

```bash
python -m scripts.run_pipeline --input data/sample_reviews.csv --synthetic-group-size 25
```

This is a methodology demo, not a claim that the Kaggle rows truly belong to those hotels. If you later have real hotel IDs, pass `--hotel-id-col hotel_id`.

## Modeling Approach

This repo intentionally avoids overengineering.

- Attribute extraction uses transparent keyword/rule matching.
- Sentiment labels are weakly generated from sentence text and review rating.
- A scikit-learn sentiment classifier is trained on the weak labels.
- Sentence embeddings use MiniLM only: `sentence-transformers/all-MiniLM-L6-v2`.
- The MiniLM model name also lives in [hotel_quality/config.py](hotel_quality/config.py).
- First run may download the MiniLM model if it is not already cached.

## Configuration

Defaults for output folder, artifact file names, synthetic group size, evidence thresholds, and the MiniLM model name are centralized in [hotel_quality/config.py](hotel_quality/config.py).

The CLI can still override operational values such as `--output-dir`, `--synthetic-group-size`, `--min-attribute-evidence`, and `--min-total-evidence`, but the defaults are no longer embedded in the runner.

## Minimal UI

Each run writes `hotel_quality_report.html`, a static report showing hotel tiers with clickable evidence sentences. Open the file from the output directory in a browser.

## Active Learning

Each run writes `active_learning_queue.csv`, ranking examples that should be labeled next. The queue prioritizes:

- low-confidence predictions
- sentiment that conflicts with the overall review rating
- underrepresented attributes
- sentences near the decision boundary

The `why_label_next` column explains the reason for each suggested label.

## Bias / Fairness Pass

Each run writes `fairness_report.csv`. If your data has hotel category or geography columns, pass them explicitly:

```bash
python -m scripts.run_pipeline \
  --input data/reviews.csv \
  --category-col property_type \
  --geography-col city
```

If those columns are missing, the report records that the audit could not be completed for that dimension instead of silently pretending fairness was checked.

## Optional FastAPI

Start the local JSON UI and API:

```bash
python -m uvicorn hotel_quality.api:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

Paste JSON into the page and click `Analyze`. You can paste either an array:

```json
[
  {"review": "The room was spotless but the wifi was slow.", "rating": 4}
]
```

or an object:

```json
{
  "reviews": [
    {
      "hotel_id": "H100",
      "hotel_category": "business",
      "hotel_geography": "Mumbai",
      "review": "The room was spotless but the wifi was slow.",
      "rating": 4
    }
  ]
}
```

The page renders hotel tiers, clickable evidence, active-learning examples, and the fairness report. The same payload can be sent directly to `POST /analyze`.

## Project Layout

```text
hotel_quality/
  aggregation.py      # hotel scoring and tiering
  api.py              # optional FastAPI endpoint
  attributes.py       # attribute keyword rules
  config.py           # centralized defaults and artifact names
  data.py             # input loading and synthetic hotel IDs
  features.py         # MiniLM feature extraction
  labeling.py         # weak supervision
  pipeline.py         # orchestration
  preprocessing.py    # cleaning and sentence splitting
  sentiment.py        # model training/inference
scripts/
  run_pipeline.py
data/
  sample_reviews.csv
tests/
```

## Development

```bash
pytest
```
