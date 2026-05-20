# Hotel Quality Attribute Pipeline Writeup

## Problem Framing

The goal is not simply to classify review ratings. The useful product is a structured hotel-quality record that explains why a hotel is good or bad across specific attributes. A five-star review that says "friendly staff but tiny room" should produce separate signals for staff service and room size.

The input dataset contains review text and overall rating but no hotel ID. This creates an unavoidable limitation: hotel-level aggregation must either use real hotel IDs from another source or synthetic grouping. This repo supports both, and marks synthetic IDs with `hotel_id_source = synthetic`.

## Pipeline Design

### 1. Preprocessing

Reviews are normalized with conservative text cleaning:

- remove repeated whitespace
- normalize common punctuation
- preserve useful negations such as "not", "never", and "no"
- split text into sentences

Sentence-level processing matters because attributes often have different polarity in the same review:

> The room was spotless. The wifi was slow.

Review-level sentiment would blur those signals.

### 2. Attribute Extraction

Attribute extraction is rule-based. This is deliberate: for a small, known attribute set, transparent rules are often easier to audit than a black-box classifier.

Examples:

- `spotless`, `dirty`, `bathroom`, `clean` -> `cleanliness`
- `wifi`, `wi-fi`, `internet` -> `wifi_quality`
- `staff`, `front desk`, `reception` -> `staff_service`
- `quiet`, `noisy`, `thin walls` -> `noise_level`
- `room size`, `spacious`, `tiny`, `cramped` -> `room_size`

A sentence may map to multiple attributes.

### 3. Weak Sentiment Labeling

The project uses weak supervision to create a labeled sentence dataset. Labels combine:

- attribute-specific positive and negative lexicons
- generic sentiment words
- simple negation handling
- review rating as a weak fallback

This is not meant to be perfect. It is meant to produce a bootstrap dataset that can be inspected, corrected, and improved.

### 4. Model Training

The model is:

- MiniLM sentence embeddings from `sentence-transformers/all-MiniLM-L6-v2`
- `LogisticRegression`

MiniLM is the only embedding path. This makes the modeling choice explicit and avoids maintaining two parallel feature strategies. The tradeoff is operational: a fresh environment must have `sentence-transformers` installed and must be able to load or download the MiniLM model.

The classifier predicts:

- `positive`
- `negative`
- `neutral`

Confidence is the predicted class probability. When the training data is too small for a robust classifier, the pipeline falls back to weak labels with rule-derived confidence.

### 5. Structured Signals

Each attribute sentence becomes a row:

| Field | Meaning |
| --- | --- |
| `hotel_id` | real ID if provided, otherwise synthetic |
| `review_id` | deterministic row-level ID |
| `sentence` | evidence sentence |
| `attribute` | detected hotel attribute |
| `sentiment` | positive, negative, or neutral |
| `confidence_score` | model/rule confidence |

### 6. Aggregation

For each hotel and attribute:

```text
attribute_score = weighted average sentiment value
positive = +1
neutral = 0
negative = -1
weight = confidence_score
normalized_score = (attribute_score + 1) / 2
```

This yields a 0 to 1 quality score per attribute.

The hotel overall score is the mean of attribute scores with enough evidence. Hotels below the evidence threshold are assigned `Insufficient Evidence`.

### 7. Tier Assignment

Default thresholds:

- `Elite`: score >= 0.85 and no major weak attribute
- `Superior`: score >= 0.70
- `Premium`: score >= 0.55
- `Fail`: score < 0.55
- `Insufficient Evidence`: too few total signals

The tier is explainable because it stores:

- overall score
- per-attribute scores
- evidence count
- positive and negative evidence sentences

### 8. Minimal UI

The pipeline writes a static HTML report, `hotel_quality_report.html`, that shows hotel tier cards and clickable evidence sentences. It is intentionally file-based so the repo does not need a frontend build system.

### 9. Active Learning

The active learning queue answers: "Which examples should be labeled next, and why?"

It ranks sentence-attribute predictions using:

- uncertainty around the confidence score
- low absolute confidence
- disagreement between predicted sentence sentiment and overall review rating
- underrepresented attributes

The output is `active_learning_queue.csv`, with a `why_label_next` column that makes the selection auditable.

### 10. Bias / Fairness Pass

The fairness report compares tier and score behavior across hotel category and geography metadata when those columns are available. It reports hotel count, review count, average score, fail rate, insufficient-evidence rate, and tier distribution.

If category/geography columns are not present, the report explicitly says the audit is unavailable for that dimension. This is important: lack of metadata should not be mistaken for lack of bias.

## Engineering Tradeoffs

### Why Rules Plus ML?

Pure rules are easy to explain but brittle. Pure ML needs labels and can be opaque. This repo uses rules to bootstrap labels and a lightweight classifier to generalize across text variation.

### Why Sentence-Level Instead of Review-Level?

A review can be mixed. Sentence-level signals preserve attribute-specific explanations and avoid assigning "positive" to every attribute in a high-rated review.

### Why Explicit Low-Evidence Handling?

A hotel with one glowing sentence should not outrank a hotel with hundreds of consistent positive signals. The tiering code separates quality from confidence by requiring minimum evidence.

### Synthetic Hotel IDs

Synthetic grouping is included only because the source dataset lacks hotel IDs. It is useful for demonstrating aggregation mechanics, but real hotel IDs should be used for production.

## How To Improve

Good next steps:

- manually correct `labeled_sentence_sample.csv`
- retrain on corrected labels
- evaluate attribute extraction with a small human-labeled validation set
- tune tier thresholds with business stakeholders
