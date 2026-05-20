from __future__ import annotations

from dataclasses import dataclass


POSITIVE_WORDS = {
    "clean",
    "spotless",
    "fresh",
    "friendly",
    "helpful",
    "warm",
    "excellent",
    "great",
    "fast",
    "perfectly",
    "quiet",
    "spacious",
    "comfortable",
    "quick",
    "usable",
}

NEGATIVE_WORDS = {
    "dirty",
    "filthy",
    "stained",
    "stain",
    "slow",
    "dropped",
    "ignored",
    "rude",
    "bad",
    "smelled",
    "smell",
    "noisy",
    "loud",
    "tiny",
    "small",
    "cramped",
    "thin",
    "difficult",
}

NEGATIONS = {"not", "never", "no", "hardly", "barely"}


@dataclass(frozen=True)
class WeakLabel:
    sentiment: str
    confidence: float
    reason: str


def weak_sentiment_label(sentence: str, rating: float | int | None = None) -> WeakLabel:
    tokens = [token.strip(".,!?;:\"'()[]").lower() for token in sentence.split()]
    tokens = [token for token in tokens if token]

    positive = 0
    negative = 0
    for i, token in enumerate(tokens):
        negated = any(prev in NEGATIONS for prev in tokens[max(0, i - 3) : i])
        if token in POSITIVE_WORDS:
            negative += 1 if negated else 0
            positive += 0 if negated else 1
        if token in NEGATIVE_WORDS:
            positive += 1 if negated else 0
            negative += 0 if negated else 1

    if positive > negative:
        return WeakLabel("positive", min(0.9, 0.62 + 0.08 * (positive - negative)), "lexicon")
    if negative > positive:
        return WeakLabel("negative", min(0.9, 0.62 + 0.08 * (negative - positive)), "lexicon")

    if rating is not None:
        if rating >= 4:
            return WeakLabel("positive", 0.52, "rating_fallback")
        if rating <= 2:
            return WeakLabel("negative", 0.52, "rating_fallback")

    return WeakLabel("neutral", 0.5, "default")

