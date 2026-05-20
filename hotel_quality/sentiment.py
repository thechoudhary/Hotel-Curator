from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from hotel_quality.features import FeatureBackend, MiniLMBackend
from hotel_quality.labeling import weak_sentiment_label


SENTIMENTS = ["negative", "neutral", "positive"]
logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    sentiment: str
    confidence: float
    source: str


class SentimentModel:
    def __init__(self, backend: FeatureBackend, classifier: LogisticRegression | None = None):
        self.backend = backend
        self.classifier = classifier
        self.is_trained = classifier is not None

    def fit(self, texts: list[str], labels: list[str]) -> "SentimentModel":
        usable = [(text, label) for text, label in zip(texts, labels) if label in SENTIMENTS]
        unique_labels = sorted({label for _, label in usable})
        logger.info(
            "Preparing sentiment model training with %s usable labels across classes=%s",
            len(usable),
            unique_labels,
        )
        if len(usable) < 8 or len(unique_labels) < 2:
            self.is_trained = False
            logger.warning(
                "Not enough labeled data to train classifier; using weak-label fallback at inference."
            )
            return self

        x_train = self.backend.fit_transform([text for text, _ in usable])
        y_train = [label for _, label in usable]
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.classifier.fit(x_train, y_train)
        self.is_trained = True
        logger.info("Sentiment classifier trained successfully.")
        return self

    def predict_one(self, sentence: str, rating: float | int | None = None) -> SentimentResult:
        if not self.is_trained or self.classifier is None:
            weak = weak_sentiment_label(sentence, rating)
            return SentimentResult(weak.sentiment, weak.confidence, f"weak_{weak.reason}")

        features = self.backend.transform([sentence])
        prediction = self.classifier.predict(features)[0]
        if hasattr(self.classifier, "predict_proba"):
            probabilities = self.classifier.predict_proba(features)[0]
            confidence = float(np.max(probabilities))
        else:
            confidence = 0.6
        return SentimentResult(str(prediction), confidence, "model")


def train_sentiment_model(
    sentences: list[str],
    labels: list[str],
    minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    backend: FeatureBackend | None = None,
) -> SentimentModel:
    if backend is None:
        logger.info("Using MiniLM embedding model: %s", minilm_model_name)
        backend = MiniLMBackend(minilm_model_name)
    else:
        logger.info("Using provided MiniLM-compatible embedding backend.")
    return SentimentModel(backend).fit(sentences, labels)
