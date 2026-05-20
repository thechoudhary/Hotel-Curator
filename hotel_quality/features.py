from __future__ import annotations

from typing import Protocol

import numpy as np


class FeatureBackend(Protocol):
    def fit_transform(self, texts: list[str]):
        ...

    def transform(self, texts: list[str]):
        ...


class MiniLMBackend:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.transform(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
