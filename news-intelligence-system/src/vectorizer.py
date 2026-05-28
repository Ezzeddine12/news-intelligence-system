from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


VectorizerMethod = Literal["tfidf", "sentence_transformer"]


def build_tfidf_vectorizer(
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer for news text."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
    )


class SentenceTransformerVectorizer:
    """Feature extractor backed by a pretrained sentence-transformer model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.model = None

    def _load_model(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers to use embedding features: "
                    "pip install sentence-transformers"
                ) from exc
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def fit(self, texts: list[str], y=None):
        """Keep a scikit-learn-style API; pretrained embeddings do not need fitting."""
        self._load_model()
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        """Encode texts into dense sentence embedding vectors."""
        model = self._load_model()
        return model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )

    def fit_transform(self, texts: list[str], y=None) -> np.ndarray:
        """Encode training texts into dense sentence embedding vectors."""
        return self.fit(texts, y).transform(texts)


def build_sentence_transformer_vectorizer(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> SentenceTransformerVectorizer:
    """Create a pretrained sentence-transformer feature extractor."""
    return SentenceTransformerVectorizer(
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )


def fit_transform_text(vectorizer, texts: list[str]):
    """Fit a vectorizer and transform training texts."""
    return vectorizer.fit_transform(texts)


def transform_text(vectorizer, texts: list[str]):
    """Transform texts with a fitted vectorizer."""
    return vectorizer.transform(texts)


def vectorize_train_test(
    train_texts: list[str],
    test_texts: list[str],
    method: VectorizerMethod = "tfidf",
    **kwargs,
):
    """Return vectorized train/test matrices and the fitted feature extractor."""
    if method == "tfidf":
        vectorizer = build_tfidf_vectorizer(**kwargs)
    elif method == "sentence_transformer":
        vectorizer = build_sentence_transformer_vectorizer(**kwargs)
    else:
        raise ValueError("method must be either 'tfidf' or 'sentence_transformer'")

    x_train = fit_transform_text(vectorizer, list(train_texts))
    x_test = transform_text(vectorizer, list(test_texts))
    return x_train, x_test, vectorizer
