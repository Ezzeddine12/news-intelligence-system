from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import nltk
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


RISK_LABELS = ("Low", "Medium", "High")
DEFAULT_TOPIC_RISK_LEVELS: dict[int, float] = {
    0: 0.5,
    1: 0.5,
    2: 0.5,
    3: 0.5,
    4: 0.5,
    5: 0.5,
    6: 0.5,
    7: 0.5,
}


@dataclass(frozen=True)
class SeverityWeights:
    """Weights used to combine misinformation severity signals."""

    model_confidence: float = 0.5
    sentiment_polarity: float = 0.2
    topic_risk: float = 0.3

    def normalized(self) -> "SeverityWeights":
        total = self.model_confidence + self.sentiment_polarity + self.topic_risk
        if total <= 0:
            raise ValueError("Severity weights must sum to a positive value.")
        return SeverityWeights(
            model_confidence=self.model_confidence / total,
            sentiment_polarity=self.sentiment_polarity / total,
            topic_risk=self.topic_risk / total,
        )


def download_sentiment_resources() -> None:
    """Download NLTK sentiment resources if needed."""
    nltk.download("vader_lexicon", quiet=True)


def sentiment_polarity_score(text: str) -> dict:
    """Return VADER sentiment scores for an article."""
    download_sentiment_resources()
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(str(text))
    return {
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "positive": scores["pos"],
        "compound": scores["compound"],
        "risk_component": abs(scores["compound"]),
    }


def normalize_confidence(confidence: float | None, predicted_label=None) -> float:
    """Convert model confidence into a misinformation risk component."""
    if confidence is None:
        return 0.5

    confidence = max(0.0, min(float(confidence), 1.0))
    label = str(predicted_label).lower()
    if label in {"fake", "0", "false"}:
        return confidence
    if label in {"real", "1", "true"}:
        return 1.0 - confidence
    return confidence


def topic_risk_score(
    topic_id: int | None,
    topic_risk_levels: Mapping[int, float] | None = None,
) -> float:
    """Return a normalized topic category risk score."""
    if topic_id is None:
        return 0.5

    risk_levels = topic_risk_levels or DEFAULT_TOPIC_RISK_LEVELS
    return max(0.0, min(float(risk_levels.get(int(topic_id), 0.5)), 1.0))


def risk_label(score: float) -> str:
    """Map a severity score to Low, Medium, or High risk."""
    if score < 0.34:
        return "Low"
    if score < 0.67:
        return "Medium"
    return "High"


def score_misinformation_severity(
    text: str,
    model_confidence: float | None,
    predicted_label=None,
    topic_id: int | None = None,
    topic_risk_levels: Mapping[int, float] | None = None,
    weights: SeverityWeights | None = None,
) -> dict:
    """Score misinformation severity from confidence, sentiment, and topic risk."""
    weights = (weights or SeverityWeights()).normalized()
    sentiment = sentiment_polarity_score(text)
    confidence_component = normalize_confidence(model_confidence, predicted_label=predicted_label)
    topic_component = topic_risk_score(topic_id, topic_risk_levels=topic_risk_levels)

    score = (
        weights.model_confidence * confidence_component
        + weights.sentiment_polarity * sentiment["risk_component"]
        + weights.topic_risk * topic_component
    )

    return {
        "risk_label": risk_label(score),
        "risk_score": round(float(score), 4),
        "components": {
            "model_confidence": round(confidence_component, 4),
            "sentiment_polarity": round(sentiment["risk_component"], 4),
            "topic_risk": round(topic_component, 4),
        },
        "sentiment": sentiment,
        "topic_id": topic_id,
        "weights": {
            "model_confidence": weights.model_confidence,
            "sentiment_polarity": weights.sentiment_polarity,
            "topic_risk": weights.topic_risk,
        },
    }


def score_dataframe(
    df: pd.DataFrame,
    text_column: str = "text",
    confidence_column: str = "confidence",
    prediction_column: str = "prediction",
    topic_column: str = "dominant_topic",
    topic_risk_levels: Mapping[int, float] | None = None,
) -> pd.DataFrame:
    """Add misinformation severity scores to a dataframe."""
    required_columns = [text_column, confidence_column, prediction_column]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    scored_df = df.copy()
    results = scored_df.apply(
        lambda row: score_misinformation_severity(
            text=row[text_column],
            model_confidence=row[confidence_column],
            predicted_label=row[prediction_column],
            topic_id=row[topic_column] if topic_column in scored_df.columns else None,
            topic_risk_levels=topic_risk_levels,
        ),
        axis=1,
    )

    scored_df["misinformation_risk"] = results.apply(lambda value: value["risk_label"])
    scored_df["misinformation_risk_score"] = results.apply(lambda value: value["risk_score"])
    scored_df["severity_components"] = results.apply(lambda value: value["components"])
    return scored_df
