"""Diagnostic tool to understand why real-world news is being classified as fake."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_text
from src.vectorizer import build_tfidf_vectorizer


def get_top_features_for_prediction(
    model,
    vectorizer,
    text: str,
    top_n: int = 15,
) -> pd.DataFrame:
    """Show top TF-IDF features contributing to the prediction."""
    processed_text = preprocess_text(text)
    vector = vectorizer.transform([processed_text])

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0] if model.coef_.ndim > 1 else model.coef_

    contributions = vector.multiply(coefficients).toarray()[0]
    top_indices = np.argsort(np.abs(contributions))[-top_n:][::-1]

    return pd.DataFrame(
        {
            "feature": feature_names[top_indices],
            "tfidf_weight": vector.toarray()[0][top_indices],
            "coefficient": coefficients[top_indices],
            "contribution": contributions[top_indices],
        }
    )


def analyze_single_article(
    article_text: str,
    model_path: str | Path = "models/logistic_regression/model.joblib",
    vectorizer_path: str | Path = "models/logistic_regression/vectorizer.joblib",
) -> dict:
    """Deep-dive analysis of a single article prediction."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    from src.preprocessing import preprocess_text
    from src.models import predict_probabilities

    processed_text = preprocess_text(article_text)
    vector = vectorizer.transform([processed_text])
    prediction = model.predict(vector)[0]
    probabilities = predict_probabilities(model, vector)

    return {
        "original_text": article_text[:200] + "..." if len(article_text) > 200 else article_text,
        "processed_text": processed_text[:200] + "..." if len(processed_text) > 200 else processed_text,
        "prediction": int(prediction),
        "prediction_label": "Real" if prediction == 1 else "Fake",
        "confidence": float(probabilities[0][prediction]) if probabilities is not None else None,
        "probabilities": {
            "fake": float(probabilities[0][0]),
            "real": float(probabilities[0][1]),
        } if probabilities is not None else None,
        "top_contributing_features": get_top_features_for_prediction(
            model, vectorizer, article_text, top_n=12
        ).to_dict("records"),
    }


def compare_real_vs_fake_keywords(
    model_path: str | Path = "models/logistic_regression/model.joblib",
    vectorizer_path: str | Path = "models/logistic_regression/vectorizer.joblib",
    top_n: int = 20,
) -> dict:
    """Show which features are most predictive of Fake vs Real."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0] if model.coef_.ndim > 1 else model.coef_

    fake_indices = np.argsort(coefficients)[-top_n:][::-1]
    real_indices = np.argsort(coefficients)[:top_n]

    return {
        "top_fake_features": [
            {
                "feature": feature_names[idx],
                "coefficient": float(coefficients[idx]),
            }
            for idx in fake_indices
        ],
        "top_real_features": [
            {
                "feature": feature_names[idx],
                "coefficient": float(coefficients[idx]),
            }
            for idx in real_indices
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug and analyze model predictions.")
    parser.add_argument("--article", type=str, help="Article text to analyze")
    parser.add_argument("--show-keywords", action="store_true", help="Show top Fake vs Real keywords")
    parser.add_argument("--model-path", default="models/logistic_regression/model.joblib")
    parser.add_argument("--vectorizer-path", default="models/logistic_regression/vectorizer.joblib")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.show_keywords:
        keywords = compare_real_vs_fake_keywords(args.model_path, args.vectorizer_path)
        print("\n=== TOP KEYWORDS DRIVING 'FAKE' PREDICTIONS ===")
        for item in keywords["top_fake_features"]:
            print(f"  {item['feature']}: {item['coefficient']:.4f}")

        print("\n=== TOP KEYWORDS DRIVING 'REAL' PREDICTIONS ===")
        for item in keywords["top_real_features"]:
            print(f"  {item['feature']}: {item['coefficient']:.4f}")

    if args.article:
        analysis = analyze_single_article(args.article, args.model_path, args.vectorizer_path)
        print("\n=== PREDICTION ANALYSIS ===")
        print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
