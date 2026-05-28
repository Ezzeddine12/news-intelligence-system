from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_loader import load_csv, select_text_and_label, split_dataset
from src.models import predict
from src.preprocessing import preprocess_corpus
from src.vectorizer import transform_text


def compute_metrics(y_true, y_pred, labels=None, target_names=None, average: str = "weighted") -> dict:
    """Compute classification metrics and reports in a structured dictionary."""
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
        "average": average,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def save_metrics(metrics: dict, output_path: str | Path) -> None:
    """Save metrics as JSON."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def plot_confusion_matrix(y_true, y_pred, labels, output_path: str | Path) -> None:
    """Save a confusion matrix heatmap."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_classification_report(report_text: str, output_path: str | Path) -> None:
    """Save the text classification report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")


def evaluate_model(
    model,
    vectorizer,
    x_test,
    y_test,
    labels,
    output_dir: str | Path = "models",
    target_names=None,
) -> dict:
    """Preprocess test data, run predictions, and save evaluation artifacts."""
    processed_test = preprocess_corpus(x_test)
    x_test_vectors = transform_text(vectorizer, processed_test)
    y_pred = predict(model, x_test_vectors)
    metrics = compute_metrics(y_test, y_pred, labels=labels, target_names=target_names)

    output_dir = Path(output_dir)
    save_metrics(metrics, output_dir / "metrics.json")
    plot_confusion_matrix(y_test, y_pred, labels, output_dir / "confusion_matrix.png")
    save_classification_report(metrics["classification_report_text"], output_dir / "classification_report.txt")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained news classifier.")
    parser.add_argument("--data-path", default="data/raw")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model-path", default="models/model.joblib")
    parser.add_argument("--vectorizer-path", default="models/vectorizer.joblib")
    parser.add_argument("--label-encoder-path", default="models/label_encoder.joblib")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = select_text_and_label(load_csv(args.data_path), args.text_column, args.label_column)
    _, x_test, _, y_test = split_dataset(df, args.text_column, args.label_column)

    model = joblib.load(args.model_path)
    vectorizer = joblib.load(args.vectorizer_path)
    label_encoder = joblib.load(args.label_encoder_path)
    y_test_encoded = label_encoder.transform(y_test)
    labels = list(range(len(label_encoder.classes_)))

    target_names = [str(label) for label in label_encoder.classes_]
    metrics = evaluate_model(model, vectorizer, x_test, y_test_encoded, labels, target_names=target_names)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
