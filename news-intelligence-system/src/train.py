from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

from src.data_loader import load_csv, select_text_and_label, split_dataset
from src.models import (
    BertTrainingConfig,
    build_classical_models,
    predict,
    predict_distilbert,
    train_classifier,
    train_distilbert_classifier,
)
from src.preprocessing import preprocess_corpus
from src.vectorizer import build_tfidf_vectorizer, fit_transform_text, transform_text


logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure project logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def classification_metrics(y_true, y_pred) -> dict:
    """Return metrics used in the model comparison table."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def save_json(payload: dict, output_path: str | Path) -> None:
    """Save a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def save_classical_artifacts(model, model_name: str, vectorizer, label_encoder, output_dir: str | Path) -> None:
    """Save a classical model and shared preprocessing artifacts."""
    model_dir = Path(output_dir) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(label_encoder, model_dir / "label_encoder.joblib")


def train_classical_models(
    x_train_vectors,
    x_test_vectors,
    y_train,
    y_test,
    vectorizer,
    label_encoder,
    output_dir: str | Path,
    random_state: int = 42,
) -> list[dict]:
    """Train, save, and score all sklearn models."""
    comparison_rows = []
    models = build_classical_models(random_state=random_state)

    for model_name, model in models.items():
        logger.info("Training %s", model_name)
        trained_model = train_classifier(model, x_train_vectors, y_train)
        predictions = predict(trained_model, x_test_vectors)
        metrics = classification_metrics(y_test, predictions)

        save_classical_artifacts(trained_model, model_name, vectorizer, label_encoder, output_dir)
        save_json(metrics, Path(output_dir) / model_name / "metrics.json")
        if model_name == "logistic_regression":
            save_legacy_baseline_artifacts(output_dir, trained_model, vectorizer)

        row = {
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1_weighted": metrics["f1_weighted"],
        }
        comparison_rows.append(row)
        logger.info("%s metrics: %s", model_name, row)

    return comparison_rows


def train_bert_model(
    x_train,
    x_test,
    y_train,
    y_test,
    num_labels: int,
    output_dir: str | Path,
    bert_config: BertTrainingConfig,
) -> dict:
    """Fine-tune DistilBERT, save it, and return comparison metrics."""
    model_dir = Path(output_dir) / "distilbert"
    logger.info("Fine-tuning DistilBERT")
    model, tokenizer = train_distilbert_classifier(
        train_texts=x_train,
        train_labels=y_train,
        num_labels=num_labels,
        output_dir=model_dir,
        config=bert_config,
    )
    predictions = predict_distilbert(
        model,
        tokenizer,
        x_test,
        batch_size=bert_config.batch_size,
        max_length=bert_config.max_length,
        device=bert_config.device,
    )
    metrics = classification_metrics(y_test, predictions)
    save_json(metrics, model_dir / "metrics.json")

    row = {
        "model": "distilbert",
        "accuracy": metrics["accuracy"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
    }
    logger.info("distilbert metrics: %s", row)
    return row


def save_legacy_default_artifacts(output_dir: str | Path, label_encoder) -> None:
    """Keep root-level label encoder available for existing app/evaluate defaults."""
    output_dir = Path(output_dir)
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")


def save_legacy_baseline_artifacts(output_dir: str | Path, model, vectorizer) -> None:
    """Keep root-level baseline artifacts available for existing app/evaluate defaults."""
    output_dir = Path(output_dir)
    joblib.dump(model, output_dir / "model.joblib")
    joblib.dump(vectorizer, output_dir / "vectorizer.joblib")


def train_pipeline(
    data_path: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    output_dir: str | Path = "models",
    test_size: float = 0.2,
    random_state: int = 42,
    include_bert: bool = True,
    bert_epochs: int = 2,
    bert_batch_size: int = 8,
    bert_max_length: int = 256,
    bert_model_name: str = "distilbert-base-uncased",
) -> pd.DataFrame:
    """Train and compare classical models plus optional DistilBERT fine-tuning."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = select_text_and_label(load_csv(data_path), text_column, label_column)
    x_train, x_test, y_train, y_test = split_dataset(
        df,
        text_column=text_column,
        label_column=label_column,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info("Using train/test split: train=%s, test=%s", len(x_train), len(x_test))

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    save_legacy_default_artifacts(output_dir, label_encoder)

    logger.info("Preprocessing text for TF-IDF models")
    processed_train = preprocess_corpus(x_train)
    processed_test = preprocess_corpus(x_test)

    vectorizer = build_tfidf_vectorizer()
    x_train_vectors = fit_transform_text(vectorizer, processed_train)
    x_test_vectors = transform_text(vectorizer, processed_test)
    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib")

    comparison_rows = train_classical_models(
        x_train_vectors=x_train_vectors,
        x_test_vectors=x_test_vectors,
        y_train=y_train_encoded,
        y_test=y_test_encoded,
        vectorizer=vectorizer,
        label_encoder=label_encoder,
        output_dir=output_dir,
        random_state=random_state,
    )

    if include_bert:
        bert_config = BertTrainingConfig(
            model_name=bert_model_name,
            epochs=bert_epochs,
            batch_size=bert_batch_size,
            max_length=bert_max_length,
        )
        comparison_rows.append(
            train_bert_model(
                x_train=x_train,
                x_test=x_test,
                y_train=y_train_encoded,
                y_test=y_test_encoded,
                num_labels=len(label_encoder.classes_),
                output_dir=output_dir,
                bert_config=bert_config,
            )
        )
    else:
        logger.info("Skipping DistilBERT fine-tuning")

    comparison = pd.DataFrame(comparison_rows).sort_values("f1_weighted", ascending=False)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    logger.info("Model comparison table saved to %s", output_dir / "model_comparison.csv")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare news classification models.")
    parser.add_argument("--data-path", default="data/raw")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-bert", action="store_true", help="Skip DistilBERT fine-tuning.")
    parser.add_argument("--bert-epochs", type=int, default=2)
    parser.add_argument("--bert-batch-size", type=int, default=8)
    parser.add_argument("--bert-max-length", type=int, default=256)
    parser.add_argument("--bert-model-name", default="distilbert-base-uncased")
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    comparison = train_pipeline(
        data_path=args.data_path,
        text_column=args.text_column,
        label_column=args.label_column,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        include_bert=not args.skip_bert,
        bert_epochs=args.bert_epochs,
        bert_batch_size=args.bert_batch_size,
        bert_max_length=args.bert_max_length,
        bert_model_name=args.bert_model_name,
    )
    print("\nModel comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
