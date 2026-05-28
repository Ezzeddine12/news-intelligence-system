from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


logger = logging.getLogger(__name__)


def build_model(model_name: str = "logistic_regression", random_state: int = 42):
    """Create a classical classifier by name."""
    model_name = model_name.lower()
    models = build_classical_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {list(models)}")
    return models[model_name]


def build_classical_models(random_state: int = 42) -> dict[str, object]:
    """Create the sklearn models used for baseline comparison."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "naive_bayes": MultinomialNB(),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def train_classifier(model, x_train, y_train):
    """Fit a classifier and return it."""
    return model.fit(x_train, y_train)


def predict(model, x_values):
    """Generate class predictions."""
    return model.predict(x_values)


def predict_probabilities(model, x_values):
    """Generate probabilities when the model supports them."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_values)
    return None


class NewsDataset(Dataset):
    """Torch dataset for tokenized news text."""

    def __init__(self, texts, labels, tokenizer, max_length: int = 256) -> None:
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            str(self.texts[index]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


@dataclass
class BertTrainingConfig:
    """Configuration for DistilBERT fine-tuning."""

    model_name: str = "distilbert-base-uncased"
    epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 2e-5
    max_length: int = 256
    device: str | None = None


def get_torch_device(device: str | None = None) -> torch.device:
    """Return the configured torch device."""
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_distilbert_classifier(
    train_texts,
    train_labels,
    num_labels: int,
    output_dir: str | Path,
    config: BertTrainingConfig | None = None,
):
    """Fine-tune DistilBERT for sequence classification and save it."""
    config = config or BertTrainingConfig()
    device = get_torch_device(config.device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=num_labels,
    )
    model.to(device)

    dataset = NewsDataset(train_texts, train_labels, tokenizer, max_length=config.max_length)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    model.train()
    for epoch in range(config.epochs):
        total_loss = 0.0
        for batch in dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / max(len(dataloader), 1)
        logger.info("DistilBERT epoch %s/%s - loss: %.4f", epoch + 1, config.epochs, average_loss)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return model, tokenizer


def predict_distilbert(
    model,
    tokenizer,
    texts,
    batch_size: int = 16,
    max_length: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """Predict labels with a fine-tuned DistilBERT classifier."""
    torch_device = get_torch_device(device)
    model.to(torch_device)
    model.eval()

    predictions: list[int] = []
    text_batches = [list(texts)[index : index + batch_size] for index in range(0, len(texts), batch_size)]

    with torch.no_grad():
        for batch_texts in text_batches:
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(torch_device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())

    return np.array(predictions)
