from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing import preprocess_text


def get_feature_names(vectorizer) -> np.ndarray:
    """Return vectorizer feature names."""
    return vectorizer.get_feature_names_out()


def _class_name(label_encoder, class_index: int) -> str:
    if label_encoder is None:
        return str(class_index)
    return str(label_encoder.inverse_transform([class_index])[0])


def top_linear_features(
    model,
    vectorizer,
    class_index: int = 0,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return top weighted TF-IDF terms for one class in a linear classifier."""
    if not hasattr(model, "coef_"):
        raise ValueError("Linear feature explainability requires a model with coef_.")

    coefficients = model.coef_
    if coefficients.ndim == 1:
        class_coefficients = coefficients
    elif coefficients.shape[0] == 1:
        class_coefficients = coefficients[0]
    else:
        class_coefficients = coefficients[class_index]

    feature_names = get_feature_names(vectorizer)
    top_indices = np.argsort(class_coefficients)[-top_n:][::-1]
    return pd.DataFrame(
        {
            "class_index": class_index,
            "feature": feature_names[top_indices],
            "importance": class_coefficients[top_indices],
        }
    )


def top_tree_features(model, vectorizer, top_n: int = 20) -> pd.DataFrame:
    """Return top global TF-IDF feature importances for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Tree feature explainability requires feature_importances_.")

    feature_names = get_feature_names(vectorizer)
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-top_n:][::-1]
    return pd.DataFrame(
        {
            "feature": feature_names[top_indices],
            "importance": importances[top_indices],
        }
    )


def top_tfidf_words_per_class(
    model,
    vectorizer,
    label_encoder=None,
    top_n: int = 20,
) -> dict[str, pd.DataFrame]:
    """Return important TF-IDF words per class for classical ML models."""
    if hasattr(model, "coef_"):
        coefficients = model.coef_
        if coefficients.ndim == 1 or coefficients.shape[0] == 1:
            class_coefficients = coefficients if coefficients.ndim == 1 else coefficients[0]
            feature_names = get_feature_names(vectorizer)
            positive_indices = np.argsort(class_coefficients)[-top_n:][::-1]
            negative_indices = np.argsort(class_coefficients)[:top_n]

            positive = pd.DataFrame(
                {
                    "feature": feature_names[positive_indices],
                    "importance": class_coefficients[positive_indices],
                }
            )
            negative = pd.DataFrame(
                {
                    "feature": feature_names[negative_indices],
                    "importance": class_coefficients[negative_indices],
                }
            )
            return {
                _class_name(label_encoder, 1 if label_encoder is not None and len(label_encoder.classes_) > 1 else 0): positive,
                _class_name(label_encoder, 0): negative,
            }

        return {
            _class_name(label_encoder, class_index): top_linear_features(
                model,
                vectorizer,
                class_index=class_index,
                top_n=top_n,
            )
            for class_index in range(coefficients.shape[0])
        }

    if hasattr(model, "feature_importances_"):
        return {"global": top_tree_features(model, vectorizer, top_n=top_n)}

    raise ValueError("Unsupported classical model explainability interface.")


def explain_prediction(model, vectorizer, processed_text: str, top_n: int = 10) -> pd.DataFrame:
    """Explain one classical prediction using TF-IDF feature contributions."""
    if not hasattr(model, "coef_"):
        if hasattr(model, "feature_importances_"):
            vector = vectorizer.transform([processed_text])
            contributions = vector.multiply(model.feature_importances_).toarray()[0]
            feature_names = get_feature_names(vectorizer)
            top_indices = np.argsort(contributions)[-top_n:][::-1]
            return pd.DataFrame(
                {
                    "feature": feature_names[top_indices],
                    "contribution": contributions[top_indices],
                }
            )
        raise ValueError("Prediction explainability requires coef_ or feature_importances_.")

    vector = vectorizer.transform([processed_text])
    prediction = model.predict(vector)[0]
    coefficients = model.coef_[0] if model.coef_.shape[0] == 1 else model.coef_[prediction]
    contributions = vector.multiply(coefficients).toarray()[0]
    top_indices = np.argsort(np.abs(contributions))[-top_n:][::-1]
    feature_names = get_feature_names(vectorizer)

    return pd.DataFrame(
        {
            "feature": feature_names[top_indices],
            "contribution": contributions[top_indices],
        }
    )


def load_bert_artifacts(model_dir: str | Path = "models/distilbert"):
    """Load a fine-tuned DistilBERT model and tokenizer."""
    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return model, tokenizer


def _bert_prediction_probabilities(model, tokenizer, text: str, max_length: int, device: str) -> np.ndarray:
    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits
        return torch.softmax(logits, dim=1).cpu().numpy()[0]


def explain_bert_token_importance(
    model,
    tokenizer,
    text: str,
    top_n: int = 15,
    max_length: int = 256,
    device: str | None = None,
) -> pd.DataFrame:
    """Approximate BERT token importance by removing one token at a time.

    The score is the drop in the predicted class probability when the token is removed.
    """
    torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    model.eval()

    tokens = tokenizer.tokenize(text)[: max_length - 2]
    if not tokens:
        return pd.DataFrame(columns=["token", "importance"])

    baseline_probabilities = _bert_prediction_probabilities(
        model,
        tokenizer,
        text,
        max_length=max_length,
        device=torch_device,
    )
    predicted_class = int(np.argmax(baseline_probabilities))
    baseline_score = float(baseline_probabilities[predicted_class])

    rows = []
    for index, token in enumerate(tokens):
        occluded_tokens = tokens[:index] + tokens[index + 1 :]
        occluded_text = tokenizer.convert_tokens_to_string(occluded_tokens)
        probabilities = _bert_prediction_probabilities(
            model,
            tokenizer,
            occluded_text,
            max_length=max_length,
            device=torch_device,
        )
        rows.append(
            {
                "token": token,
                "importance": baseline_score - float(probabilities[predicted_class]),
                "predicted_class": predicted_class,
            }
        )

    return pd.DataFrame(rows).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def explain_bert_attention(
    model,
    tokenizer,
    text: str,
    top_n: int = 15,
    max_length: int = 256,
    device: str | None = None,
) -> pd.DataFrame:
    """Return an attention-based token summary for DistilBERT."""
    torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    model.eval()

    encoded = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(torch_device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded, output_attentions=True)

    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].cpu())
    last_attention = outputs.attentions[-1][0].mean(dim=0).cpu().numpy()
    cls_attention = last_attention[0]
    rows = [
        {"token": token, "attention": float(score)}
        for token, score in zip(tokens, cls_attention)
        if token not in {"[CLS]", "[SEP]", "[PAD]"}
    ]
    return pd.DataFrame(rows).sort_values("attention", ascending=False).head(top_n).reset_index(drop=True)


def explain_classical_examples(
    model,
    vectorizer,
    texts,
    label_encoder=None,
    top_n: int = 10,
) -> list[dict]:
    """Return example predictions with TF-IDF explanations."""
    examples = []
    for text in texts:
        processed_text = preprocess_text(str(text))
        vector = vectorizer.transform([processed_text])
        prediction = model.predict(vector)[0]
        label = _class_name(label_encoder, int(prediction))
        examples.append(
            {
                "text": str(text),
                "prediction": label,
                "explanation": explain_prediction(model, vectorizer, processed_text, top_n=top_n).to_dict("records"),
            }
        )
    return examples


def explain_bert_examples(
    model,
    tokenizer,
    texts,
    label_encoder=None,
    top_n: int = 10,
    max_length: int = 256,
    device: str | None = None,
) -> list[dict]:
    """Return example DistilBERT predictions with token importance explanations."""
    torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    examples = []
    for text in texts:
        probabilities = _bert_prediction_probabilities(model, tokenizer, str(text), max_length, torch_device)
        prediction = int(np.argmax(probabilities))
        examples.append(
            {
                "text": str(text),
                "prediction": _class_name(label_encoder, prediction),
                "confidence": float(probabilities[prediction]),
                "explanation": explain_bert_token_importance(
                    model,
                    tokenizer,
                    str(text),
                    top_n=top_n,
                    max_length=max_length,
                    device=torch_device,
                ).to_dict("records"),
            }
        )
    return examples


def load_artifacts(model_dir: str | Path = "models"):
    """Load trained classical model artifacts."""
    model_dir = Path(model_dir)
    return {
        "model": joblib.load(model_dir / "model.joblib"),
        "vectorizer": joblib.load(model_dir / "vectorizer.joblib"),
        "label_encoder": joblib.load(model_dir / "label_encoder.joblib"),
    }
