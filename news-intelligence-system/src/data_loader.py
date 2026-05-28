from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)


def _log_dataset_summary(df: pd.DataFrame, label_column: str = "label") -> None:
    """Log dataset size and class balance."""
    logger.info("Loaded dataset with %s rows and %s columns.", df.shape[0], df.shape[1])
    if label_column in df.columns:
        class_counts = df[label_column].value_counts().sort_index().to_dict()
        class_balance = df[label_column].value_counts(normalize=True).sort_index().to_dict()
        logger.info("Class counts: %s", class_counts)
        logger.info("Class balance: %s", {label: round(value, 4) for label, value in class_balance.items()})


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if data_path.is_dir():
        return load_kaggle_fake_news_dataset(data_path)

    df = pd.read_csv(data_path)
    _log_dataset_summary(df)
    return df


def load_kaggle_fake_news_dataset(
    data_dir: str | Path = "data/raw",
    true_filename: str = "True.csv",
    fake_filename: str = "Fake.csv",
    random_state: int = 42,
) -> pd.DataFrame:
    """Load and merge the Kaggle Fake News dataset.

    Expected files:
        - True.csv: real news articles, assigned label 1
        - Fake.csv: fake news articles, assigned label 0
    """
    data_dir = Path(data_dir)
    true_path = data_dir / true_filename
    fake_path = data_dir / fake_filename

    if not true_path.exists():
        raise FileNotFoundError(f"True news file not found: {true_path}")
    if not fake_path.exists():
        raise FileNotFoundError(f"Fake news file not found: {fake_path}")

    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_df = true_df.copy()
    fake_df = fake_df.copy()
    true_df["label"] = 1
    fake_df["label"] = 0

    merged_df = pd.concat([true_df, fake_df], ignore_index=True)
    merged_df = merged_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    _log_dataset_summary(merged_df)
    return merged_df


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Validate that all expected columns exist."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def select_text_and_label(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    title_column: str = "title",
    combine_title: bool = True,
) -> pd.DataFrame:
    """Return a clean two-column dataframe with text and label values."""
    validate_columns(df, [text_column, label_column])
    columns = [text_column, label_column]
    if combine_title and title_column in df.columns and title_column not in columns:
        columns.insert(0, title_column)

    selected = df[columns].dropna(subset=[text_column, label_column]).copy()
    if combine_title and title_column in selected.columns:
        selected[text_column] = (
            selected[title_column].fillna("").astype(str)
            + " "
            + selected[text_column].fillna("").astype(str)
        ).str.strip()
        selected = selected[[text_column, label_column]]

    selected[text_column] = selected[text_column].astype(str)
    return selected


def split_dataset(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create a stratified train/test split."""
    return train_test_split(
        df[text_column],
        df[label_column],
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_column],
    )
