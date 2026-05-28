from __future__ import annotations

import re
import string

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


_REQUIRED_NLTK_PACKAGES = ("stopwords", "wordnet", "omw-1.4", "vader_lexicon")
_URL_PATTERN = r"https?://\S+|www\.\S+"
_HTML_PATTERN = r"<.*?>"
_NUMBER_PATTERN = r"\d+"
_WHITESPACE_PATTERN = r"\s+"
_PUNCTUATION_TRANSLATION = str.maketrans("", "", string.punctuation)
_NEWS_ARTIFACT_PATTERN = (
    r"\b(reuters|bitly|image via|via|century wire|chars|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec|edt)\b"
)


def download_nltk_resources() -> None:
    """Download required NLTK resources if they are not already installed."""
    for package in _REQUIRED_NLTK_PACKAGES:
        nltk.download(package, quiet=True)


def normalize_text(text: str) -> str:
    """Lowercase text and remove URLs, digits, punctuation, and extra spaces."""
    text = text.lower()
    text = re.sub(_URL_PATTERN, " ", text)
    text = re.sub(_HTML_PATTERN, " ", text)
    text = re.sub(_NUMBER_PATTERN, " ", text)
    text = text.translate(_PUNCTUATION_TRANSLATION)
    text = re.sub(_NEWS_ARTIFACT_PATTERN, " ", text)
    return re.sub(_WHITESPACE_PATTERN, " ", text).strip()


def remove_stopwords_and_lemmatize(
    text: str,
    stop_words: set[str] | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
    lemmatize: bool = True,
) -> str:
    """Remove stopwords and optionally lemmatize normalized text."""
    stop_words = stop_words or set(stopwords.words("english"))
    lemmatizer = lemmatizer or WordNetLemmatizer()
    tokens = text.split()

    cleaned_tokens = [
        lemmatizer.lemmatize(token) if lemmatize else token
        for token in tokens
        if token.isalpha() and token not in stop_words and len(token) > 2
    ]
    return " ".join(cleaned_tokens)


def preprocess_text(text: str, lemmatize: bool = True) -> str:
    """Apply the full preprocessing pipeline to a single text value."""
    download_nltk_resources()
    return remove_stopwords_and_lemmatize(normalize_text(text), lemmatize=lemmatize)


def clean_text_column(
    df: pd.DataFrame,
    text_column: str = "text",
    lemmatize: bool = True,
) -> pd.Series:
    """Return a cleaned pandas text column.

    Steps:
        - lowercase text
        - remove URLs, HTML, numbers, punctuation, and extra spaces
        - remove NLTK English stopwords
        - optionally lemmatize tokens
    """
    if text_column not in df.columns:
        raise ValueError(f"Column not found: {text_column}")

    download_nltk_resources()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    normalized = (
        df[text_column]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(_URL_PATTERN, " ", regex=True)
        .str.replace(_HTML_PATTERN, " ", regex=True)
        .str.replace(_NUMBER_PATTERN, " ", regex=True)
        .str.translate(_PUNCTUATION_TRANSLATION)
        .str.replace(_NEWS_ARTIFACT_PATTERN, " ", regex=True)
        .str.replace(_WHITESPACE_PATTERN, " ", regex=True)
        .str.strip()
    )

    return normalized.apply(
        remove_stopwords_and_lemmatize,
        stop_words=stop_words,
        lemmatizer=lemmatizer,
        lemmatize=lemmatize,
    )


def preprocess_dataframe(
    df: pd.DataFrame,
    text_column: str = "text",
    output_column: str = "clean_text",
    lemmatize: bool = True,
) -> pd.DataFrame:
    """Return a dataframe copy with a cleaned text column."""
    processed_df = df.copy()
    processed_df[output_column] = clean_text_column(
        processed_df,
        text_column=text_column,
        lemmatize=lemmatize,
    )
    return processed_df


def preprocess_corpus(texts, lemmatize: bool = True) -> list[str]:
    """Preprocess an iterable of text values."""
    df = pd.DataFrame({"text": texts})
    return clean_text_column(df, text_column="text", lemmatize=lemmatize).tolist()
