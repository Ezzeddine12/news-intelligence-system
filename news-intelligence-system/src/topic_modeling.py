from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from src.data_loader import load_csv, validate_columns
from src.preprocessing import preprocess_corpus


def build_count_vectorizer(
    max_features: int = 10000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
) -> CountVectorizer:
    """Create a count vectorizer suitable for LDA."""
    return CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
    )


def fit_topic_model(
    texts: list[str],
    n_topics: int = 8,
    random_state: int = 42,
    max_features: int = 10000,
):
    """Fit an LDA topic model and return topic distributions per article."""
    vectorizer = build_count_vectorizer(max_features=max_features)
    document_term_matrix = vectorizer.fit_transform(texts)
    topic_model = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        random_state=random_state,
        n_jobs=-1,
    )
    topic_distribution = topic_model.fit_transform(document_term_matrix)
    return topic_model, vectorizer, topic_distribution


def extract_topics(topic_model, vectorizer, top_n: int = 12) -> pd.DataFrame:
    """Return top keywords per topic."""
    feature_names = vectorizer.get_feature_names_out()
    rows = []
    for topic_index, topic_weights in enumerate(topic_model.components_):
        top_indices = topic_weights.argsort()[-top_n:][::-1]
        keywords = [
            {
                "keyword": feature_names[index],
                "weight": float(topic_weights[index]),
            }
            for index in top_indices
        ]
        rows.append(
            {
                "topic": topic_index,
                "top_keywords": ", ".join(keyword["keyword"] for keyword in keywords),
                "keywords": keywords,
            }
        )
    return pd.DataFrame(rows)


def build_article_topic_distribution(
    topic_distribution,
    article_ids=None,
) -> pd.DataFrame:
    """Return per-article topic probabilities and dominant topic."""
    topic_columns = [f"topic_{index}" for index in range(topic_distribution.shape[1])]
    distribution = pd.DataFrame(topic_distribution, columns=topic_columns)
    distribution.insert(
        0,
        "article_id",
        list(article_ids) if article_ids is not None else list(range(len(distribution))),
    )
    distribution["dominant_topic"] = topic_distribution.argmax(axis=1)
    distribution["dominant_topic_probability"] = topic_distribution.max(axis=1)
    return distribution


def build_topic_visualization_data(
    topics: pd.DataFrame,
    article_topics: pd.DataFrame,
) -> dict:
    """Return topic visualization data in chart-friendly records."""
    topic_columns = [column for column in article_topics.columns if column.startswith("topic_")]
    topic_prevalence = (
        article_topics[topic_columns]
        .mean()
        .reset_index()
        .rename(columns={"index": "topic", 0: "average_probability"})
    )
    topic_prevalence["topic"] = topic_prevalence["topic"].str.replace("topic_", "", regex=False).astype(int)

    dominant_topic_counts = (
        article_topics["dominant_topic"]
        .value_counts()
        .sort_index()
        .reset_index()
        .rename(columns={"dominant_topic": "topic", "count": "article_count"})
    )

    keyword_rows = []
    for row in topics.to_dict("records"):
        for keyword in row["keywords"]:
            keyword_rows.append(
                {
                    "topic": row["topic"],
                    "keyword": keyword["keyword"],
                    "weight": keyword["weight"],
                }
            )

    return {
        "topic_keywords": keyword_rows,
        "topic_prevalence": topic_prevalence.to_dict("records"),
        "dominant_topic_counts": dominant_topic_counts.to_dict("records"),
        "article_topic_distribution": article_topics.to_dict("records"),
    }


def run_topic_modeling(
    df: pd.DataFrame,
    text_column: str = "text",
    n_topics: int = 8,
    top_n: int = 12,
    random_state: int = 42,
    max_features: int = 10000,
) -> dict:
    """Extract LDA topics and assign topic distributions to each article."""
    validate_columns(df, [text_column])
    working_df = df[[text_column]].dropna().copy()
    processed_texts = preprocess_corpus(working_df[text_column].astype(str))
    article_ids = working_df.index.tolist()

    topic_model, vectorizer, topic_distribution = fit_topic_model(
        processed_texts,
        n_topics=n_topics,
        random_state=random_state,
        max_features=max_features,
    )
    topics = extract_topics(topic_model, vectorizer, top_n=top_n)
    article_topics = build_article_topic_distribution(topic_distribution, article_ids=article_ids)
    visualization_data = build_topic_visualization_data(topics, article_topics)

    return {
        "model": topic_model,
        "vectorizer": vectorizer,
        "topics": topics,
        "article_topic_distribution": article_topics,
        "visualization_data": visualization_data,
    }


def save_topic_artifacts(
    topic_model,
    vectorizer,
    topics: pd.DataFrame,
    article_topics: pd.DataFrame,
    visualization_data: dict,
    output_dir: str | Path,
) -> None:
    """Persist LDA topic model artifacts and visualization data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(topic_model, output_dir / "lda_topic_model.joblib")
    joblib.dump(vectorizer, output_dir / "lda_count_vectorizer.joblib")
    topics.drop(columns=["keywords"]).to_csv(output_dir / "topics.csv", index=False)
    article_topics.to_csv(output_dir / "article_topic_distribution.csv", index=False)

    pd.DataFrame(visualization_data["topic_keywords"]).to_csv(
        output_dir / "topic_keywords_visualization.csv",
        index=False,
    )
    pd.DataFrame(visualization_data["topic_prevalence"]).to_csv(
        output_dir / "topic_prevalence_visualization.csv",
        index=False,
    )
    pd.DataFrame(visualization_data["dominant_topic_counts"]).to_csv(
        output_dir / "dominant_topic_counts_visualization.csv",
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LDA topic model for news text.")
    parser.add_argument("--data-path", default="data/raw")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--n-topics", type=int, default=8)
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--output-dir", default="models/topics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_csv(args.data_path)
    results = run_topic_modeling(
        df,
        text_column=args.text_column,
        n_topics=args.n_topics,
        top_n=args.top_n,
        max_features=args.max_features,
    )
    save_topic_artifacts(
        results["model"],
        results["vectorizer"],
        results["topics"],
        results["article_topic_distribution"],
        results["visualization_data"],
        args.output_dir,
    )
    print(results["topics"][["topic", "top_keywords"]].to_string(index=False))


if __name__ == "__main__":
    main()
