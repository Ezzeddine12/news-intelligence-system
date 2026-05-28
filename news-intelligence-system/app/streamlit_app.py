from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability import explain_bert_token_importance, explain_prediction
from src.models import predict_probabilities
from src.preprocessing import download_nltk_resources, preprocess_text
from src.real_time_news import NewsAPIError, fetch_latest_news
from src.severity_scoring import score_misinformation_severity


MODELS_DIR = PROJECT_ROOT / "models"
TOPICS_DIR = MODELS_DIR / "topics"


st.set_page_config(page_title="News Intelligence System", layout="wide")


def label_to_display(label) -> str:
    """Map dataset labels to user-facing names."""
    if str(label).lower() in {"1", "real", "true"}:
        return "Real"
    if str(label).lower() in {"0", "fake", "false"}:
        return "Fake"
    return str(label).title()


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        * {
            margin: 0;
            padding: 0;
        }

        .block-container {
            padding-top: 1rem;
            max-width: 1300px;
        }

        /* Main theme colors */
        :root {
            --primary: #0f172a;
            --secondary: #1e293b;
            --accent: #3b82f6;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --neutral: #64748b;
        }

        /* Header styling */
        h1 {
            color: #0f172a;
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
            background: linear-gradient(135deg, #3b82f6 0%, #1e293b 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        h2 {
            color: #0f172a;
            font-size: 1.75rem;
            font-weight: 700;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
            border-left: 4px solid #3b82f6;
            padding-left: 1rem;
        }

        h3 {
            color: #1e293b;
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }

        /* Metrics - beautiful cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 2px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
            transition: all 0.3s ease;
        }

        div[data-testid="stMetric"]:hover {
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.1);
            border-color: #3b82f6;
            transform: translateY(-2px);
        }

        div[data-testid="stMetric"] label {
            color: #64748b;
            font-size: 0.875rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        div[data-testid="stMetricDelta"] {
            color: #10b981 !important;
        }

        /* Text area styling */
        textarea {
            border-radius: 12px !important;
            border: 2px solid #e2e8f0 !important;
            font-size: 1rem !important;
            padding: 1rem !important;
            transition: all 0.3s ease !important;
        }

        textarea:focus {
            border-color: #3b82f6 !important;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
        }

        /* Button styling */
        button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.75rem 1.5rem !important;
            transition: all 0.3s ease !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            font-size: 0.95rem !important;
        }

        button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
            border: none !important;
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
        }

        button[data-testid="stBaseButton-primary"]:hover {
            box-shadow: 0 8px 20px rgba(59, 130, 246, 0.4) !important;
        }

        /* Tab styling */
        button[data-testid="stTab"] {
            font-weight: 600 !important;
            color: #64748b !important;
        }

        button[data-testid="stTab"][aria-selected="true"] {
            color: #3b82f6 !important;
            border-bottom: 3px solid #3b82f6 !important;
        }

        /* Cards and expanders */
        div[data-testid="stExpander"] {
            border: 2px solid #e2e8f0 !important;
            border-radius: 12px !important;
            background: #ffffff !important;
        }

        details > summary {
            padding: 1rem !important;
            font-weight: 600 !important;
            color: #0f172a !important;
            cursor: pointer !important;
        }

        /* Info/Warning boxes */
        .stAlert {
            border-radius: 12px !important;
            border-left: 4px solid !important;
            padding: 1rem !important;
        }

        div[data-testid="stAlert"] > div {
            padding: 0 !important;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #ffffff !important;
        }

        [data-testid="stSidebar"] label {
            color: #cbd5e1 !important;
            font-weight: 600 !important;
        }

        /* Divider */
        hr {
            border: none;
            height: 2px;
            background: linear-gradient(90deg, transparent, #e2e8f0, transparent);
            margin: 2rem 0;
        }

        /* Charts */
        .stChart {
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        }

        /* Table styling */
        table {
            border-radius: 8px;
            overflow: hidden;
        }

        table tr:hover {
            background-color: #f0f9ff !important;
        }

        /* Badge styling */
        .prediction-badge {
            display: inline-block;
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-weight: 700;
            font-size: 1rem;
            letter-spacing: 0.05em;
        }

        .badge-real {
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            color: white;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
        }

        .badge-fake {
            background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
            color: white;
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.3);
        }

        .badge-uncertain {
            background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
            color: white;
            box-shadow: 0 4px 12px rgba(245, 158, 11, 0.3);
        }

        /* Progress bar */
        div[data-testid="stProgress"] > div > div {
            background: linear-gradient(90deg, #3b82f6 0%, #1e293b 100%);
            border-radius: 10px;
        }

        /* Selectbox styling */
        div[data-testid="stSelectbox"] {
            border-radius: 10px !important;
        }

        select {
            border-radius: 10px !important;
            border: 2px solid #e2e8f0 !important;
            padding: 0.75rem !important;
        }

        /* Caption and text */
        .caption {
            color: #64748b;
            font-size: 0.875rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_logistic_artifacts(models_dir: str):
    """Load Logistic Regression artifacts."""
    base_dir = Path(models_dir)
    model_dir = base_dir / "logistic_regression"
    if not model_dir.exists():
        model_dir = base_dir
    return {
        "model": joblib.load(model_dir / "model.joblib"),
        "vectorizer": joblib.load(model_dir / "vectorizer.joblib"),
        "label_encoder": joblib.load(model_dir / "label_encoder.joblib"),
        "model_dir": model_dir,
    }


@st.cache_resource
def load_bert_artifacts(models_dir: str):
    """Load fine-tuned DistilBERT artifacts."""
    base_dir = Path(models_dir)
    model_dir = base_dir / "distilbert"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    label_encoder = joblib.load(base_dir / "label_encoder.joblib")
    return {
        "model": model,
        "tokenizer": tokenizer,
        "label_encoder": label_encoder,
        "model_dir": model_dir,
    }


@st.cache_resource
def load_topic_artifacts(topics_dir: str):
    """Load trained LDA topic artifacts."""
    topics_path = Path(topics_dir)
    return {
        "model": joblib.load(topics_path / "lda_topic_model.joblib"),
        "vectorizer": joblib.load(topics_path / "lda_count_vectorizer.joblib"),
        "topics": pd.read_csv(topics_path / "topics.csv"),
    }


def predict_with_logistic(text: str, artifacts: dict) -> dict:
    processed_text = preprocess_text(text)
    vector = artifacts["vectorizer"].transform([processed_text])
    prediction = artifacts["model"].predict(vector)[0]
    probabilities = predict_probabilities(artifacts["model"], vector)
    label = artifacts["label_encoder"].inverse_transform([prediction])[0]

    probability_frame = None
    confidence = None
    if probabilities is not None:
        probability_frame = pd.DataFrame(
            {
                "label": [label_to_display(value) for value in artifacts["label_encoder"].classes_],
                "probability": probabilities[0],
            }
        )
        confidence = float(probabilities[0][prediction])

    explanation = explain_prediction(
        artifacts["model"],
        artifacts["vectorizer"],
        processed_text,
        top_n=12,
    )

    return {
        "label": label_to_display(label),
        "confidence": confidence,
        "probabilities": probability_frame,
        "explanation": explanation,
    }


def predict_with_bert(text: str, artifacts: dict, max_length: int = 256) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = artifacts["model"].to(device)
    tokenizer = artifacts["tokenizer"]
    model.eval()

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
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]

    prediction = int(probabilities.argmax())
    label = artifacts["label_encoder"].inverse_transform([prediction])[0]
    probability_frame = pd.DataFrame(
        {
            "label": [label_to_display(value) for value in artifacts["label_encoder"].classes_],
            "probability": probabilities,
        }
    )
    explanation = explain_bert_token_importance(
        model,
        tokenizer,
        text,
        top_n=12,
        max_length=max_length,
        device=device,
    )

    return {
        "label": label_to_display(label),
        "confidence": float(probabilities[prediction]),
        "probabilities": probability_frame,
        "explanation": explanation.rename(columns={"token": "feature", "importance": "contribution"}),
    }


def extract_article_topic(text: str, topics_dir: Path) -> dict | None:
    """Return the dominant LDA topic and top keywords for the submitted article."""
    try:
        artifacts = load_topic_artifacts(str(topics_dir))
    except FileNotFoundError:
        return None

    processed_text = preprocess_text(text)
    vector = artifacts["vectorizer"].transform([processed_text])
    distribution = artifacts["model"].transform(vector)[0]
    dominant_topic = int(distribution.argmax())
    confidence = float(distribution[dominant_topic])

    topic_row = artifacts["topics"].loc[artifacts["topics"]["topic"] == dominant_topic]
    keywords = ""
    if not topic_row.empty:
        keywords = str(topic_row.iloc[0]["top_keywords"])

    return {
        "dominant_topic": dominant_topic,
        "confidence": confidence,
        "keywords": keywords,
        "distribution": pd.DataFrame(
            {
                "topic": [f"Topic {index}" for index in range(len(distribution))],
                "probability": distribution,
            }
        ),
    }


def find_confusion_matrix(model_dir: Path, models_dir: Path) -> Path | None:
    """Find the most relevant confusion matrix image."""
    candidates = [
        model_dir / "confusion_matrix.png",
        models_dir / "confusion_matrix.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def render_probability_chart(probabilities: pd.DataFrame | None) -> None:
    st.subheader("📊 Prediction Distribution")
    if probabilities is None:
        st.info("This model does not expose prediction probabilities.", icon="ℹ️")
        return

    chart_data = probabilities.sort_values("probability", ascending=False)
    st.bar_chart(chart_data, x="label", y="probability", use_container_width=True)


def display_label_for_confidence(label: str, confidence: float | None) -> str:
    """Return uncertainty label when model confidence is low."""
    if confidence is not None and confidence < 0.6:
        return "Uncertain / Potentially Misleading"
    return label


def detect_domain_drift(text: str, vectorizer) -> dict:
    """Check if text contains many out-of-vocabulary words (domain mismatch).

    Returns a dict with 'is_drift' (bool) and 'oov_ratio' (float).
    """
    from src.preprocessing import preprocess_text
    processed = preprocess_text(text)
    vector = vectorizer.transform([processed])
    nonzero_count = vector.nnz
    total_terms = len(processed.split())
    coverage = nonzero_count / max(total_terms, 1)

    is_drift = coverage < 0.3
    return {"is_drift": is_drift, "vocabulary_coverage": coverage}


def confidence_percentage(confidence: float | None) -> str:
    """Format confidence as a percentage."""
    return "Unavailable" if confidence is None else f"{confidence:.1%}"


def render_confidence_metric(label: str, confidence: float | None) -> None:
    """Render confidence as a percentage and progress bar."""
    st.metric(label, confidence_percentage(confidence))
    if confidence is not None:
        st.progress(confidence)


def render_confusion_matrix(model_dir: Path, models_dir: Path) -> None:
    st.subheader("🎯 Model Accuracy Matrix")
    matrix_path = find_confusion_matrix(model_dir, models_dir)
    if matrix_path is None:
        st.info("No confusion matrix image found. Run evaluation to generate `confusion_matrix.png`.", icon="ℹ️")
        return
    st.image(str(matrix_path), use_container_width=True)


def render_topic_insights(topic_result: dict | None) -> None:
    st.subheader("🏷️ Topic Analysis (LDA)")
    if topic_result is None:
        st.info("No LDA topic artifacts found. Run `python -m src.topic_modeling` to enable topic insights.", icon="ℹ️")
        return

    topic_col, keyword_col = st.columns([1, 2])

    with topic_col:
        st.metric("📌 Dominant Topic", f"Topic {topic_result['dominant_topic']}")
        st.metric("🎯 Topic Confidence", f"{topic_result['confidence']:.1%}")

    with keyword_col:
        st.markdown("**🔑 Top Keywords**")
        keywords_text = topic_result["keywords"] or "No keywords available"
        st.write(f"```\n{keywords_text}\n```")

    st.bar_chart(topic_result["distribution"], x="topic", y="probability", use_container_width=True)


def render_severity_score(severity: dict) -> None:
    st.subheader("⚠️ Misinformation Severity Score")

    risk_label = severity["risk_label"]
    risk_color = {
        "Low": "#10b981",
        "Medium": "#f59e0b",
        "High": "#ef4444"
    }.get(risk_label, "#64748b")

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(f"""
    <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, {risk_color}20 0%, {risk_color}40 100%);
                border: 2px solid {risk_color}; border-radius: 12px;">
        <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; font-weight: 700; margin-bottom: 0.5rem;">Risk Level</div>
        <div style="font-size: 1.75rem; font-weight: 800; color: {risk_color};">{risk_label}</div>
    </div>
    """, unsafe_allow_html=True)

    col2.metric("🤖 Model Signal", f"{severity['components']['model_confidence']:.1%}")
    col3.metric("😊 Sentiment Signal", f"{severity['components']['sentiment_polarity']:.1%}")
    col4.metric("🎯 Topic Signal", f"{severity['components']['topic_risk']:.1%}")

    st.markdown("**Overall Risk Score**")
    st.progress(severity["risk_score"])


def render_explanation(explanation: pd.DataFrame) -> None:
    st.subheader("🔬 Model Explanation")
    if explanation.empty:
        st.info("No explanation terms were produced for this article.", icon="ℹ️")
        return
    st.markdown("**Most important features that influenced this prediction:**")
    st.dataframe(explanation, use_container_width=True, hide_index=True)


def load_selected_artifacts(selected_model: str, models_dir: Path) -> dict:
    """Load artifacts for the model selected in the sidebar."""
    if selected_model == "Logistic Regression":
        return load_logistic_artifacts(str(models_dir))
    return load_bert_artifacts(str(models_dir))


def predict_with_selected_model(text: str, selected_model: str, artifacts: dict) -> dict:
    """Run prediction with the selected model."""
    if selected_model == "Logistic Regression":
        return predict_with_logistic(text, artifacts)
    return predict_with_bert(text, artifacts)


def render_article_analysis(article_text: str, selected_model: str, models_dir: Path, topics_dir: Path) -> None:
    """Render full analysis for a manually submitted article."""
    artifacts = load_selected_artifacts(selected_model, models_dir)
    result = predict_with_selected_model(article_text, selected_model, artifacts)
    topic_result = extract_article_topic(article_text, topics_dir)
    topic_id = None if topic_result is None else topic_result["dominant_topic"]
    severity = score_misinformation_severity(
        text=article_text,
        model_confidence=result["confidence"],
        predicted_label=result["label"],
        topic_id=topic_id,
    )

    drift = detect_domain_drift(article_text, artifacts["vectorizer"])
    if drift["is_drift"]:
        st.warning(
            f"⚠️ **Domain Alert**: This article contains many words unseen during training "
            f"(vocabulary coverage: {drift['vocabulary_coverage']:.1%}). "
            f"Prediction may be unreliable. Consider BERT model for better generalization.",
            icon="⚠️"
        )

    display_label = display_label_for_confidence(result["label"], result["confidence"])

    st.markdown("---")
    st.markdown("## 🎯 Prediction Result")

    col1, col2 = st.columns([2, 1])

    with col1:
        label_emoji = "✅" if result["label"] == "Real" else "❌"
        st.markdown(f"""
        <div style="padding: 2rem; background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
                    border-left: 6px solid #3b82f6; border-radius: 12px;">
            <div style="font-size: 0.9rem; color: #64748b; text-transform: uppercase; font-weight: 700; margin-bottom: 0.5rem;">Classification</div>
            <div style="font-size: 2.5rem; font-weight: 800; color: #0f172a; margin-bottom: 0.5rem;">
                {label_emoji} {display_label}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        confidence_val = result["confidence"] if result["confidence"] is not None else 0
        confidence_pct = f"{confidence_val:.1%}"
        st.metric("🎯 Confidence", confidence_pct)
        if result["confidence"] is not None:
            st.progress(result["confidence"])

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        render_probability_chart(result["probabilities"])
    with col2:
        render_confusion_matrix(artifacts["model_dir"], models_dir)

    st.markdown("---")
    render_topic_insights(topic_result)

    st.markdown("---")
    render_severity_score(severity)

    st.markdown("---")
    render_explanation(result["explanation"])


def article_body_from_row(article: pd.Series) -> str:
    """Create analysis text from a fetched news article."""
    parts = [
        str(article.get("title", "")),
        str(article.get("description", "")),
        str(article.get("content", "")),
    ]
    return "\n\n".join(part for part in parts if part and part.lower() != "nan")


def render_real_time_news_analysis(selected_model: str, models_dir: Path) -> None:
    """Render the NewsAPI-powered real-time news analysis section."""
    st.markdown("---")
    st.markdown("## 🔄 Real-Time News Analysis")
    st.caption("Fetch live articles from NewsAPI and analyze them instantly")

    col1, col2 = st.columns([2, 1])
    with col1:
        topic = st.text_input("📰 Search Topic", value="technology", placeholder="e.g., technology, politics, sports")
    with col2:
        fetch_clicked = st.button("🔍 Fetch Latest News", use_container_width=True)

    if fetch_clicked:
        with st.spinner("⏳ Fetching articles..."):
            try:
                st.session_state["latest_news"] = fetch_latest_news(query=topic, n_articles=5)
            except NewsAPIError as exc:
                st.session_state["latest_news"] = pd.DataFrame()
                st.error(f"❌ Unable to fetch latest news: {exc}", icon="❌")

    articles = st.session_state.get("latest_news")
    if articles is None:
        return

    if articles.empty:
        st.info("No articles found. Check your NEWS_API_KEY environment variable or try another topic.", icon="ℹ️")
        return

    st.markdown(f"### 📄 Found {len(articles)} Articles")

    try:
        artifacts = load_selected_artifacts(selected_model, models_dir)
    except FileNotFoundError as exc:
        st.error(f"❌ Missing model artifact for real-time analysis: {exc}", icon="❌")
        return

    for index, article in articles.iterrows():
        title = article.get("title") or "Untitled article"
        source = article.get("source") or "Unknown source"
        description = article.get("description") or ""
        url = article.get("url") or ""

        with st.expander(f"**{index + 1}. {title}**", expanded=index == 0):
            st.caption(f"📰 {source}")
            if description:
                st.markdown(description)
            if url:
                st.link_button("🔗 Read Full Article", url, use_container_width=True)

            if st.button("🔍 Analyze This Article", key=f"analyze_realtime_{index}", use_container_width=True):
                article_text = article_body_from_row(article)
                if not article_text.strip():
                    st.warning("⚠️ This article does not include enough text to analyze.")
                    continue

                result = predict_with_selected_model(article_text, selected_model, artifacts)
                display_label = display_label_for_confidence(result["label"], result["confidence"])

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("🎯 Prediction", display_label)
                with col2:
                    render_confidence_metric("Confidence", result["confidence"])

    render_article_comparison(articles, selected_model, models_dir)


def prediction_badge(label: str) -> str:
    """Return a color-coded HTML badge for a prediction label."""
    color = "#16a34a" if label == "Real" else "#dc2626" if label == "Fake" else "#475569"
    return (
        f"<span style='display:inline-block;padding:0.25rem 0.6rem;border-radius:999px;"
        f"background:{color};color:white;font-weight:700;font-size:0.85rem;'>{label}</span>"
    )


def render_compared_article(article: pd.Series, result: dict) -> None:
    """Render one article in the comparison view."""
    title = article.get("title") or "Untitled article"
    description = article.get("description") or "No description available."
    display_label = display_label_for_confidence(result["label"], result["confidence"])

    label_emoji = "✅" if result["label"] == "Real" else "❌"
    badge_class = "badge-real" if result["label"] == "Real" else "badge-fake"

    st.markdown(f"""
    <div style="padding: 1.5rem; background: #f8fafc; border: 2px solid #e2e8f0; border-radius: 12px;">
        <h4 style="margin-top: 0; color: #0f172a;">{title}</h4>
        <p style="color: #64748b; margin: 1rem 0;">{description}</p>
        <div style="display: flex; gap: 1rem; align-items: center; margin-top: 1rem;">
            <span class="{badge_class}" style="display: inline-block; padding: 0.5rem 1rem; border-radius: 8px; font-weight: 700; font-size: 0.95rem;">
                {label_emoji} {display_label}
            </span>
            <span style="color: #64748b; font-weight: 600;">
                🎯 {result['confidence']:.1%}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_article_comparison(articles: pd.DataFrame, selected_model: str, models_dir: Path) -> None:
    """Render a two-article comparison section for fetched news."""
    st.markdown("---")
    st.subheader("⚖️ Compare Articles")

    if len(articles) < 2:
        st.info("Fetch at least two articles to compare predictions.", icon="ℹ️")
        return

    article_options = {
        f"{index + 1}. {row.get('title') or 'Untitled article'}": index
        for index, row in articles.iterrows()
    }
    option_labels = list(article_options)
    select_col_1, select_col_2 = st.columns(2)
    left_label = select_col_1.selectbox("📰 First Article", option_labels, index=0, key="compare_left")
    right_label = select_col_2.selectbox("📰 Second Article", option_labels, index=1 if len(option_labels) > 1 else 0, key="compare_right")

    if st.button("⚖️ Compare Selected Articles", use_container_width=True):
        left_index = article_options[left_label]
        right_index = article_options[right_label]
        if left_index == right_index:
            st.warning("⚠️ Choose two different articles to compare.", icon="⚠️")
            return

        try:
            artifacts = load_selected_artifacts(selected_model, models_dir)
            left_article = articles.loc[left_index]
            right_article = articles.loc[right_index]
            left_result = predict_with_selected_model(article_body_from_row(left_article), selected_model, artifacts)
            right_result = predict_with_selected_model(article_body_from_row(right_article), selected_model, artifacts)
        except FileNotFoundError as exc:
            st.error(f"❌ Missing model artifact for comparison: {exc}", icon="❌")
            return
        except Exception as exc:
            st.error(f"❌ Unable to compare selected articles: {exc}", icon="❌")
            return

        left_col, right_col = st.columns(2)
        with left_col:
            render_compared_article(left_article, left_result)
        with right_col:
            render_compared_article(right_article, right_result)

        st.markdown("---")
        st.markdown("### 📊 Comparison Summary")

        left_display_label = display_label_for_confidence(left_result["label"], left_result["confidence"])
        right_display_label = display_label_for_confidence(right_result["label"], right_result["confidence"])

        if left_display_label != right_display_label:
            st.warning(f"🔀 **Prediction Difference**: {left_display_label} vs {right_display_label}", icon="⚠️")
        else:
            st.success(f"✅ **Same Prediction**: Both articles classified as {left_display_label}", icon="✅")

        if left_result["confidence"] is not None and right_result["confidence"] is not None:
            confidence_gap = abs(left_result["confidence"] - right_result["confidence"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Left Confidence", f"{left_result['confidence']:.1%}")
            col2.metric("Confidence Gap", f"{confidence_gap:.1%}")
            col3.metric("Right Confidence", f"{right_result['confidence']:.1%}")


def main() -> None:
    apply_styles()

    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("## 🔍")
    with col2:
        st.markdown("### News Intelligence System")
        st.caption("🎯 Analyze article credibility • 🔬 Understand model behavior • 📊 Topic insights • ⚠️ Severity scoring")

    st.divider()

    # Sidebar configuration
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.divider()

        selected_model = st.selectbox(
            "🤖 Model Selection",
            ["Logistic Regression", "BERT"],
            help="BERT is recommended for real-world news (better generalization to unseen domains)"
        )

        st.caption("📁 Artifact Paths")
        models_dir = Path(st.text_input("Models directory", value=str(MODELS_DIR), disabled=True))
        topics_dir = Path(st.text_input("Topics directory", value=str(TOPICS_DIR), disabled=True))

        st.divider()
        st.caption("💡 Tips")
        st.info(
            "**BERT** performs better on real-world news from diverse sources. "
            "**Logistic Regression** is faster but trained only on political news.",
            icon="ℹ️"
        )
        st.caption("Run `python -m src.train` and `python -m src.topic_modeling` to generate artifacts.")

    # Main content area with tabs
    tab1, tab2, tab3 = st.tabs(["📰 Manual Analysis", "🔄 Real-Time News", "📊 Model Info"])

    with tab1:
        st.markdown("### 📄 Analyze an Article")

        article_text = st.text_area(
            "Paste article text here",
            height=200,
            placeholder="Paste a full news article or excerpt...",
            label_visibility="collapsed"
        )

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            pass
        with col2:
            pass
        with col3:
            analyze = st.button("🔍 Analyze", type="primary", use_container_width=True, disabled=not article_text.strip())

        download_nltk_resources()

        if analyze:
            try:
                render_article_analysis(article_text, selected_model, models_dir, topics_dir)
            except FileNotFoundError as exc:
                st.error(f"❌ Missing artifact: {exc}")
            except Exception as exc:
                st.error(f"❌ Unable to analyze the article: {exc}")
        else:
            st.info("👆 Paste an article and click 'Analyze' to begin", icon="ℹ️")

    with tab2:
        render_real_time_news_analysis(selected_model, models_dir)

    with tab3:
        st.markdown("### ℹ️ About This System")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            **🎯 Purpose**
            Detect fake news and assess misinformation severity using ML models.

            **📊 Models**
            - Logistic Regression (Fast, interpretable)
            - BERT (Slow, accurate on diverse data)
            """)

        with col2:
            st.markdown("""
            **🔬 Analysis Includes**
            - Real/Fake classification
            - Confidence scoring
            - Topic extraction (LDA)
            - Feature importance
            - Severity assessment
            """)

        st.divider()
        st.markdown("**⚠️ Important**: Training data is heavily biased toward political news. BERT recommended for real-world articles.")


if __name__ == "__main__":
    main()
