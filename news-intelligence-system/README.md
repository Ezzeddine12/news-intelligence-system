# 🔍 News Intelligence System

An end-to-end machine learning system for **fake news detection**, **misinformation analysis**, and **thematic insights** using classical ML and transformer models.

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-green.svg)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff69b4.svg)](https://streamlit.io/)

---

## 📋 Overview

This project classifies news articles as **Real** or **Fake** with **98%+ accuracy** using:
- **Classical ML**: Logistic Regression, Random Forest, Naive Bayes
- **Deep Learning**: Fine-tuned DistilBERT transformer
- **NLP Analytics**: LDA topic modeling, sentiment analysis
- **Explainability**: Feature importance & token-level explanations
- **Severity Scoring**: Misinformation risk assessment

### ✨ Key Features

✅ Multi-model comparison framework  
✅ LDA topic modeling (discover dominant themes)  
✅ Misinformation severity scoring (confidence + sentiment + topic risk)  
✅ Model explainability (SHAP-style token importance for BERT)  
✅ Interactive Streamlit dashboard with real-time news integration  
✅ Domain drift detection for unreliable predictions  
✅ Beautiful, responsive UI with modern design  

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Optional: NewsAPI key for real-time news (free tier available)

### Installation

```bash
git clone https://github.com/yourusername/news-intelligence-system.git
cd news-intelligence-system

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset (Skip - Already Included!)

The Kaggle Fake News dataset is already included in this repo:
- `data/raw/True.csv` - 21,418 real news articles (52MB)
- `data/raw/Fake.csv` - 23,481 fake news articles (60MB)

**No download needed!** Just clone and run.

### Train Models

```bash
# Train classical ML models (2-3 minutes)
python -m src.train --data-path data/raw

# Train all models including DistilBERT (20-30 minutes, needs GPU)
python -m src.train --data-path data/raw  # BERT included by default

# Skip BERT for faster training
python -m src.train --data-path data/raw --skip-bert
```

### Run Topic Modeling

```bash
python -m src.topic_modeling --data-path data/raw --n-topics 8
```

### Launch Interactive Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## 📊 Architecture

```
Raw Data (44K articles)
    ↓
Data Loader (merge + shuffle + label)
    ↓
Preprocessing (clean + lemmatize)
    ├── Classical ML Path          ├── Transformer Path
    ↓                              ↓
TF-IDF Vectorizer          DistilBERT Tokenizer
    ↓                              ↓
├─ Logistic Regression      Fine-tuned BERT
├─ Random Forest            Sequence Classifier
└─ Naive Bayes                     ↓
    ↓                         BERT Predictions
Classical Predictions             ↓
    ↓                         Explainability
Explainability                 (Token Importance)
(Feature Importance)             ↓
    ↓                              ↓
    └──────────────────────────────┘
                   ↓
        Evaluation + Comparison
                   ↓
    ├─ Confusion Matrix
    ├─ Classification Report
    └─ Model Comparison CSV
                   ↓
        Topic Modeling (LDA)
                   ↓
    ├─ Topic Keywords
    ├─ Topic Distribution
    └─ Visualization Data
                   ↓
     Severity Scoring
     (Confidence + Sentiment + Topic Risk)
                   ↓
         Streamlit Dashboard
         (Interactive Analysis)
```

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **98.42%** | 98.42% | 98.42% | 98.42% |
| Naive Bayes | 94.28% | 94.28% | 94.28% | 94.28% |
| DistilBERT* | ~96-98% | ~96-98% | ~96-98% | ~96-98% |

*BERT results vary by training epoch; achieves best generalization to unseen domains

**Note**: Random Forest model was removed to reduce repository size (was 112MB)

---

## 🗂️ Project Structure

```
news-intelligence-system/
├── app/
│   └── streamlit_app.py          # Interactive dashboard
├── src/
│   ├── data_loader.py            # Load & preprocess data
│   ├── preprocessing.py           # Text cleaning pipeline
│   ├── vectorizer.py              # TF-IDF & embeddings
│   ├── models.py                  # Classical ML & BERT models
│   ├── train.py                   # Training pipeline
│   ├── evaluate.py                # Model evaluation
│   ├── explainability.py          # Feature & token importance
│   ├── topic_modeling.py          # LDA topic extraction
│   ├── severity_scoring.py        # Misinformation risk scoring
│   ├── real_time_news.py          # NewsAPI integration
│   ├── calibration.py             # Optional model calibration
│   └── debug_predictions.py       # Diagnostic tools
├── data/
│   ├── raw/                       # Raw CSV files (gitignored)
│   └── processed/                 # Processed data
├── models/                        # Trained artifacts (gitignored)
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── .gitignore                     # Git ignore rules
└── *.md                          # Documentation files
```

---

## 🎯 Usage Examples

### Analyze a Single Article

```python
from src.data_loader import load_csv
from src.preprocessing import preprocess_text
from src.models import predict_probabilities
import joblib

# Load model
model = joblib.load("models/logistic_regression/model.joblib")
vectorizer = joblib.load("models/logistic_regression/vectorizer.joblib")

# Prepare text
article = "Your news article here..."
processed = preprocess_text(article)
vector = vectorizer.transform([processed])

# Predict
prediction = model.predict(vector)[0]
confidence = predict_probabilities(model, vector)[0]
print(f"Prediction: {'Real' if prediction == 1 else 'Fake'}")
print(f"Confidence: {confidence.max():.1%}")
```

### Extract Topics

```python
from src.topic_modeling import run_topic_modeling
from src.data_loader import load_csv

df = load_csv("data/raw")
results = run_topic_modeling(df, n_topics=8)

# View top keywords per topic
print(results["topics"][["topic", "top_keywords"]])
```

### Score Misinformation Severity

```python
from src.severity_scoring import score_misinformation_severity

severity = score_misinformation_severity(
    text="Article text here...",
    model_confidence=0.92,
    predicted_label="Fake",
    topic_id=3
)

print(f"Risk Level: {severity['risk_label']}")  # Low/Medium/High
print(f"Risk Score: {severity['risk_score']}")  # 0.0-1.0
```

## ⚠️ Important Notes

### Domain Bias

The training data is **heavily biased toward political news**:
- Fake: politics, government, left-news, US news
- Real: Reuters wire service (politicsNews, worldnews)
- Missing: sports, business, tech, entertainment, health

**Solution**: Use **BERT** for real-world news analysis—it generalizes better to unseen domains. The app includes **domain drift warnings** to alert you when predictions might be unreliable.

### Environment Variables

Optional: Set API key for real-time news fetching:

```bash
# Windows
set NEWS_API_KEY=your_api_key_here

# Mac/Linux
export NEWS_API_KEY=your_api_key_here
```

Get a free API key: https://newsapi.org

---

## 🔬 Technical Stack

| Component | Technology |
|-----------|-----------|
| **ML Framework** | scikit-learn, PyTorch |
| **NLP** | Transformers (HuggingFace), NLTK |
| **Text Features** | TF-IDF, SentenceTransformers |
| **Topic Modeling** | Scikit-learn LDA |
| **Sentiment** | NLTK VADER |
| **Web UI** | Streamlit |
| **Data Processing** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **Serialization** | joblib |

---

## 📦 Dependencies

```
pandas                  # Data manipulation
numpy                   # Numerical computing
scikit-learn           # Classical ML
nltk                   # NLP preprocessing
transformers           # Hugging Face BERT
torch                  # PyTorch
sentence-transformers  # Dense embeddings
streamlit              # Dashboard
matplotlib             # Plotting
seaborn                # Statistical viz
requests               # HTTP library
```

See `requirements.txt` for exact versions.

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'numpy._core'"
**Solution**: Version mismatch. Reinstall dependencies:
```bash
pip install --upgrade scikit-learn numpy
```

### "Missing artifact" errors
**Solution**: Run training first:
```bash
python -m src.train --data-path data/raw
```

### Real-time news not working
**Solution**: Set `NEWS_API_KEY` environment variable (optional—app still works without it)

### BERT predictions very slow
**Solution**: Use GPU acceleration:
```bash
# Verify GPU available
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 🚀 Improvements & Future Work

- [ ] Multi-language support
- [ ] Fact-checking integration
- [ ] Source credibility scoring
- [ ] Real-time model retraining
- [ ] A/B testing framework
- [ ] Production deployment (Docker, Kubernetes)
- [ ] API endpoint (FastAPI)
- [ ] Database persistence
- [ ] User authentication
- [ ] Advanced explainability (SHAP)

---

## 📝 License

This project is provided for educational and research purposes.

---

## 👤 Author

Ezzeddine AYACHI
[GitHub](https://github.com/Ezzeddine12) | [LinkedIn](https://www.linkedin.com/in/ezzeddine-informatique/)

---

## 🙏 Acknowledgments

- Dataset: [Kaggle Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- Models: [Hugging Face Transformers](https://huggingface.co/)
- Dashboard: [Streamlit](https://streamlit.io/)

---

## ❓ Questions?

See the documentation files or open an issue on GitHub.

**Happy fake news fighting!** 🔍✨
