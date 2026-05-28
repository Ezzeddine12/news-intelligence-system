# Push to GitHub - Step by Step

## 1️⃣ Create a GitHub Repository

Go to https://github.com/new and create a new repository:
- Name: `news-intelligence-system`
- Description: "Fake news detection with ML and transformers"
- Public or Private (your choice)
- **DO NOT** initialize with README (we already have one)

Copy the repository URL (e.g., `https://github.com/yourusername/news-intelligence-system.git`)

---

## 2️⃣ Initialize Git & Push

```bash
cd c:\Users\Ezzeddine\RealFakeNews_Detection_And_Prediction\news-intelligence-system

# Initialize git repo
git init

# Add all files
git add .

# Create first commit
git commit -m "Initial commit: Fake news detection system with ML and transformers

- Classical ML models (Logistic Regression, Naive Bayes)
- DistilBERT fine-tuning for contextual understanding
- LDA topic modeling for theme extraction
- Misinformation severity scoring
- Interactive Streamlit dashboard
- Real-time news integration via NewsAPI
- Includes 44K labeled articles + trained models"

# Add remote repository
git remote add origin https://github.com/yourusername/news-intelligence-system.git

# Push to GitHub (first time)
git branch -M main
git push -u origin main
```

Replace `yourusername` with your actual GitHub username!

---

## 3️⃣ Verify on GitHub

Go to https://github.com/yourusername/news-intelligence-system

You should see:
✅ README.md with beautiful documentation
✅ Source code (app/, src/)
✅ Data files (data/raw/*.csv)
✅ Trained models (models/)
✅ requirements.txt
✅ .gitignore

---

## 4️⃣ (Optional) Add GitHub Topics

On your GitHub repo page, add topics for discoverability:
- `fake-news-detection`
- `machine-learning`
- `nlp`
- `transformer`
- `streamlit`
- `distilbert`
- `lda-topic-modeling`

---

## Final Stats

Your repository will contain:
- 📄 Source code: ~230KB
- 📊 Data: 112MB (44K articles)
- 🤖 Models: 11MB (Logistic Regression, Naive Bayes, LDA, BERT artifacts)
- **Total: ~123MB** (easily under GitHub limits!)

---

## Troubleshooting

### "fatal: not a git repository"
```bash
git init
```

### "Permission denied" when pushing
Make sure you're using the correct GitHub URL and have authentication set up:
```bash
# For HTTPS (uses personal access token or password)
git remote set-url origin https://github.com/yourusername/news-intelligence-system.git

# For SSH (if you have SSH keys set up)
git remote set-url origin git@github.com:yourusername/news-intelligence-system.git
```

### Large files not pushing
GitHub has a 100MB file limit. Your largest files:
- Fake.csv: 60MB ✅
- True.csv: 52MB ✅
- Logistic Regression model: 40MB ✅

All are within limits!

---

That's it! Your project is ready for GitHub! 🚀
