# 🎬 IMDb Movie Review Sentiment Analysis (NLP)

A text classification pipeline that predicts sentiment (positive/negative) from raw movie review text, trained on the real, full **50,000-review IMDb dataset**.

## 🎯 Highlights

- **Real dataset**: 50,000 IMDb reviews, perfectly balanced (25K positive / 25K negative)
- **Classical NLP done right**: TF-IDF (unigrams + bigrams) — still a very strong, fast, interpretable baseline
- **3-way model comparison**: Logistic Regression vs Linear SVM vs Naive Bayes
- **Interpretability**: extracts the actual words driving each prediction from model coefficients
- **Interactive Streamlit app** with live text input and example buttons

## 📊 Results

| Model | Accuracy | F1-Score |
|---|---|---|
| Logistic Regression | ~89% | ~0.89 |
| Linear SVM | ~89% | ~0.89 |
| Naive Bayes | ~86% | ~0.86 |

### Word Clouds by Sentiment
![Word Clouds](images/wordclouds.png)

### Most Predictive Words
![Predictive Words](images/predictive_words.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## 🗂️ Project Structure

```
sentiment_project/
├── IMDb_Sentiment_Analysis.ipynb   # Full notebook (EDA → TF-IDF → models → interpretability)
├── app.py                           # Streamlit app
├── data/IMDB_Dataset.csv            # Real 50K review dataset
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── images/
└── requirements.txt
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# or
jupyter notebook IMDb_Sentiment_Analysis.ipynb
```

## 🧠 Methodology

1. **Cleaning** — strip HTML tags (`<br />`), keep only letters, lowercase
2. **Vectorization** — TF-IDF, 20,000 features, unigrams + bigrams, `sublinear_tf=True`
3. **Models** — Logistic Regression, Linear SVM (calibrated for probabilities), Multinomial Naive Bayes
4. **Interpretability** — top 15 most positive/negative coefficient words extracted directly

## 🛠️ Tech Stack

`scikit-learn` · `pandas` · `wordcloud` · `matplotlib` · `streamlit` · `joblib`

## 📈 Future Improvements

- Fine-tuned transformer (DistilBERT) for a few extra accuracy points
- Aspect-based sentiment (acting vs plot vs visuals separately)
- Handle sarcasm/negation more explicitly with dependency parsing

---
*Built as part of an advanced ML portfolio.*
