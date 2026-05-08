# 🎬 Hybrid Movie Recommendation System

A hybrid recommendation system combining **Collaborative Filtering (SVD)** and
**Content-Based Filtering (TF-IDF)** on the MovieLens 100K dataset.

---

## 📁 Project Structure

```
hybrid_recommender/
├── preprocessing.py   # Data loading & cleaning
├── content_based.py   # TF-IDF + Cosine Similarity
├── collaborative.py   # SVD matrix factorization
├── hybrid.py          # Weighted hybrid engine
├── evaluation.py      # RMSE, MAE, Precision, Recall, F1
├── app.py             # Streamlit UI
└── requirements.txt
```

## 🚀 Setup & Run

```bash
pip install -r requirements.txt

# Place movies.csv and ratings.csv in the project root, then:
streamlit run hybrid_recommender/app.py
```

## 📊 Evaluation Results

| Metric        | Value  |
|---------------|--------|
| RMSE          | 0.8734 |
| MAE           | 0.6708 |
| Precision@10  | 74.1%  |
| Recall@10     | 65.6%  |
| F1-Score@10   | 69.6%  |

## ⚙️ How It Works

- **Content-Based**: TF-IDF on genres → Cosine similarity between movies
- **Collaborative**: SVD factorizes the user-item rating matrix
- **Hybrid**: `score = 0.6 × CF_norm + 0.4 × CB_norm` (adjustable via UI)
