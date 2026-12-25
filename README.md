# Movie Recommender System Using Collaborative Filtering (SVD)

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project predicts movie ratings and generates top-N recommendations from community rating behaviour, using **matrix factorisation via Singular Value Decomposition (SVD)**. It serves both existing users and newly onboarded users (the cold-start problem).

| Task | Method |
|------|--------|
| Rating prediction | SVD with user and movie biases, trained by SGD (written in NumPy) |
| Top-N ranking | PureSVD (truncated SVD of the user-item matrix) |
| New user, no data | Weighted popularity, optionally filtered by genre |
| New user, a few ratings | Fold-in onto the learned movie factors |

---

## 📂 Project Structure

```
Movie-Recommender-using-Collaborative-Filtering/
│
├── data/
│   └── Movie_Ratings.xlsx           <- Sheets: movies, users, ratings, citation (not committed)
├── models/                          <- Created by the notebook (not committed)
│   └── svd_recommender.npz
├── movie_recommender_svd.ipynb      <- Executed notebook: EDA, modelling and evaluation
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🗂️ Dataset
**MovieLens 100K** from GroupLens: 100,000 ratings (1 to 5) by 943 users on 1,682 movie IDs, with genres and user demographics. Its terms restrict redistribution, so the file is not committed. Place `Movie_Ratings.xlsx` in `data/`.

**Cleaning:** 18 repeated movie titles were merged, leaving 1,664 movies and 99,693 ratings (93.65% sparse).

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Open the notebook, then run all cells
jupyter notebook movie_recommender_svd.ipynb
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 📊 Key Results (Held-Out Test Set)

Each user's ratings were split 80% train, 10% validation and 10% test.

### Rating prediction (lower is better)

| Model | RMSE | MAE |
|-------|------|-----|
| Global mean | 1.1112 | 0.9328 |
| User + movie bias | 0.9417 | 0.7442 |
| **SVD (100 factors)** | **0.9076** | **0.7156** |

### Top-10 recommendation (higher is better)

| Model | Precision@10 | Recall@10 | NDCG@10 |
|-------|--------------|-----------|---------|
| Most popular | 0.0792 | 0.1427 | 0.1315 |
| SVD rating model | 0.0574 | 0.0715 | 0.0769 |
| **PureSVD (20 factors)** | **0.1791** | **0.3393** | **0.3220** |

### New users (100 users unseen in training)

| Ratings given | 0 | 1 | 5 | 10 | 15 |
|---------------|---|---|---|----|----|
| RMSE | 1.0994 | 1.0832 | 1.0106 | 0.9853 | 0.9704 |

---

## 🔍 Key Insights
- The best model for predicting ratings was not the best for ranking, so PureSVD chooses the list and the SVD rating model shows the predicted score.
- Predictions for new users improve steadily as they rate more movies.
- The top 20% of movies receive 64.4% of all ratings.

## ⚠️ Limitations
- Random split (the file has no timestamps), older films, and a tendency to favour popular titles.
- A movie with no ratings cannot be recommended by collaborative filtering alone.

## 📚 Reference
F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015. https://doi.org/10.1145/2827872
