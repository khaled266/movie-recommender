import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from hybrid_recommender.preprocessing import load_and_preprocess
from hybrid_recommender.content_based import ContentBasedRecommender
from hybrid_recommender.collaborative import CollaborativeFilteringRecommender


class HybridRecommender:
    """
    Combines Content-Based (CB) and Collaborative Filtering (CF) scores
    using a weighted average after Min-Max normalization.

    Final score = alpha * CF_norm + (1 - alpha) * CB_norm
    """

    def __init__(self, alpha: float = 0.6):
        """
        Parameters
        ----------
        alpha : float
            Weight given to CF scores (0 = pure CB, 1 = pure CF).
            Default 0.6 gives slight edge to CF.
        """
        self.alpha = alpha
        self.cb = ContentBasedRecommender()
        self.cf = CollaborativeFilteringRecommender()
        self.movies = None
        self.ratings = None

    def fit(self, movies: pd.DataFrame, ratings: pd.DataFrame):
        self.movies  = movies
        self.ratings = ratings
        self.cb.fit(movies)
        self.cf.fit(ratings, movies)
        print(f"\n[Hybrid] Ready  |  alpha(CF)={self.alpha}  "
              f"alpha(CB)={round(1-self.alpha,2)}")

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Return top-n hybrid recommendations for a given user."""

        # Movies this user has already rated
        user_ratings = self.ratings[self.ratings["userId"] == user_id]
        rated_ids    = set(user_ratings["movieId"])

        # Top-rated movies by this user  (to derive CB signal)
        liked_ids = set(
            user_ratings.nlargest(20, "rating")["movieId"]
        )

        # Candidate pool: unseen movies 
        candidates = self.movies[~self.movies["movieId"].isin(rated_ids)].copy()

        # CF scores 
        candidates["cf_raw"] = candidates["movieId"].apply(
            lambda mid: self.cf.predict(user_id, mid)
        )

        # CB scores 
        cb_scores = self.cb.score_for_user(
            list(liked_ids), list(candidates["movieId"])
        )
        candidates["cb_raw"] = candidates["movieId"].map(cb_scores).fillna(0)

        # Normalise both to [0, 1] 
        scaler = MinMaxScaler()
        candidates[["cf_norm", "cb_norm"]] = scaler.fit_transform(
            candidates[["cf_raw", "cb_raw"]]
        )

        # Weighted average 
        candidates["hybrid_score"] = (
            self.alpha * candidates["cf_norm"] +
            (1 - self.alpha) * candidates["cb_norm"]
        )

        top = candidates.nlargest(n, "hybrid_score")[
            ["movieId", "title", "genres",
             "cf_raw", "cb_raw", "hybrid_score"]
        ].copy()

        top.rename(columns={"cf_raw": "cf_score", "cb_raw": "cb_score"}, inplace=True)
        top = top.round(4).reset_index(drop=True)
        return top

    def evaluate(self):
        """Delegate evaluation to the CF model (RMSE / MAE on test split)."""
        return self.cf.evaluate()


# Quick test 
if __name__ == "__main__":
    movies, ratings = load_and_preprocess()
    hybrid = HybridRecommender(alpha=0.6)
    hybrid.fit(movies, ratings)
    hybrid.evaluate()

    print("\n── Top 10 Hybrid Recommendations for User 1 ──")
    recs = hybrid.recommend(user_id=1, n=10)
    print(recs.to_string(index=False))
