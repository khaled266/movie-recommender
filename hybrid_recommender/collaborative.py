import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from hybrid_recommender.preprocessing import load_and_preprocess


class CollaborativeFilteringRecommender:
    """
    SVD-based Collaborative Filtering using the Surprise library.
    Includes user bias, item bias, and regularization — more accurate
    than manual scipy SVD.
    """

    def __init__(self, n_factors: int = 50, n_epochs: int = 20,
                 lr_all: float = 0.005, reg_all: float = 0.02):
        """
        Parameters
        ----------
        n_factors : int   — number of latent factors
        n_epochs  : int   — SGD training epochs
        lr_all    : float — learning rate
        reg_all   : float — regularization term
        """
        self.n_factors  = n_factors
        self.n_epochs   = n_epochs
        self.lr_all     = lr_all
        self.reg_all    = reg_all

        self.model      = None
        self.movies     = None
        self.ratings    = None
        self._testset   = None   # pd.DataFrame — kept for hybrid/evaluation
        self._global_mean = None

    # ------------------------------------------------------------------ #
    #  FIT                                                                 #
    # ------------------------------------------------------------------ #
    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self.movies  = movies
        self.ratings = ratings
        self._global_mean = ratings["rating"].mean()

        # 80 / 20 split — keep testset as a plain DataFrame for evaluation
        train_df, self._testset = train_test_split(
            ratings, test_size=0.2, random_state=42
        )

        # Build Surprise Dataset from the training split
        reader   = Reader(rating_scale=(0.5, 5.0))
        surprise_data = Dataset.load_from_df(
            train_df[["userId", "movieId", "rating"]], reader
        )
        trainset = surprise_data.build_full_trainset()

        # Train Surprise SVD
        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=42,
            verbose=False,
        )
        self.model.fit(trainset)

        n_users  = ratings["userId"].nunique()
        n_movies = ratings["movieId"].nunique()
        print(f"[Collaborative] Surprise SVD fitted | "
              f"users={n_users}, items={n_movies}, "
              f"factors={self.n_factors}, epochs={self.n_epochs}")

    # ------------------------------------------------------------------ #
    #  PREDICT                                                             #
    # ------------------------------------------------------------------ #
    def predict(self, user_id: int, movie_id: int) -> float:
        """Return predicted rating for (user_id, movie_id)."""
        if self.model is None:
            return float(self._global_mean)
        pred = self.model.predict(str(user_id), str(movie_id))
        return float(pred.est)

    # ------------------------------------------------------------------ #
    #  EVALUATE                                                            #
    # ------------------------------------------------------------------ #
    def evaluate(self) -> tuple:
        """Compute RMSE and MAE on the held-out test split."""
        preds = self._testset.copy()
        preds["pred"] = preds.apply(
            lambda r: self.predict(int(r["userId"]), int(r["movieId"])), axis=1
        )
        errors = preds["rating"] - preds["pred"]
        rmse   = float(np.sqrt((errors ** 2).mean()))
        mae    = float(errors.abs().mean())
        print(f"[Collaborative] RMSE={rmse:.4f}  MAE={mae:.4f}")
        return rmse, mae

    def cross_validate(self, cv: int = 5) -> dict:
        """Run k-fold cross-validation using Surprise's built-in CV."""
        reader   = Reader(rating_scale=(0.5, 5.0))
        surprise_data = Dataset.load_from_df(
            self.ratings[["userId", "movieId", "rating"]], reader
        )
        model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=42,
            verbose=False,
        )
        results = cross_validate(model, surprise_data,
                                 measures=["RMSE", "MAE"],
                                 cv=cv, verbose=True)
        return results

    # ------------------------------------------------------------------ #
    #  RECOMMEND                                                           #
    # ------------------------------------------------------------------ #
    def recommend(self, user_id: int, movies: pd.DataFrame,
                  rated_ids: set, n: int = 10) -> pd.DataFrame:
        """Return top-n unseen movie recommendations for a user."""
        candidates = movies[~movies["movieId"].isin(rated_ids)].copy()
        candidates["cf_score"] = candidates["movieId"].apply(
            lambda mid: self.predict(user_id, mid)
        )
        top = candidates.nlargest(n, "cf_score")
        return top[["movieId", "title", "genres", "cf_score"]].reset_index(drop=True)


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    movies, ratings = load_and_preprocess()

    cf = CollaborativeFilteringRecommender(n_factors=50, n_epochs=20)
    cf.fit(ratings, movies)
    cf.evaluate()

    print("\n── 5-Fold Cross Validation ──")
    cf.cross_validate(cv=5)

    rated_by_user1 = set(ratings[ratings["userId"] == 1]["movieId"])
    print(f"\nUser 1 has rated {len(rated_by_user1)} movies.")
    print("\nTop 10 CF recommendations for User 1:")
    print(cf.recommend(1, movies, rated_by_user1, n=10).to_string(index=False))