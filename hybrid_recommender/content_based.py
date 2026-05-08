import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from hybrid_recommender.preprocessing import load_and_preprocess


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity on movie genres."""

    def __init__(self):
        self.movies = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None  # title → index

    def fit(self, movies: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)

        # Build TF-IDF matrix on cleaned genres
        tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = tfidf.fit_transform(self.movies["genres_clean"])

        # Cosine similarity matrix
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # Map title → dataframe index
        self.indices = pd.Series(
            self.movies.index, index=self.movies["title"]
        ).drop_duplicates()

        print(f"[Content-Based] Fitted on {len(self.movies):,} movies | "
              f"TF-IDF shape: {self.tfidf_matrix.shape}")

    def recommend(self, title: str, n: int = 10) -> pd.DataFrame:
        """Return top-n movies similar to the given title."""
        if title not in self.indices:
            raise ValueError(f"Movie '{title}' not found in dataset.")

        idx = self.indices[title]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1 : n + 1]  # exclude itself

        movie_indices = [i[0] for i in sim_scores]
        scores       = [round(i[1], 4) for i in sim_scores]

        result = self.movies.iloc[movie_indices][["movieId","title","genres"]].copy()
        result["cb_score"] = scores
        return result.reset_index(drop=True)

    def score_for_user(self, liked_movie_ids: list, candidate_ids: list) -> pd.Series:
        """
        Given a list of movie IDs the user liked, return average CB similarity
        score for each candidate movie ID.
        """
        id_to_idx = pd.Series(self.movies.index, index=self.movies["movieId"]).drop_duplicates()

        liked_indices = [id_to_idx[m] for m in liked_movie_ids if m in id_to_idx.index]
        if not liked_indices:
            return pd.Series(0.0, index=candidate_ids)

        candidate_indices = [id_to_idx[m] for m in candidate_ids if m in id_to_idx.index]

        # Average similarity between each candidate and all liked movies
        sim_matrix = self.cosine_sim[np.ix_(candidate_indices, liked_indices)]
        avg_sim = sim_matrix.mean(axis=1)

        return pd.Series(avg_sim, index=[
            self.movies.loc[i, "movieId"] for i in candidate_indices
        ])


# Quick test 
if __name__ == "__main__":
    movies, _ = load_and_preprocess()
    cb = ContentBasedRecommender()
    cb.fit(movies)

    print("\nTop 10 movies similar to 'Toy Story (1995)':")
    print(cb.recommend("Toy Story (1995)", n=10).to_string(index=False))
