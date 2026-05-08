import pandas as pd
import numpy as np
import os

def _find_data_file(filename):
    
    candidates = [
        os.path.join(os.path.dirname(__file__), filename),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), filename),
        os.path.join(os.getcwd(), filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}'. Searched in:\n" +
        "\n".join(f"  {p}" for p in candidates)
    )

def load_and_preprocess():
    movies  = pd.read_csv(_find_data_file("movies.csv"))
    ratings = pd.read_csv(_find_data_file("ratings.csv"))

    movies.drop_duplicates(subset="movieId", inplace=True)
    movies.dropna(subset=["title", "genres"], inplace=True)
    movies = movies[movies["genres"] != "(no genres listed)"]
    movies["genres_clean"] = movies["genres"].str.replace("|", " ", regex=False)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$").astype(float)

    ratings.drop_duplicates(inplace=True)
    ratings.dropna(inplace=True)
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5.0)]
    if "timestamp" in ratings.columns:
        ratings.drop(columns=["timestamp"], inplace=True)
    ratings = ratings[ratings["movieId"].isin(set(movies["movieId"]))]

    print("=" * 45)
    print("       DATA PREPROCESSING SUMMARY")
    print("=" * 45)
    print(f"  Movies     : {len(movies):,}")
    print(f"  Ratings    : {len(ratings):,}")
    print(f"  Users      : {ratings['userId'].nunique():,}")
    print(f"  Avg rating : {ratings['rating'].mean():.2f}")
    print(f"  Movies w/o year: {movies['year'].isna().sum()}")
    print("=" * 45)

    return movies, ratings
