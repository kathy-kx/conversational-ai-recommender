"""
Singleton data loader.

All modules import from here — data files are read once at startup.
The expensive n×n cosine-similarity matrix is deferred until first use.
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity as _cosine_similarity

# Project root: app/core/data.py → up three levels
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DATA_DIR   = os.path.join(_ROOT, "data")
_MODELS_DIR = os.path.join(_ROOT, "models")

# Populated by _load() at module import
books_df: pd.DataFrame = None
tfidf_matrix = None
tfidf_vectorizer = None
indices: pd.Series = None
ALL_GENRES: list = None
DESC_LEN_MEDIAN: float = None

# Lazy — only computed on first call to get_cosine_sim()
_cosine_sim = None


def get_cosine_sim():
    """Return the full n×n cosine-similarity matrix, computing it on first call."""
    global _cosine_sim
    if _cosine_sim is None:
        print("Computing cosine similarity matrix (one-time)…")
        _cosine_sim = _cosine_similarity(tfidf_matrix, tfidf_matrix)
        print("Cosine similarity matrix ready.")
    return _cosine_sim


def _load() -> None:
    global books_df, tfidf_matrix, tfidf_vectorizer, indices, ALL_GENRES, DESC_LEN_MEDIAN

    books_df = pd.read_csv(os.path.join(_DATA_DIR, "books_with_clusters.csv"))
    tfidf_matrix = load_npz(os.path.join(_MODELS_DIR, "tfidf_matrix.npz"))
    tfidf_vectorizer = joblib.load(os.path.join(_MODELS_DIR, "tfidf_vectorizer.pkl"))

    # Merge rating columns from Books.csv
    books_raw = pd.read_csv(os.path.join(_DATA_DIR, "Books.csv"))
    books_raw["_title_lower"] = books_raw["title"].str.lower().str.strip()
    books_df["_title_lower"] = books_df["Title"].str.lower().str.strip()
    books_raw_dedup = books_raw.drop_duplicates(subset=["_title_lower"])
    books_df = books_df.merge(
        books_raw_dedup[["_title_lower", "average_rating", "ratings_count"]],
        on="_title_lower",
        how="left",
    ).drop(columns=["_title_lower"])
    books_df["average_rating"] = books_df["average_rating"].fillna(
        books_df["average_rating"].median()
    )
    books_df["ratings_count"] = books_df["ratings_count"].fillna(0)

    indices = pd.Series(books_df.index, index=books_df["Title"]).drop_duplicates()
    ALL_GENRES = books_df["keyword_category"].unique().tolist()
    DESC_LEN_MEDIAN = books_df["description_clean"].str.split().str.len().median()

    print(f"Data loaded: {len(books_df)} books, {len(ALL_GENRES)} genres.")


_load()
