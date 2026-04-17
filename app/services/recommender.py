"""
Recommendation strategies.

Each public function returns BookResults = List[Tuple[pd.Series, float]],
where the float is the relevance / similarity score.
"""
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from ..core import data as _data

BookResults = List[Tuple[pd.Series, float]]

GENRE_SEED_QUERIES = {
    "scientific": "science fiction space future technology alien robot",
    "fiction":    "story novel adventure mystery thriller suspense",
    "history":    "history war historical world century event",
    "military":   "war battle soldier army military combat",
    "travel":     "journey travel adventure explore world",
    "romantic":   "love romance relationship heart feeling",
    "medical":    "doctor hospital medicine health disease",
    "business":   "business money success leadership management",
    "psychology": "mind psychology human behavior emotion self",
    "biography":  "life story memoir autobiography person",
    "other":      "book story world people",
}

_RELEVANCE_THRESHOLD = 0.05


# ── Lookup helper ──────────────────────────────────────────────────────────────

def get_book_index(title: str) -> Optional[int]:
    """Return the DataFrame row index for *title*, with fuzzy fallback."""
    if title in _data.indices:
        return int(_data.indices[title])
    matches = [i for i, t in enumerate(_data.books_df["Title"]) if title.lower() in t.lower()]
    return matches[0] if matches else None


# ── CQ2: similar to a known title ─────────────────────────────────────────────

def recommend_by_title(title: str, top_n: int = 5) -> BookResults:
    idx = get_book_index(title)
    if idx is None:
        return []
    cosine_sim = _data.get_cosine_sim()
    scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)
    scores = scores[1: top_n + 1]  # exclude the book itself
    return [(_data.books_df.iloc[i], round(float(s), 4)) for i, s in scores]


# ── Free-text / description search ────────────────────────────────────────────

def recommend_by_description(description: str, top_n: int = 5) -> BookResults:
    vec = _data.tfidf_vectorizer.transform([description])
    sims = cosine_similarity(vec, _data.tfidf_matrix).flatten()
    top_idx = sims.argsort()[-top_n:][::-1]
    return [
        (_data.books_df.iloc[i], round(float(sims[i]), 4))
        for i in top_idx
        if sims[i] > 0
    ]


# ── Preference filtering (shared by multiple strategies) ──────────────────────

def apply_preference_filtering(
    results: BookResults,
    preferred_genres: List[str] = None,
    disliked_genres: List[str] = None,
) -> BookResults:
    if not preferred_genres and not disliked_genres:
        return results
    out = []
    for book, score in results:
        genre = book.get("keyword_category", "")
        if disliked_genres and genre in disliked_genres:
            continue
        if preferred_genres and genre in preferred_genres:
            score *= 2.0
        out.append((book, score))
    out.sort(key=lambda x: x[1], reverse=True)
    return out


# ── CQ3: by author ─────────────────────────────────────────────────────────────

def recommend_by_author(author_name: str, top_n: int = 5) -> BookResults:
    mask = _data.books_df["Authors"].str.lower().str.contains(
        author_name.lower(), na=False
    )
    return [(row, 1.0) for _, row in _data.books_df[mask].head(top_n).iterrows()]


# ── CQ4: beginner-friendly ────────────────────────────────────────────────────

def recommend_beginner(genres: List[str] = None, top_n: int = 5) -> BookResults:
    pool = _data.books_df.copy()
    if genres:
        pool = pool[pool["keyword_category"].isin(genres)]
    pool = pool[pool["description_clean"].str.split().str.len() <= _data.DESC_LEN_MEDIAN]
    if pool.empty:
        pool = (
            _data.books_df if not genres
            else _data.books_df[_data.books_df["keyword_category"].isin(genres)]
        )
    return [(row, 1.0) for _, row in pool.sample(min(top_n, len(pool))).iterrows()]


# ── CQ5: popular / highly rated ───────────────────────────────────────────────

def recommend_popular(genres: List[str] = None, top_n: int = 5) -> BookResults:
    pool = _data.books_df.copy()
    if genres:
        pool = pool[pool["keyword_category"].isin(genres)]
    if pool.empty:
        pool = _data.books_df.copy()
    pool["_pop"] = pool["average_rating"] * np.log1p(pool["ratings_count"])
    pool = pool.sort_values("_pop", ascending=False)
    return [(row, round(float(row["_pop"]), 4)) for _, row in pool.head(top_n).iterrows()]


# ── CQ1/CQ6: by genre pool + TF-IDF seed ranking ──────────────────────────────

def recommend_by_genre(
    preferred_genres: List[str],
    disliked_genres: List[str] = None,
    top_n: int = 5,
) -> BookResults:
    pool = _data.books_df[_data.books_df["keyword_category"].isin(preferred_genres)]
    if disliked_genres:
        pool = pool[~pool["keyword_category"].isin(disliked_genres)]
    if pool.empty:
        pool = _data.books_df

    seed = " ".join(GENRE_SEED_QUERIES.get(g, g) for g in preferred_genres)
    pool_idx = pool.index.tolist()
    sims = cosine_similarity(
        _data.tfidf_vectorizer.transform([seed]),
        _data.tfidf_matrix[pool_idx],
    ).flatten()

    valid = np.where(sims >= _RELEVANCE_THRESHOLD)[0]
    if len(valid) == 0:
        valid = sims.argsort()[::-1][:top_n]

    top_candidates = valid[sims[valid].argsort()[::-1][: top_n * 3]]
    chosen = np.random.choice(
        top_candidates, size=min(top_n, len(top_candidates)), replace=False
    )
    return [(pool.iloc[rank], round(float(sims[rank]), 4)) for rank in chosen]
