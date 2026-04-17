"""
Intent detection.

Routes a user message to one of the six recommendation strategies that
correspond to the Competency Questions defined in Assignment 4.
"""
import re
from typing import Optional

from ..core import data as _data
from ..nlp.ner import UserPreferences

POPULAR_SIGNALS = [
    "popular", "highly rated", "well-reviewed", "best", "top rated",
    "top books", "well rated", "most read", "highest rated", "highest-rated",
    "trending",
]
SIMILAR_SIGNALS = [
    "similar to", "simlar to", "books like", "like the book", "just like",
    "something like", "what else is like", "else like", "like it",
    "could you suggest books similar", "suggest.*similar",
    "comparable to", "comparable",
]
AUTHOR_SIGNALS = [
    "by ", "written by", "books by", "author", "'s books", "s books",
    "has written", "what has", "written",
]
BEGINNER_SIGNALS = [
    "beginner", "easy", "simple", "light read", "introductory",
    "intro-level", "entry level", "entry-level", "for beginners",
    "starting out", "starter", "new to",
]
PREF_PHRASES = [
    "based on my preferences", "my preferences", "based on my taste",
    "my taste", "what i like", "recommend based on",
]
RESET_PHRASES = [
    "start over", "reset", "forget everything", "clear my preferences",
    "forget what i said", "new conversation", "start fresh", "clear history",
]

_SIMILAR_TITLE_PATTERNS = [
    re.compile(r"similar to\s+(.+?)(?:\?|!|\.|$)", re.I),
    re.compile(r"books?\s+like\s+(.+?)(?:\?|!|\.|$)", re.I),
    re.compile(r"like the book\s+(.+?)(?:\?|!|\.|$)", re.I),
    re.compile(r"just like\s+(.+?)(?:\?|!|\.|$)", re.I),
    re.compile(r"something like\s+(.+?)(?:\?|!|\.|$)", re.I),
    re.compile(r"(?:loved|enjoyed|finished|read)\s+(.+?),", re.I),
    re.compile(r"(?:loved|enjoyed|finished|read)\s+(.+?)(?:\?|!|\.|$)", re.I),
]


def extract_reference_title(message: str) -> Optional[str]:
    """Pull a validated book title out of a 'similar to X' query."""
    # Import here to avoid a circular dependency at module load time
    from .recommender import get_book_index

    for pattern in _SIMILAR_TITLE_PATTERNS:
        m = pattern.search(message)
        if m:
            candidate = m.group(1).strip().rstrip("?!.,")
            if get_book_index(candidate) is not None:
                return candidate
            lower = candidate.lower()
            partial = [t for t in _data.books_df["Title"] if lower in t.lower()]
            if partial:
                return partial[0]
    return None


def detect_intent(message: str, prefs: UserPreferences) -> str:
    """
    Returns one of:
      'recommend_similar' | 'recommend_popular' | 'recommend_beginner' |
      'find_by_author'    | 'recommend_by_genre' |
      'recommend_by_preference_prompt' | 'general_search'
    """
    text = message.lower()

    # CQ2 checked before CQ3 to prevent person-names in titles triggering author search
    if any(s in text for s in SIMILAR_SIGNALS):
        return "recommend_similar"
    if any(s in text for s in POPULAR_SIGNALS):
        return "recommend_popular"
    if prefs.reading_level == "beginner" or any(s in text for s in BEGINNER_SIGNALS):
        return "recommend_beginner"
    if prefs.liked_authors or any(s in text for s in AUTHOR_SIGNALS):
        return "find_by_author"
    if prefs.preferred_genres or prefs.disliked_genres:
        return "recommend_by_genre"
    if any(p in text for p in PREF_PHRASES):
        return "recommend_by_preference_prompt"
    return "general_search"
