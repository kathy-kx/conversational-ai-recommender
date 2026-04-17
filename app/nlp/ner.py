"""
NER-based user preference parser.

Extracts genre preferences, author names, reading level, and book titles
from free-text user input, with per-mention sentiment analysis.
"""
import re
from typing import Dict, List, Optional

import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("spaCy model missing — run: python -m spacy download en_core_web_sm")
    nlp = None

KNOWN_GENRES = [
    "fiction", "history", "military", "travel",
    "romantic", "medical", "business", "scientific", "psychology",
    "biography", "other",
]

GENRE_ALIASES = {
    "sci-fi": "scientific",
    "scifi": "scientific",
    "scify": "scientific",
    "science fiction": "scientific",
    "science-fiction": "scientific",
    "mystery": "fiction",
    "mistery": "fiction",
    "thriller": "fiction",
    "horror": "fiction",
    "fantasy": "fiction",
    "fantasey": "fiction",
    "fantsy": "fiction",
    "non-fiction": "other",
    "nonfiction": "other",
    "self-help": "psychology",
    "selfhelp": "psychology",
    "romance": "romantic",
    "war": "military",
    "historical": "history",
    "memoir": "biography",
    "autobiograph": "biography",
}

POSITIVE_WORDS = [
    "like", "love", "enjoy", "prefer", "interested", "want", "looking for",
    "align with my taste", "based on what i enjoy", "based on my taste",
    "suggest", "show me", "recommend", "find me",
]
NEGATIVE_WORDS = [
    "don't like", "dont like", "do not like",
    "don't enjoy", "dont enjoy",
    "hate", "dislike", "not like", "avoid",
]


class UserPreferences:
    def __init__(self):
        self.preferred_genres: List[str] = []
        self.disliked_genres: List[str] = []
        self.liked_authors: List[str] = []
        self.disliked_authors: List[str] = []
        self.reading_level: Optional[str] = None
        self.past_feedback: List[Dict] = []

    def to_dict(self) -> dict:
        return {
            "preferred_genres": self.preferred_genres,
            "disliked_genres": self.disliked_genres,
            "liked_authors": self.liked_authors,
            "disliked_authors": self.disliked_authors,
            "reading_level": self.reading_level,
            "past_feedback": self.past_feedback,
        }

    def update(self, other: dict) -> None:
        """Overwrite fields from a stored session dict."""
        for key in ("preferred_genres", "disliked_genres", "liked_authors", "disliked_authors"):
            if key in other and isinstance(other[key], list):
                setattr(self, key, other[key])
        if "reading_level" in other:
            self.reading_level = other["reading_level"]
        if "past_feedback" in other and isinstance(other["past_feedback"], list):
            self.past_feedback = other["past_feedback"]

    def __repr__(self) -> str:
        return f"UserPreferences({self.to_dict()})"


# ── Internal helpers ───────────────────────────────────────────────────────────

def _sentiment_before(text_lower: str, pos: int) -> str:
    """Check the 50-character window before *pos* for negative sentiment."""
    window = text_lower[max(0, pos - 50): pos]
    return "negative" if any(neg in window for neg in NEGATIVE_WORDS) else "positive"


# ── Extraction functions ───────────────────────────────────────────────────────

def extract_genre_mentions(text: str) -> Dict[str, List[str]]:
    """Return {"positive": [...], "negative": [...]} genre lists."""
    text_lower = text.lower()
    result: Dict[str, List[str]] = {"positive": [], "negative": []}

    def _add(genre: str, pos: int) -> None:
        key = _sentiment_before(text_lower, pos)
        if genre not in result[key]:
            result[key].append(genre)

    # Aliases first (prevents "science fiction" being double-matched by "fiction")
    for alias, mapped in GENRE_ALIASES.items():
        pos = text_lower.find(alias)
        if pos != -1:
            _add(mapped, pos)

    for genre in KNOWN_GENRES:
        pos = text_lower.find(genre)
        if pos != -1:
            _add(genre, pos)

    return result


def extract_author_mentions(text: str, nlp_model=None) -> Dict[str, List[str]]:
    """Use spaCy PERSON entities to find author names."""
    model = nlp_model or nlp
    result: Dict[str, List[str]] = {"positive": [], "negative": []}
    if model is None:
        return result

    is_negative = any(neg in text.lower() for neg in NEGATIVE_WORDS)
    for ent in model(text).ents:
        if ent.label_ == "PERSON":
            author = ent.text.strip()
            key = "negative" if is_negative else "positive"
            if author not in result[key]:
                result[key].append(author)
    return result


def extract_reading_level(text: str) -> Optional[str]:
    text_lower = text.lower()
    if any(w in text_lower for w in ("easy", "beginner", "simple", "light")):
        return "beginner"
    if any(w in text_lower for w in ("complex", "advanced", "challenging", "difficult")):
        return "advanced"
    if any(w in text_lower for w in ("intermediate", "moderate")):
        return "intermediate"
    return None


def extract_book_titles(text: str) -> List[str]:
    """Extract text enclosed in straight or curly double-quotes."""
    matches = re.findall(r'"([^"]+)"|"([^"]+)"', text)
    return [m[0] or m[1] for m in matches]


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_user_input(text: str, nlp_model=None) -> UserPreferences:
    prefs = UserPreferences()

    genres = extract_genre_mentions(text)
    prefs.preferred_genres = genres["positive"]
    prefs.disliked_genres = genres["negative"]

    authors = extract_author_mentions(text, nlp_model)
    prefs.liked_authors = authors["positive"]
    prefs.disliked_authors = authors["negative"]

    prefs.reading_level = extract_reading_level(text)

    for title in extract_book_titles(text):
        liked = any(p in text.lower() for p in POSITIVE_WORDS)
        disliked = any(n in text.lower() for n in NEGATIVE_WORDS)
        if liked or disliked:
            prefs.past_feedback.append({"book": title, "liked": liked})

    return prefs


def merge_with_session_memory(current: UserPreferences, stored: dict) -> UserPreferences:
    """
    Merge current-turn preferences with persisted session data.
    A newly expressed dislike removes the genre from liked (and vice versa).
    """
    merged = UserPreferences()
    merged.update(stored)

    for genre in current.preferred_genres:
        if genre in merged.disliked_genres:
            merged.disliked_genres.remove(genre)
        if genre not in merged.preferred_genres:
            merged.preferred_genres.append(genre)

    for genre in current.disliked_genres:
        if genre in merged.preferred_genres:
            merged.preferred_genres.remove(genre)
        if genre not in merged.disliked_genres:
            merged.disliked_genres.append(genre)

    if current.reading_level:
        merged.reading_level = current.reading_level

    for fb in current.past_feedback:
        if fb not in merged.past_feedback:
            merged.past_feedback.append(fb)

    return merged
