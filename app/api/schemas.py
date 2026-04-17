"""
Pydantic request / response models for all API endpoints.
"""
from typing import Dict, List, Optional

from pydantic import BaseModel


# ── /recommend ────────────────────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    query: str
    preferred_genres: Optional[List[str]] = None
    disliked_genres: Optional[List[str]] = None
    reading_level: Optional[str] = None
    top_n: int = 5


class BookRecommend(BaseModel):
    Title: str
    Authors: str
    keyword_category: str
    similarity_score: float


class RecommendResponse(BaseModel):
    recommendations: List[BookRecommend]
    user_profile_snapshot: Dict


# ── /chat ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    top_n: int = 5
    session_id: str = "default"
