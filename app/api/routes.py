"""
API route handlers.

Each handler is thin: validate input → call service → return response.
Business logic lives in app/services/; data access in app/core/.
"""
import re
from typing import List

from fastapi import APIRouter, HTTPException

from ..core import data as _data
from ..core import session as _session
from ..nlp.ner import parse_user_input, merge_with_session_memory
from ..services import intent as _intent
from ..services import llm as _llm
from ..services import recommender as _rec
from .schemas import BookRecommend, ChatRequest, RecommendRequest, RecommendResponse

router = APIRouter()


# ── Utility ───────────────────────────────────────────────────────────────────

def _to_book_recommend(book, score: float) -> BookRecommend:
    return BookRecommend(
        Title=str(book["Title"]),
        Authors=str(book["Authors"]),
        keyword_category=str(book["keyword_category"]),
        similarity_score=float(round(score, 4)),
    )


def _build_chat_response(
    results,
    header: str,
    prefs,
    session_id: str,
    user_message: str,
    intent: str,
) -> dict:
    """Format recommendation results into the /chat response envelope."""
    mem_parts = []
    if prefs.preferred_genres:
        mem_parts.append(f"likes: {', '.join(prefs.preferred_genres)}")
    if prefs.disliked_genres:
        mem_parts.append(f"dislikes: {', '.join(prefs.disliked_genres)}")
    if prefs.reading_level:
        mem_parts.append(f"level: {prefs.reading_level}")
    memory_note = f"[Memory: {'; '.join(mem_parts)}]\n" if mem_parts else ""

    if not results:
        return {
            "output": memory_note + "Sorry, I couldn't find any books matching your request.",
            "recommendations": [],
            "detected_preferences": prefs.to_dict(),
            "session_memory": _session.get(session_id),
            "intent": intent,
        }

    recs = [_to_book_recommend(book, score) for book, score in results]
    lines = [
        f"{i + 1}. {r.Title} — {r.Authors} [{r.keyword_category}]"
        for i, r in enumerate(recs)
    ]
    fallback_output = memory_note + header + "\n\n" + "\n".join(lines)

    llm_output = _llm.generate(
        user_message, [r.model_dump() for r in recs], memory_note, intent
    )

    return {
        "output": llm_output if llm_output else fallback_output,
        "recommendations": [r.model_dump() for r in recs],
        "detected_preferences": prefs.to_dict(),
        "session_memory": _session.get(session_id),
        "intent": intent,
    }


# ── /recommend ────────────────────────────────────────────────────────────────

@router.get("/")
def root():
    return {"message": "Book Recommendation API", "genres": _data.ALL_GENRES}


@router.get("/genres")
def get_genres():
    return {"genres": sorted(_data.ALL_GENRES)}


@router.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest):
    if _rec.get_book_index(request.query) is not None:
        results = _rec.recommend_by_title(request.query, top_n=request.top_n * 2)
    else:
        results = _rec.recommend_by_description(request.query, top_n=request.top_n * 2)

    if not results:
        raise HTTPException(status_code=404, detail="No similar books found")

    results = _rec.apply_preference_filtering(
        results,
        preferred_genres=request.preferred_genres,
        disliked_genres=request.disliked_genres,
    )[: request.top_n]

    recommendations = [_to_book_recommend(book, score) for book, score in results]
    snapshot = {
        "preferred_genres": request.preferred_genres or [],
        "disliked_genres": request.disliked_genres or [],
        "reading_level": request.reading_level,
        "last_query": request.query,
        "last_recommendations": [r.Title for r in recommendations],
    }
    return RecommendResponse(recommendations=recommendations, user_profile_snapshot=snapshot)


# ── Session management ────────────────────────────────────────────────────────

@router.get("/session/{session_id}")
def get_session(session_id: str):
    return _session.get(session_id)


@router.delete("/session/{session_id}")
def reset_session(session_id: str):
    _session.delete(session_id)
    return {"message": f"Session '{session_id}' cleared."}


# ── /chat ─────────────────────────────────────────────────────────────────────

@router.post("/chat")
def chat(request: ChatRequest):
    # Reset intent
    if any(p in request.message.lower() for p in _intent.RESET_PHRASES):
        _session.delete(request.session_id)
        return {
            "output": "Got it! I've cleared your preferences. Let's start fresh — tell me what you'd like to read.",
            "recommendations": [],
            "detected_preferences": {},
            "session_memory": {},
            "intent": "session_reset",
        }

    # Parse + merge preferences
    current_prefs = parse_user_input(request.message)
    prefs = merge_with_session_memory(current_prefs, _session.get(request.session_id))
    _session.save(request.session_id, prefs.to_dict())

    intent = _intent.detect_intent(request.message, prefs)

    # ── CQ3: find by author ───────────────────────────────────────────────────
    if intent == "find_by_author":
        author = prefs.liked_authors[0] if prefs.liked_authors else None
        if not author:
            m = re.search(
                r"(?:by|written by|books by)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)*)",
                request.message,
            )
            author = m.group(1) if m else None
        if not author:
            return {
                "output": "Please specify an author name, e.g. 'books by Tolkien'.",
                "recommendations": [],
                "detected_preferences": prefs.to_dict(),
                "intent": intent,
            }
        results = _rec.recommend_by_author(author, request.top_n)
        return _build_chat_response(
            results, f"Books by {author}:", prefs, request.session_id, request.message, intent
        )

    # ── CQ5: popular ──────────────────────────────────────────────────────────
    if intent == "recommend_popular":
        results = _rec.recommend_popular(prefs.preferred_genres or None, request.top_n)
        genre_note = f" in {', '.join(prefs.preferred_genres)}" if prefs.preferred_genres else ""
        return _build_chat_response(
            results,
            f"Top-rated books{genre_note} (sorted by rating × popularity):",
            prefs, request.session_id, request.message, intent,
        )

    # ── CQ4: beginner ─────────────────────────────────────────────────────────
    if intent == "recommend_beginner":
        results = _rec.recommend_beginner(prefs.preferred_genres or None, request.top_n)
        genre_note = f" in {', '.join(prefs.preferred_genres)}" if prefs.preferred_genres else ""
        return _build_chat_response(
            results,
            f"Beginner-friendly books{genre_note} (shorter, accessible reads):",
            prefs, request.session_id, request.message, intent,
        )

    # ── CQ1/CQ6: by genre ─────────────────────────────────────────────────────
    if intent == "recommend_by_genre":
        if not prefs.preferred_genres and prefs.disliked_genres:
            dislike_str = ", ".join(prefs.disliked_genres)
            return {
                "output": (
                    f"Got it — I'll avoid {dislike_str} books for you.\n"
                    "What kind of books do you enjoy? For example:\n"
                    "• 'I like sci-fi'\n• 'I enjoy history and biography'\n• 'Show me fantasy books'"
                ),
                "recommendations": [],
                "detected_preferences": prefs.to_dict(),
                "session_memory": _session.get(request.session_id),
                "intent": intent,
            }
        results = _rec.recommend_by_genre(
            prefs.preferred_genres,
            prefs.disliked_genres or None,
            request.top_n,
        )
        pref_note = f"genres you like: {', '.join(prefs.preferred_genres)}"
        if prefs.disliked_genres:
            pref_note += f"; excluding: {', '.join(prefs.disliked_genres)}"
        return _build_chat_response(
            results,
            f"(Detected: {pref_note})\nRecommendations:",
            prefs, request.session_id, request.message, intent,
        )

    # ── CQ2: similar books ────────────────────────────────────────────────────
    if intent == "recommend_similar":
        ref_title = _intent.extract_reference_title(request.message) or request.message
        results = _rec.recommend_by_title(ref_title, request.top_n * 2)
        if not results:
            results = _rec.recommend_by_description(ref_title, request.top_n * 2)
        results = _rec.apply_preference_filtering(
            results,
            preferred_genres=prefs.preferred_genres or None,
            disliked_genres=prefs.disliked_genres or None,
        )[: request.top_n]
        return _build_chat_response(
            results,
            f"Books similar to '{ref_title}':",
            prefs, request.session_id, request.message, intent,
        )

    # ── Preference prompt ─────────────────────────────────────────────────────
    if intent == "recommend_by_preference_prompt":
        return {
            "output": (
                "I'd love to recommend based on your preferences! "
                "Please tell me what you enjoy — for example:\n"
                "• 'I like sci-fi'\n• 'I enjoy fantasy and history'\n• 'I don't like romance'"
            ),
            "recommendations": [],
            "detected_preferences": prefs.to_dict(),
            "intent": intent,
        }

    # ── General / fallback ────────────────────────────────────────────────────
    try:
        result = recommend(
            RecommendRequest(
                query=request.message,
                preferred_genres=prefs.preferred_genres or None,
                disliked_genres=prefs.disliked_genres or None,
                reading_level=prefs.reading_level,
                top_n=request.top_n,
            )
        )
    except HTTPException:
        return {
            "output": "Sorry, I couldn't find any books matching your request.",
            "recommendations": [],
            "detected_preferences": prefs.to_dict(),
            "intent": intent,
        }

    header_parts = []
    if prefs.preferred_genres:
        header_parts.append(f"genres you like: {', '.join(prefs.preferred_genres)}")
    if prefs.disliked_genres:
        header_parts.append(f"excluding: {', '.join(prefs.disliked_genres)}")
    header = f"(Detected: {'; '.join(header_parts)})\n" if header_parts else ""
    lines = [
        f"{i + 1}. {r.Title} — {r.Authors} [{r.keyword_category}]"
        for i, r in enumerate(result.recommendations)
    ]
    return {
        "output": header + "Here are your recommendations:\n\n" + "\n".join(lines),
        "recommendations": [r.model_dump() for r in result.recommendations],
        "detected_preferences": prefs.to_dict(),
        "intent": intent,
    }
