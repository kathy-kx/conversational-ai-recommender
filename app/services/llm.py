"""
Optional Groq LLM generation layer.

If GROQ_API_KEY is not set the client is None and generate() returns None,
causing callers to fall back to formatted-text responses.
"""
import os
from typing import List, Optional

_client = None

_key = os.getenv("GROQ_API_KEY")
if _key:
    try:
        from groq import Groq
        _client = Groq(api_key=_key)
        print("Groq LLM enabled.")
    except ImportError:
        print("groq package not installed — LLM disabled, using formatted responses.")


def generate(
    user_message: str,
    recs: List[dict],
    memory_note: str,
    intent: str,  # kept for future prompt customisation per intent
) -> Optional[str]:
    """
    Return an LLM-generated response string, or None if LLM is unavailable.
    *recs* is a list of BookRecommend.model_dump() dicts.
    """
    if _client is None or not recs:
        return None

    book_lines = "\n".join(
        f"- {r['Title']} by {r['Authors']} [{r['keyword_category']}] "
        f"(similarity: {r['similarity_score']:.2f})"
        for r in recs
    )
    system_prompt = (
        "You are a helpful book recommendation assistant. "
        "Your responses are grounded strictly in the retrieved books provided. "
        "Do NOT mention or invent any books not in the list. "
        "Be friendly, concise, and explain briefly why each book fits the request."
    )
    user_prompt = (
        f'The user said: "{user_message}"\n\n'
        f"Retrieved books from database:\n{book_lines}\n\n"
        "Write a short, natural recommendation response (max 4 sentences intro, "
        "then list the books with a one-line reason each)."
    )
    try:
        response = _client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=512,
            temperature=0.7,
        )
        return memory_note + response.choices[0].message.content.strip()
    except Exception as exc:
        print(f"LLM generation failed: {exc}")
        return None
