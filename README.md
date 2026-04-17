# conversational-ai-recommender
An AI-powered conversational recommendation system with multi-turn dialogue, NLP-based preference extraction, and dynamic personalized suggestions.

## Project Overview

A Conversational Recommender System (CRS) that provides personalized book recommendations through natural language interaction. The system uses **TF-IDF cosine similarity** for content-based recommendations and maintains **user preference memory** across conversation turns.

**Key Technologies:**
- **FastAPI** — REST API serving the recommendation engine
- **SpaCy** — Named Entity Recognition for preference extraction
- **N8N** — Chatbot orchestration (self-hosted via Docker, or N8N Cloud)
- **Scikit-learn** — TF-IDF vectorization and cosine similarity
- **Groq API** — Optional LLM response generation (Llama 3.3 70B); system runs fully without it

---

## Architecture

```
User
  │
  ▼
N8N Chat Interface
  │  POST /chat
  ▼
app/api/routes.py
  ├── app/nlp/ner.py          ← preference extraction + session memory merge
  ├── app/services/intent.py  ← route to one of 6 handlers
  ├── app/services/recommender.py  ← cosine similarity, genre pool, author/popularity/beginner
  ├── app/core/data.py        ← unified data loader (TF-IDF matrix, book dataset)
  ├── app/core/session.py     ← in-memory session store
  └── app/services/llm.py     ← Groq LLM (optional)
  │
  ▼
JSON response → N8N → User
```

**Session memory** is maintained server-side in an in-memory dict keyed by `session_id`. Preferences (liked/disliked genres, authors, reading level) accumulate across turns and are used for filtering and boosting in every subsequent query.

---

## Project Structure

```
conversational-ai-recommender/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── core/
│   │   ├── data.py              # Singleton data loader — books + TF-IDF (loaded once at startup)
│   │   └── session.py           # Session store abstraction (swap Redis here if needed)
│   ├── nlp/
│   │   └── ner.py               # SpaCy NER — preference extraction and session memory merge
│   ├── services/
│   │   ├── recommender.py       # All 6 recommendation strategies
│   │   ├── intent.py            # Intent detection (CQ1–CQ6 routing)
│   │   └── llm.py               # Groq LLM response generation (optional)
│   └── api/
│       ├── routes.py            # Endpoint handlers (thin layer — calls services)
│       └── schemas.py           # Pydantic request / response models
│
├── data/
│   ├── books_with_clusters.csv  # 1,985 books with genre labels and cluster assignments
│   ├── Books.csv                # Goodreads ratings data (for popularity ranking)
│   └── Books_categories.csv     # Genre category reference
│
├── models/
│   ├── tfidf_matrix.npz         # Pre-computed TF-IDF sparse matrix (1985 × 5000)
│   └── tfidf_vectorizer.pkl     # Fitted TF-IDF vectorizer
│
├── notebooks/
│   ├── Classification.ipynb     # Genre classification models (BoW/TF-IDF/LDA/Word2Vec + LR/RF/SVM)
│   └── clustering/
│       └── Clustering.ipynb     # K-means clustering experiments
│
├── tests/
│   ├── conftest.py              # pytest path setup (auto-loaded)
│   ├── test_fastapi.py          # Unit and integration tests (70 tests)
│   └── test_cases.md            # CQ benchmark and manual test log
│
├── docs/
│   ├── N8N_SETUP.md             # N8N Docker setup and workflow configuration
│   └── workflow.json            # N8N exported workflow (import to replicate chat interface)
│
├── requirements.txt
├── .env.example
└── .gitignore
```

> **Notebooks:** `Classification.ipynb` and `clustering/Clustering.ipynb` can be run in [Google Colab](https://colab.research.google.com/) — upload the notebook and the required CSV/NPZ files, then run all cells.

---

## Two Ways to Run

### Option 1 — Cloud (N8N Cloud + Render)

A live demo is deployed and accessible without any local setup:

- **Chat interface:** hosted on N8N Cloud. [Try the live chatbot](https://kathy-kx.app.n8n.cloud/workflow/ps1bfjRpaJ3OWZUg/621d3b?projectId=ivnuR5X22yOOs7ij&uiContext=workflow_list)
- **Backend API:** deployed on [Render](https://chatbot-based-book-recommendation-system.onrender.com/chat)

> **Note:** The Render free tier spins down after inactivity. The **first request after idle may take 30–60 seconds** while the server cold-starts. Subsequent requests are fast.

---

### Option 2 — Local (Docker N8N + local FastAPI)

**Step 1: Install Python dependencies**

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**Step 2: (Optional) Configure Groq API key for LLM responses**

```bash
cp .env.example .env
# Edit .env and set: GROQ_API_KEY=your_key_here
```

Without a key the system returns clean formatted recommendation lists — all features work normally.

**Step 3: Start the FastAPI server**

```bash
uvicorn app.main:app --reload --port 8000 --host 0.0.0.0
```

- API: `http://localhost:8000`
- Interactive docs (Swagger UI): `http://localhost:8000/docs`

**Step 4: Start N8N via Docker**

```bash
docker run -d --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n n8nio/n8n
```

Open `http://localhost:5678`.

**Step 5: Import workflow and start chatting**

1. In N8N: click **"..."** (top right) → **Import from file** → upload `docs/workflow.json`
2. Activate the workflow
3. Open the **Chat** panel and start a conversation

---

## Key Features

### 1. Content-Based Recommendation
- TF-IDF vectors represent book descriptions (ngram 1–2, 5,000 features)
- Cosine similarity scores semantic closeness between descriptions
- Genre seed queries rank results within genre pools for relevance

### 2. Intent Detection — 6 Query Types
Routing based on the Competency Questions designed in Assignment 4:

| Intent | Example |
|--------|---------|
| Genre recommendation (CQ1) | "Show me sci-fi books" |
| Similar books (CQ2) | "Books similar to Dune" |
| Author search (CQ3) | "Books by Stephen King" |
| Beginner-friendly (CQ4) | "Easy reads for beginners" |
| Popular / highly rated (CQ5) | "What are the best rated books?" |
| Preference-based (CQ6) | "I like history, what should I read?" |

### 3. User Memory & Personalisation
- SpaCy NER extracts genres, authors, and reading level from natural language
- Per-mention sentiment window handles mixed sentences ("I like sci-fi but not romance")
- Session memory persists preferences across turns (no database or API key required)
- Disliked genres are hard-excluded; liked genres receive a ×2 score boost

### 4. RAG with Graceful Fallback
- With `GROQ_API_KEY`: retrieved books are passed to Llama 3.3 70B for natural language response
- Without key: system returns a clean formatted list — fully functional either way

---

## Example Conversations

Open the N8N Chat panel (or cloud chat interface) and try these scenarios. Use the **same chat thread** to test memory accumulation.

### Scenario 1: Dislike filtering + similar books
```
You:  I don't like military
Bot:  [Memory: dislikes: military] Got it...

You:  Show me books similar to Harry Potter
Bot:  Returns similar books — NO military books in results
```

### Scenario 2: Like boost + general search
```
You:  I love history books
Bot:  [Memory: likes: history] ...

You:  The Diary of a Young Girl
Bot:  Returns relevant books — history books boosted (score ×2)
```

### Scenario 3: Memory accumulates across turns
```
You:  I like sci-fi but don't like romance
Bot:  [Memory: likes: scientific; dislikes: romantic]

You:  Books similar to Dune
Bot:  Similar to Dune, no romantic books

You:  I also don't like military
Bot:  [Memory: likes: scientific; dislikes: romantic, military]

You:  Books similar to Foundation
Bot:  Similar to Foundation, no romantic or military books
```

### Scenario 4: Preference reversal
```
You:  I like fiction
You:  Actually I don't like fiction
You:  Books similar to Harry Potter
Bot:  Returns similar books — NO fiction (moved from liked to disliked)
```

### Scenario 5: Reset clears memory
```
You:  I hate romance
You:  Reset
You:  Books similar to Harry Potter
Bot:  Returns results normally — no [Memory] shown, romance no longer excluded
```

---

## API Reference

### GET /
Health check. Returns available genres.

```json
{ "message": "Book Recommendation API", "genres": ["fiction", "history", ...] }
```

### GET /genres
Returns all 11 genre labels.

```json
{ "genres": ["biography", "business", "fiction", "history", "medical",
             "military", "other", "psychology", "romantic", "scientific", "travel"] }
```

### POST /chat
Primary chatbot endpoint used by N8N. Parses the message, updates session memory, detects intent, and returns recommendations.

**Request:**
```json
{
  "message": "I like sci-fi, show me books similar to Dune",
  "session_id": "user_001",
  "top_n": 5
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `message` | string | Yes | — | User's natural language input |
| `session_id` | string | No | `"default"` | Identifies the session for cross-turn memory |
| `top_n` | integer | No | `5` | Number of recommendations to return |

**Response:**
```json
{
  "output": "[Memory: likes: scientific]\nBooks similar to 'Dune':\n\n1. Foundation — Isaac Asimov [scientific]",
  "recommendations": [
    { "Title": "Foundation", "Authors": "Isaac Asimov", "keyword_category": "scientific", "similarity_score": 0.4123 }
  ],
  "detected_preferences": { "preferred_genres": ["scientific"], "disliked_genres": [], "..." : "..." },
  "session_memory": { "preferred_genres": ["scientific"], "disliked_genres": [], "..." : "..." },
  "intent": "recommend_similar"
}
```

### POST /recommend
Direct recommendation endpoint with explicit preference parameters.

```json
{
  "query": "Dune",
  "preferred_genres": ["scientific"],
  "disliked_genres": ["romantic"],
  "top_n": 5
}
```

### GET /session/{session_id}
Returns the accumulated preferences for a session.

### DELETE /session/{session_id}
Clears all preferences for a session.

---

## Session Memory & Preference Detection

### Supported Genres
`fiction` · `history` · `military` · `travel` · `romantic` · `medical` · `business` · `scientific` · `psychology` · `biography` · `other`

### User Input Aliases (automatically mapped)

| User says | Mapped to |
|-----------|-----------|
| sci-fi, scifi, science fiction | scientific |
| romance | romantic |
| mystery, thriller, horror, fantasy | fiction |
| self-help | psychology |
| memoir, autobiography | biography |
| war | military |
| non-fiction, nonfiction | other |

### Preference Detection Examples

| Input | Detected |
|-------|----------|
| "I like sci-fi" | preferred_genres: ["scientific"] |
| "I don't like romance" | disliked_genres: ["romantic"] |
| "I like sci-fi but not romance" | preferred: ["scientific"], disliked: ["romantic"] |
| "I prefer beginner books" | reading_level: "beginner" |
| "Books by Asimov" | liked_authors: ["Asimov"] |

### Session Memory Flow

1. Turn 1: "I like sci-fi" → stored: `preferred_genres: ["scientific"]`
2. Turn 2: "I don't like romance" → stored: `disliked_genres: ["romantic"]`
3. Turn 3: "Books similar to Dune" → results filtered: scientific ×2 boost, romantic excluded
4. Preferences persist for the entire conversation
5. "Reset" / "Start over" → session cleared

---

## Unit Testing

The test suite (`tests/test_fastapi.py`) covers all three layers with **70 tests**.

| Section | Scope | Tests |
|---------|-------|-------|
| `TestExtractGenreMentions` | `nlp.ner` — genre alias mapping, sentiment window | 8 |
| `TestExtractReadingLevel` | `nlp.ner` — reading level keyword detection | 5 |
| `TestParseUserInput` | `nlp.ner` — full preference parsing | 4 |
| `TestMergeWithSessionMemory` | `nlp.ner` — cross-turn memory accumulation and conflict resolution | 4 |
| `TestDetectIntent` | `services.intent` — CQ1–CQ6 routing + priority ordering | 11 |
| `TestApplyPreferenceFiltering` | `services.recommender` — genre exclusion and score boosting | 4 |
| `TestRecommendByAuthor` | `services.recommender` — fuzzy author lookup | 4 |
| `TestRecommendPopular` | `services.recommender` — popularity ranking and genre filter | 4 |
| `TestRecommendBeginner` | `services.recommender` — description-length proxy for difficulty | 3 |
| `TestAPIEndpoints` | FastAPI integration — all endpoints, session memory, response schema | 23 |

```bash
source .venv/bin/activate
pip install pytest httpx   # one-time
pytest tests/ -v
```

Expected output: **70 passed** in ~20 s.
