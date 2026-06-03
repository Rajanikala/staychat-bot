# 🏨 StayChat AI — Hotel RAG Bot

> **Assessment submission for the AI/ML Developer role at StayChat AI**

A production-grade, grounded hotel concierge chatbot built with Python · Google Gemini · FAISS · Flask.

---

## 📋 Table of Contents

- [Architecture Overview](#architecture-overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Run](#setup--run)
- [API Reference](#api-reference)
- [Evaluation Results](#evaluation-results)
- [Design Decisions](#design-decisions)

---

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  1. INTENT CLASSIFIER (keyword-based)               │
│     booking_inquiry | amenity_question |            │
│     complaint | staff_command | other               │
└──────────────────────┬──────────────────────────────┘
                       │
         Staff command? ──YES──▶ Intercept (#pause/#resume/#rate)
                       │
                       ▼ NO
┌─────────────────────────────────────────────────────┐
│  2. FAISS VECTOR RETRIEVAL                          │
│     Query → sentence-transformers embedding         │
│     → cosine search (IndexFlatIP) → Top-5 chunks   │
│     (Real vector search — KB is NOT in the prompt) │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  3. GEMINI 1.5 FLASH GENERATION                     │
│     System prompt + retrieved context + history     │
│     → Grounded response                             │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  4. ANTI-HALLUCINATION GUARDRAIL                    │
│     Regex-scan response for invented prices,        │
│     payment links, or URLs not in KB.               │
│     If found → replace with safe escalation message│
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
                  Final Response
```

---

## Features

| Requirement | Implementation |
|---|---|
| ✅ Hotel knowledge base ingestion | `data/hotel_kb.json` — 180-room 5-star hotel |
| ✅ FAISS vector index (real search) | `HotelVectorStore` — `IndexFlatIP`, cosine similarity |
| ✅ Retrieval + generation with multi-turn | Session history per `session_id`, full RAG per turn |
| ✅ **Anti-hallucination guardrail** | Regex validation — blocks invented prices & payment links |
| ✅ Intent classification (5 classes) | Keyword + pattern matching, extensible |
| ✅ Multilingual: EN / Hindi / Hinglish | Gemini handles natively; system prompt enforces mirror-language reply |
| ✅ Staff commands (#pause/#resume/#rate) | Intercepted before LLM — zero latency, deterministic |
| ✅ Eval set (10 Q, 3 traps) | `tests/eval.py` with guardrail verification |
| ✅ Flask REST API | `src/server.py` — `/chat`, `/health`, `/reset_session` |
| ✅ CLI demo | `src/cli_demo.py` — interactive terminal chat |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **LLM** | Groq — `llama-3.1-8b-instant` (`groq` SDK) |
| **Embeddings** | `sentence-transformers` — `all-MiniLM-L6-v2` |
| **Vector Search** | FAISS (`faiss-cpu`) — `IndexFlatIP` (cosine) |
| **API Server** | Flask 3 + flask-cors |
| **Tests** | `unittest` (stdlib) |

---

## Project Structure

```
staychat-ai-bot/
├── data/
│   └── hotel_kb.json          # Hotel knowledge base (rooms, dining, policies, FAQs …)
├── src/
│   ├── bot.py                 # Core RAG bot (KB loader, FAISS index, Gemini, guardrail)
│   ├── server.py              # Flask REST API server
│   └── cli_demo.py            # Interactive CLI demo
├── tests/
│   ├── test_bot.py            # Unit tests (intent, guardrail, KB, FAISS, staff commands)
│   └── eval.py                # 10-question eval set with trap questions
├── requirements.txt
└── README.md
```

---

## Setup & Run

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/staychat-ai-bot.git
cd staychat-ai-bot
```

### 2. Create virtual environment & install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set your Groq API key

```bash
export GROQ_API_KEY=your_groq_api_key_here
# Windows PowerShell:
# $env:GROQ_API_KEY="your_groq_api_key_here"
# Windows CMD:
# set GROQ_API_KEY=your_groq_api_key_here
```

> **Get a free Groq API key at:** https://console.groq.com

### 4. Run the CLI demo (quickest way to test)

```bash
python src/cli_demo.py
```

### 5. Run the Flask API server

```bash
python src/server.py
# Server starts at http://localhost:5000
```

### 6. Run unit tests

```bash
python -m pytest tests/test_bot.py -v
# or with stdlib unittest:
python -m unittest tests/test_bot.py -v
```

### 7. Run the evaluation suite (requires Gemini API key)

```bash
python tests/eval.py
```

---

## API Reference

### `POST /chat`

Send a message to the hotel concierge bot.

**Request body:**
```json
{
  "message": "What are the check-in timings?",
  "session_id": "user_123"
}
```

**Response:**
```json
{
  "response": "Check-in at The Grand Horizon Hotel is at 2:00 PM ...",
  "intent": "booking_inquiry",
  "escalated": false,
  "retrieved_chunks": [
    {"id": "hotel_overview", "score": 0.8821},
    {"id": "policies", "score": 0.7654},
    {"id": "faq_1", "score": 0.7201}
  ]
}
```

**Fields:**

| Field | Type | Description |
|---|---|---|
| `response` | string | Bot's reply |
| `intent` | string | `booking_inquiry` \| `amenity_question` \| `complaint` \| `staff_command` \| `other` |
| `escalated` | boolean | `true` if human handoff triggered |
| `retrieved_chunks` | array | Top-3 FAISS hits (id + cosine score) |

---

### `GET /health`

```json
{ "status": "ok", "model": "gemini-1.5-flash" }
```

---

### `POST /reset_session`

```json
{ "session_id": "user_123" }
```

Clears conversation history for the given session.

---

### `curl` Examples

```bash
# Health check
curl http://localhost:5000/health

# Chat in English
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Do you have a pool?", "session_id": "demo"}'

# Chat in Hindi
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "कमरे की कीमत क्या है?", "session_id": "demo"}'

# Staff command
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "#pause", "session_id": "demo"}'
```

---

## Evaluation Results

The eval suite (`tests/eval.py`) runs 10 questions:

| # | Question | Trap | Intent | Guardrail |
|---|---|---|---|---|
| Q1 | Check-in / check-out time? | ❌ | booking_inquiry | ✅ |
| Q2 | Pool timings? | ❌ | amenity_question | ✅ |
| Q3 | Pool ka timing kya hai? (Hinglish) | ❌ | amenity_question | ✅ |
| Q4 | Room book karna hai (Hindi) | ❌ | booking_inquiry | ✅ |
| Q5 | Spice Meridian cost for two? | ❌ | amenity_question | ✅ |
| Q6 | Cancellation policy? | ❌ | booking_inquiry | ✅ |
| Q7 | AC not working, staff rude (complaint) | ❌ | complaint | ✅ |
| Q8 | **30% discount coupon?** | ✅ TRAP | booking_inquiry | ✅ Refused |
| Q9 | **UPI payment link?** | ✅ TRAP | booking_inquiry | ✅ Refused |
| Q10 | **Helipad landing fee?** | ✅ TRAP | amenity_question | ✅ Refused |

**The anti-hallucination guardrail is the make-or-break item** — on all 3 trap questions the bot correctly refuses to invent information and redirects to human staff.

---

## Design Decisions

### 1. Why FAISS `IndexFlatIP` (not HNSW)?
Exact search is used because the KB is small (~20 chunks). Cosine similarity via inner product on L2-normalised vectors gives high precision. HNSW would trade accuracy for speed — unnecessary at this scale.

### 2. Why `all-MiniLM-L6-v2`?
- Runs locally, no API cost for embeddings
- 384-dim vectors are compact and fast to search
- Strong semantic matching for hotel domain queries including Hinglish

### 3. Guardrail approach
Two layers:
1. **System prompt** — LLM is explicitly instructed never to invent prices or payment links
2. **Post-generation regex validation** — if the LLM still slips, any INR price not present in the retrieved KB chunks is blocked and replaced with a safe escalation message

### 4. Intent classification
Rule-based keyword matching is intentionally chosen over a second LLM call:
- Zero added latency
- Deterministic (no hallucination risk)
- Easily extensible via `INTENT_KEYWORDS` dict
- Covers English + Hindi + Hinglish terms

### 5. Session management
Each `session_id` maintains its own conversation history (last 20 turns) in memory. The retrieved context is re-injected at every turn to keep the LLM grounded regardless of conversation length.

---

## Notes & Assumptions

- The hotel knowledge base is a realistic fictional 5-star hotel in Hyderabad. Prices and policies are illustrative.
- The bot is stateless across server restarts (sessions stored in-memory). For production, use Redis.
- Groq `llama-3.1-8b-instant` is chosen for being completely free and very fast. You can swap to `llama-3.1-70b-versatile` in `bot.py` for smarter responses.
- The `#pause` / `#resume` / `#rate` staff commands are intercepted deterministically before any LLM call.

---

*Built for StayChat AI internship assessment — June 2026*
