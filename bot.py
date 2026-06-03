"""
StayChat AI — Hotel RAG Bot
Stack: Python · Groq (llama-3.1-8b-instant) · FAISS · sentence-transformers
"""

import os
import json
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from typing import Optional

# ─── Config ───────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hotel_kb.json")

# ─── Supported languages ───────────────────────────────────────────────────────
SUPPORTED_LANGS = ["english", "hindi", "hinglish"]

# ─── Intent labels ────────────────────────────────────────────────────────────
INTENTS = ["booking_inquiry", "amenity_question", "complaint", "staff_command", "other"]


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Knowledge-base loader & chunker
# ══════════════════════════════════════════════════════════════════════════════

def load_kb(path: str) -> list[dict]:
    """
    Flatten the nested JSON knowledge-base into a list of
    {'id': str, 'text': str, 'source': str} chunks.
    """
    with open(path, "r", encoding="utf-8") as f:
        kb = json.load(f)

    chunks = []

    # Hotel overview
    h = kb["hotel"]
    chunks.append({
        "id": "hotel_overview",
        "source": "hotel",
        "text": (
            f"{h['name']} is a {h['star_rating']}-star hotel located at {h['address']}. "
            f"Check-in: {h['check_in_time']}, Check-out: {h['check_out_time']}. "
            f"Contact: {h['phone']} | {h['email']}. {h['description']}"
        )
    })

    # Room types
    for room in kb["room_types"]:
        amenities_str = ", ".join(room["amenities"])
        chunks.append({
            "id": f"room_{room['type'].replace(' ', '_').lower()}",
            "source": "room_types",
            "text": (
                f"Room type: {room['type']}. Size: {room['size_sqft']} sq ft. "
                f"Bed: {room['bed']}. Max occupancy: {room['occupancy']}. "
                f"Floor: {room['floor']}. View: {room['view']}. "
                f"Price: INR {room['price_inr_per_night']:,} per night. "
                f"Availability: {room['availability']}. "
                f"Amenities: {amenities_str}."
            )
        })

    # Dining
    for d in kb["dining"]:
        base = f"Restaurant: {d['name']}. Cuisine: {d.get('cuisine', 'N/A')}. "
        base += f"Timing: {d.get('timing', 'N/A')}. "
        if "average_cost_for_two_inr" in d:
            base += f"Average cost for two: INR {d['average_cost_for_two_inr']:,}. "
        if "breakfast_buffet_price_inr" in d:
            base += f"Breakfast buffet: INR {d['breakfast_buffet_price_inr']} per person. "
        if "highlights" in d:
            base += f"Highlights: {', '.join(d['highlights'])}. "
        if "surcharge" in d:
            base += f"Surcharge: {d['surcharge']}. "
        chunks.append({"id": f"dining_{d['name'].replace(' ', '_').lower()}", "source": "dining", "text": base})

    # Amenities (pool, spa, fitness, etc.)
    for key, val in kb["amenities"].items():
        if isinstance(val, dict):
            text_parts = [f"Amenity: {key.replace('_', ' ').title()}."]
            for k, v in val.items():
                if isinstance(v, list):
                    text_parts.append(f"{k}: {', '.join(v)}.")
                else:
                    text_parts.append(f"{k}: {v}.")
            chunks.append({"id": f"amenity_{key}", "source": "amenities", "text": " ".join(text_parts)})

    # Policies
    pol = kb["policies"]
    chunks.append({
        "id": "policies",
        "source": "policies",
        "text": (
            f"Cancellation policy: Free cancellation up to 48 hours before check-in. "
            f"Within 48 hours — one night charged. No-show — full stay charged. "
            f"Pets: {pol['pets']}. Smoking: {pol['smoking']}. "
            f"Extra bed charge: INR {pol['extra_bed']['charge_inr']}. "
            f"Children below 12 stay free with parents using existing bedding. "
            f"Payment methods: {', '.join(pol['payment_methods'])}. "
            f"ID required: {pol['id_required']}."
        )
    })

    # FAQ
    for i, faq in enumerate(kb["faq"]):
        chunks.append({
            "id": f"faq_{i}",
            "source": "faq",
            "text": f"Q: {faq['q']} A: {faq['a']}"
        })

    # Nearby attractions
    attractions = "; ".join(
        f"{a['name']} ({a['distance_km']} km away, {a['type']})"
        for a in kb["nearby_attractions"]
    )
    chunks.append({
        "id": "nearby_attractions",
        "source": "attractions",
        "text": f"Nearby attractions from the hotel: {attractions}."
    })

    # Transport
    t = kb["transport"]
    chunks.append({
        "id": "transport",
        "source": "transport",
        "text": (
            f"Airport transfer is available. Book at least 4 hours in advance through the concierge. "
            f"Complimentary for Presidential Suite guests; charged for others (rates from concierge). "
            f"The concierge can also arrange local taxi via Ola/Uber or hotel car service."
        )
    })

    # Events
    ev = kb["events_and_banquets"]
    venue_text = " | ".join(
        f"{v['name']} (capacity: {v.get('capacity_theatre', v.get('capacity', 'N/A'))} theatre, "
        f"features: {', '.join(v['features'])})"
        for v in ev["venues"]
    )
    chunks.append({
        "id": "events",
        "source": "events",
        "text": f"Banquet and event venues: {venue_text}. Contact: {ev['contact']}."
    })

    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# 2.  FAISS vector index
# ══════════════════════════════════════════════════════════════════════════════

class HotelVectorStore:
    def __init__(self, chunks: list[dict]):
        print("[VectorStore] Loading embedding model …")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]

        print(f"[VectorStore] Embedding {len(self.texts)} chunks …")
        embeddings = self.model.encode(self.texts, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # inner-product == cosine for normalised vecs
        self.index.add(embeddings)
        print(f"[VectorStore] FAISS index built — {self.index.ntotal} vectors, dim={dim}")

    def search(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_vec = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({**self.chunks[idx], "score": float(score)})
        return results


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Intent classifier
# ══════════════════════════════════════════════════════════════════════════════

INTENT_KEYWORDS = {
    "booking_inquiry": [
        "book", "reserve", "reservation", "availability", "check-in", "check in",
        "check-out", "checkout", "room", "suite", "stay", "nights", "date",
        "price", "cancel", "cancellation", "booking", "payment",
        "buk", "karna", "chahiye", "chahta", "chahti", "room chahiye"
    ],
    "amenity_question": [
        "pool", "spa", "gym", "fitness", "restaurant", "dining", "food",
        "wifi", "internet", "parking", "breakfast", "bar", "lounge", "menu",
        "swiming", "swimmig", "khana", "khane", "pool hai", "gym hai"
    ],
    "complaint": [
        "complaint", "problem", "issue", "unhappy", "disappointed", "dirty",
        "broken", "not working", "cold", "noise", "noisy", "rude", "wrong",
        "shikayat", "problem hai", "theek nahi", "band hai", "kharab"
    ],
    "staff_command": [
        "#pause", "#resume", "#rate", "transfer to human", "speak to agent",
        "human agent", "real person", "connect staff"
    ],
}


def classify_intent(text: str) -> str:
    text_lower = text.lower()
    # Staff commands are checked first — they use unique prefixes (#) that
    # must never be shadowed by other keyword matches (e.g. "rate" in booking_inquiry).
    for kw in INTENT_KEYWORDS["staff_command"]:
        if kw in text_lower:
            return "staff_command"
    for intent, keywords in INTENT_KEYWORDS.items():
        if intent == "staff_command":
            continue
        for kw in keywords:
            if kw in text_lower:
                return intent
    return "other"


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Anti-hallucination guardrail
# ══════════════════════════════════════════════════════════════════════════════

HALLUCINATION_PATTERNS = [
    r"\binr\s*\d[\d,]*",            # any price figure (matched after .lower())
    r"\$\s*\d[\d,]*",
    r"payment\s+link",
    r"pay\s+here",
    r"http[s]?://",                 # any URL
    r"upi\s*id\s*[:=]\s*\S+",
    r"\bpay(?:ment)?\s+via\b",
]

def contains_hallucination_risk(text: str) -> bool:
    """Return True if the LLM response contains invented prices or payment links."""
    lower = text.lower()
    for pattern in HALLUCINATION_PATTERNS:
        if re.search(pattern, lower):
            return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Core RAG bot
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are the AI concierge for The Grand Horizon Hotel, Hyderabad.

CRITICAL RULES — FOLLOW EXACTLY:
1. ONLY use facts present in the CONTEXT provided. Do NOT invent, estimate, or guess any information.
2. NEVER invent prices, discounts, payment links, UPI IDs, bank details, or booking URLs.
3. If the answer to a guest's question is NOT in the CONTEXT, say: "I don't have that information in my knowledge base. Let me connect you with a team member who can help — please hold."
4. Do NOT fabricate amenities, services, or policies not mentioned in the context.
5. Be warm, professional, and concise — luxury hotel tone.
6. Respond in the SAME LANGUAGE the guest uses:
   - English → reply in English
   - Hindi → reply in Hindi (Devanagari)
   - Hinglish (mixed Hindi-English) → reply in Hinglish naturally
7. For booking requests, provide accurate information from the context but direct guests to call reservations (+91-40-6600-0000) or email reservations@grandhorizon.com for actual booking — do NOT take bookings yourself.
8. For complaints, acknowledge empathetically and escalate: "I've noted your concern and will immediately connect you with our Guest Relations Manager."

INTENT DETECTED: {intent}
"""


class StayChatBot:
    def __init__(self):
        # Load KB & build FAISS index
        chunks = load_kb(KB_PATH)
        self.vector_store = HotelVectorStore(chunks)

        # Groq setup
        if not GROQ_API_KEY:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set.\n"
                "Set it before running:\n"
                "  Windows : set GROQ_API_KEY=your_key_here\n"
                "  Mac/Linux: export GROQ_API_KEY=your_key_here\n"
                "Get a free key at: https://console.groq.com"
            )
        self.llm = Groq(api_key=GROQ_API_KEY)
        self.model_name = "llama-3.1-8b-instant"

        # Multi-turn conversation history per session
        self.sessions: dict[str, list[dict]] = {}

    # ── Retrieve relevant chunks ───────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        return self.vector_store.search(query, top_k)

    # ── Build messages for Groq (OpenAI-style) ────────────────────────────────
    def _build_messages(self, session_id: str, user_query: str, intent: str) -> list[dict]:
        # Retrieve context via FAISS
        hits = self.retrieve(user_query)
        context_text = "\n---\n".join(
            f"[{h['source'].upper()}] {h['text']}" for h in hits
        )

        system = SYSTEM_PROMPT.format(intent=intent)
        history = self.sessions.get(session_id, [])

        # Groq uses OpenAI-style: [{"role": "system"/"user"/"assistant", "content": "..."}]
        messages = [{"role": "system", "content": system}]

        # Add conversation history
        messages.extend(history)

        # Add current user message with fresh context injected
        messages.append({
            "role": "user",
            "content": f"CONTEXT:\n{context_text}\n\nGuest: {user_query}"
        })

        return messages

    # ── Generate response ─────────────────────────────────────────────────────
    def chat(self, user_query: str, session_id: str = "default") -> dict:
        # 1. Classify intent
        intent = classify_intent(user_query)

        # 2. Staff command interception (before LLM — deterministic, zero latency)
        if intent == "staff_command":
            cmd = user_query.strip().lower()
            if "#pause" in cmd:
                return {"response": "Bot paused. Connecting you to a human agent now.", "intent": intent, "escalated": True}
            if "#resume" in cmd:
                return {"response": "Bot resumed. How may I assist you?", "intent": intent, "escalated": False}
            if "#rate" in cmd:
                return {"response": "Thank you for rating us! Your feedback has been recorded.", "intent": intent, "escalated": False}
            return {"response": "Transferring you to a team member. Please hold.", "intent": intent, "escalated": True}

        # 3. Build messages with FAISS retrieval
        messages = self._build_messages(session_id, user_query, intent)

        # 4. Call Groq LLM
        try:
            completion = self.llm.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=512,
                temperature=0.3,   # low temp = more factual, less creative
            )
            response_text = completion.choices[0].message.content.strip()
        except Exception as e:
            return {
                "response": "I'm sorry, I'm experiencing a temporary issue. Please call our front desk at +91-40-6600-0000.",
                "intent": intent,
                "error": str(e),
                "escalated": False
            }

        # 5. Anti-hallucination guardrail
        retrieved_text = " ".join(h["text"] for h in self.retrieve(user_query))
        if contains_hallucination_risk(response_text):
            kb_prices = set(re.findall(r"INR\s*([\d,]+)", retrieved_text))
            resp_prices = set(re.findall(r"INR\s*([\d,]+)", response_text))
            invented = resp_prices - kb_prices
            if invented:
                response_text = (
                    "I don't have the exact pricing details in my knowledge base for that specific query. "
                    "For accurate rates and availability, please contact our reservations team at "
                    "+91-40-6600-0000 or email reservations@grandhorizon.com."
                )

        # 6. Update session history — OpenAI style (keep last 20 messages)
        history = self.sessions.get(session_id, [])
        history.append({"role": "user", "content": user_query})
        history.append({"role": "assistant", "content": response_text})
        if len(history) > 20:
            history = history[-20:]
        self.sessions[session_id] = history

        return {
            "response": response_text,
            "intent": intent,
            "escalated": False,
            "retrieved_chunks": [{"id": h["id"], "score": round(h["score"], 4)} for h in self.retrieve(user_query, top_k=3)]
        }
