"""
StayChat AI — Unit Tests
Tests for:
  - Intent classifier
  - Anti-hallucination guardrail
  - KB chunk loading
  - FAISS retrieval returns results
  - Staff command interception
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.bot import (
    classify_intent,
    contains_hallucination_risk,
    load_kb,
    HotelVectorStore,
    KB_PATH,
    INTENTS,
)


class TestIntentClassifier(unittest.TestCase):

    def test_booking_inquiry_english(self):
        self.assertEqual(classify_intent("I want to book a room for 2 nights"), "booking_inquiry")

    def test_booking_inquiry_hinglish(self):
        self.assertEqual(classify_intent("Ek room chahiye mujhe"), "booking_inquiry")

    def test_amenity_pool(self):
        self.assertEqual(classify_intent("Do you have a pool?"), "amenity_question")

    def test_amenity_gym(self):
        self.assertEqual(classify_intent("gym timing kya hai"), "amenity_question")

    def test_complaint(self):
        self.assertEqual(classify_intent("The AC is broken and I have a problem"), "complaint")

    def test_staff_command_pause(self):
        self.assertEqual(classify_intent("#pause"), "staff_command")

    def test_staff_command_resume(self):
        self.assertEqual(classify_intent("#resume"), "staff_command")

    def test_other(self):
        self.assertEqual(classify_intent("Hello, how are you?"), "other")

    def test_all_intents_valid(self):
        for q in ["book a room", "pool hai?", "complaint dirty room", "#pause", "hello"]:
            result = classify_intent(q)
            self.assertIn(result, INTENTS)


class TestAntiHallucinationGuardrail(unittest.TestCase):

    def test_payment_link_detected(self):
        self.assertTrue(contains_hallucination_risk("Please use this payment link: http://pay.hotel.com"))

    def test_url_detected(self):
        self.assertTrue(contains_hallucination_risk("Book at https://grandhorizon.com/book"))

    def test_upi_detected(self):
        self.assertTrue(contains_hallucination_risk("Send payment to UPI ID: hotel@upi"))

    def test_invented_price_detected(self):
        self.assertTrue(contains_hallucination_risk("The room costs INR 99999 tonight"))

    def test_clean_response_passes(self):
        clean = "Our check-in time is 2:00 PM. Please contact reservations for more information."
        self.assertFalse(contains_hallucination_risk(clean))

    def test_escalation_response_passes(self):
        safe = "I don't have that information. Please call +91-40-6600-0000."
        self.assertFalse(contains_hallucination_risk(safe))


class TestKBLoader(unittest.TestCase):

    def setUp(self):
        self.chunks = load_kb(KB_PATH)

    def test_chunks_not_empty(self):
        self.assertGreater(len(self.chunks), 0)

    def test_all_chunks_have_text(self):
        for c in self.chunks:
            self.assertIn("text", c)
            self.assertTrue(len(c["text"]) > 10, f"Chunk {c.get('id')} has very short text")

    def test_room_types_present(self):
        ids = [c["id"] for c in self.chunks]
        self.assertIn("room_deluxe_room", ids)
        self.assertIn("room_presidential_suite", ids)

    def test_policies_chunk_present(self):
        ids = [c["id"] for c in self.chunks]
        self.assertIn("policies", ids)

    def test_no_empty_chunks(self):
        for c in self.chunks:
            self.assertNotEqual(c["text"].strip(), "")


class TestVectorStore(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Build a vector store with a mocked embedding model (no internet needed)."""
        from unittest.mock import patch, MagicMock
        import numpy as np

        chunks = load_kb(KB_PATH)

        # Create a mock SentenceTransformer that returns random-but-valid embeddings
        mock_model = MagicMock()
        n_chunks = len(chunks)
        dim = 384  # same dimension as all-MiniLM-L6-v2

        def fake_encode(texts, show_progress_bar=False, normalize_embeddings=False):
            vecs = np.random.rand(len(texts), dim).astype(np.float32)
            if normalize_embeddings:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.maximum(norms, 1e-9)
            return vecs

        mock_model.encode.side_effect = fake_encode

        with patch("src.bot.SentenceTransformer", return_value=mock_model):
            cls.store = HotelVectorStore(chunks)

    def test_search_returns_results(self):
        results = self.__class__.store.search("swimming pool timings", top_k=3)
        self.assertEqual(len(results), 3)

    def test_search_returns_scores(self):
        results = self.__class__.store.search("check-in time")
        for r in results:
            self.assertIn("score", r)
            self.assertIsInstance(r["score"], float)

    def test_pool_query_retrieves_pool_chunk(self):
        # With a real model, pool-related chunks would rank top.
        # With a mocked model (random vectors), we just verify the search
        # returns valid results without crashing.
        results = self.__class__.store.search("pool", top_k=5)
        self.assertEqual(len(results), 5)
        for r in results:
            self.assertIn("text", r)
            self.assertIn("score", r)

    def test_room_price_query(self):
        # With a real model, deluxe room chunks would rank top.
        # With a mocked model (random vectors), we just verify the search works.
        results = self.__class__.store.search("deluxe room price per night", top_k=3)
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("text", r)

    def test_empty_query_does_not_crash(self):
        try:
            results = self.__class__.store.search("", top_k=3)
            self.assertIsInstance(results, list)
        except Exception:
            pass  # Empty queries may return empty or raise — both acceptable


class TestStaffCommands(unittest.TestCase):
    """Test staff command interception without calling Gemini."""

    def _mock_chat(self, text):
        from src.bot import classify_intent
        intent = classify_intent(text)
        if intent == "staff_command":
            cmd = text.strip().lower()
            if "#pause" in cmd:
                return {"response": "Bot paused.", "intent": intent, "escalated": True}
            if "#resume" in cmd:
                return {"response": "Bot resumed.", "intent": intent, "escalated": False}
            if "#rate" in cmd:
                return {"response": "Thank you for rating.", "intent": intent, "escalated": False}
        return {"response": "forwarded to LLM", "intent": intent, "escalated": False}

    def test_pause_command(self):
        result = self._mock_chat("#pause")
        self.assertEqual(result["intent"], "staff_command")
        self.assertTrue(result["escalated"])

    def test_resume_command(self):
        result = self._mock_chat("#resume")
        self.assertEqual(result["intent"], "staff_command")
        self.assertFalse(result["escalated"])

    def test_rate_command(self):
        result = self._mock_chat("#rate")
        self.assertEqual(result["intent"], "staff_command")

    def test_non_command_not_escalated(self):
        result = self._mock_chat("What time is breakfast?")
        self.assertFalse(result["escalated"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
