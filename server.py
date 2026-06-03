"""
StayChat AI — Flask API Server
Endpoints:
  POST /chat          — multi-turn chat
  GET  /health        — health check
  POST /reset_session — clear conversation history
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys

# Allow running from repo root
sys.path.insert(0, os.path.dirname(__file__))
from bot import StayChatBot

app = Flask(__name__)
CORS(app)

# Boot the bot once at startup
print("[Server] Initialising StayChatBot …")
bot = StayChatBot()
print("[Server] Ready ✓")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "llama-3.1-8b-instant (Groq)"}), 200


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    user_message = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_message:
        return jsonify({"error": "message is required"}), 400

    result = bot.chat(user_message, session_id=session_id)
    return jsonify(result), 200


@app.route("/reset_session", methods=["POST"])
def reset_session():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get("session_id", "default")
    bot.sessions.pop(session_id, None)
    return jsonify({"status": "session reset", "session_id": session_id}), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
