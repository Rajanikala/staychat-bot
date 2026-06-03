"""
StayChat AI — Interactive CLI Demo
Run: python src/cli_demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from bot import StayChatBot

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║          🏨  THE GRAND HORIZON HOTEL  —  AI Concierge           ║
║              Powered by StayChat AI  |  Hyderabad               ║
╚══════════════════════════════════════════════════════════════════╝
 Type your question in English, Hindi, or Hinglish.
 Commands: 'quit' to exit | 'reset' to clear history | 'intent' for last intent
"""

def run_cli():
    print(BANNER)
    bot = StayChatBot()
    session_id = "cli_session_001"
    last_intent = None

    while True:
        try:
            user_input = input("\n👤 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! Thank you for choosing The Grand Horizon Hotel. 🏨")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("\nGoodbye! Thank you for choosing The Grand Horizon Hotel. 🏨")
            break
        if user_input.lower() == "reset":
            bot.sessions.pop(session_id, None)
            print("✅  Conversation history cleared.")
            continue
        if user_input.lower() == "intent":
            print(f"🏷️  Last detected intent: {last_intent or 'N/A'}")
            continue

        result = bot.chat(user_input, session_id=session_id)
        last_intent = result.get("intent", "other")

        print(f"\n🤖 Concierge: {result['response']}")
        print(f"   [Intent: {last_intent} | Escalated: {result.get('escalated', False)}]")
        if result.get("error"):
            print(f"   ⚠️  Error: {result['error']}")


if __name__ == "__main__":
    run_cli()
