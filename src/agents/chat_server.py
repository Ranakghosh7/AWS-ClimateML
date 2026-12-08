"""Optional local Flask wrapper for the climate agent.

This server is *separate* from the deployed EC2 API. It is not imported by
``coding/AWS-ClimateML/app.py`` and is only started manually on a machine that
runs Ollama. The production API therefore stays unaffected.

Run from the repository root::

    python -m src.agents.chat_server

Then open http://127.0.0.1:5001.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from flask import Flask, jsonify, render_template, request

from .climate_agent import ClimateAgent


def create_app(agent_factory: Callable[..., ClimateAgent] = ClimateAgent) -> Flask:
    """Build the optional chat app.

    Args:
        agent_factory: Callable returning a ``ClimateAgent``. Injectable so the
            endpoint can be tested without Ollama.
    """
    app = Flask(__name__)

    @app.get("/")
    def index() -> str:
        return render_template("chat.html")

    @app.post("/chat")
    def chat() -> Any:
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "message is required"}), 400

        history = payload.get("history", [])
        if not isinstance(history, list):
            history = []

        try:
            agent = agent_factory()
            agent.seed_history(history)
            reply = agent.chat(message)
        except Exception as exc:  # Ollama not running, model missing, etc.
            return jsonify({"error": f"Agent unavailable: {exc}"}), 503

        return jsonify({"reply": reply})

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("CLIMATE_CHAT_PORT", "5001"))
    app.run(host="127.0.0.1", port=port, debug=False)
