"""A small local tool-calling agent for CloudClimateML.

The agent uses a locally hosted Ollama model to turn natural-language weather
descriptions into a call to the deployed ``POST /predict`` endpoint, then
explains the result. It is intentionally stateless with respect to the cloud
API: the LLM runs locally, only the five-feature prediction request leaves the
machine.

Run from the repository root::

    python -m src.agents.climate_agent

Environment variables:
    CLIMATE_AGENT_MODEL: Ollama model name (default ``qwen2.5:7b``).
    CLIMATE_API_URL: Prediction API base URL (default ``http://51.21.220.147:5000``).
    CLIMATE_API_TIMEOUT: HTTP timeout in seconds (default ``10``).
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable

from ollama import Client

from .tools import (
    PREDICT_RAIN_TOOL,
    get_api_url,
    predict_rain,
)

DEFAULT_MODEL = "qwen2.5:7b"
MAX_TOOL_ITERATIONS = 4

SYSTEM_PROMPT = """You are CloudClimateML's local rainfall assistant.

Your job is to help the user get a rainfall prediction from the CloudClimateML
API and explain it briefly.

Inputs you need (all five, in this order):
1. temperature in degrees Celsius (-10 to 50)
2. humidity in percent (0 to 100)
3. wind_speed in km/h (0 to 150)
4. cloud_cover in oktas (0 to 8)
5. pressure in hPa (950 to 1060)

Rules:
- Extract the five values from the user's natural-language message.
- If any value is missing, ambiguous, or has unclear units, ask the user for it.
  Never guess or invent a value.
- Once all five values are present, call the predict_rain tool exactly once.
- After the tool returns, explain the result in two or three short sentences.
  Mention the confidence if it is available.
- Falling pressure combined with rising humidity are the strongest rain
  indicators; mention this when it is relevant to the values.
- The model was trained on Australian WeatherAUS data and may not generalise
  well to other climates. Mention this limitation when appropriate.
- If the tool returns an error, tell the user what is wrong and ask for
  corrected values. Do not fabricate a prediction.
- Do not call any tool other than predict_rain.
"""

# Tool name -> callable. Keeping the dispatch table here makes it easy to add
# tools later without changing the loop.
TOOL_IMPLEMENTATIONS = {
    "predict_rain": predict_rain,
}


class ClimateAgent:
    """Stateful conversation wrapper around an Ollama tool-calling model."""

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        """Create an agent.

        Args:
            model: Ollama model name. Defaults to ``CLIMATE_AGENT_MODEL`` or
                ``qwen2.5:7b``.
            client: Optional injected Ollama client (useful for tests). A new
                ``ollama.Client`` is created when omitted.
            max_iterations: Maximum number of model/tool round trips.
        """
        self.model = model or os.getenv("CLIMATE_AGENT_MODEL", DEFAULT_MODEL)
        self.client = client if client is not None else Client()
        self.max_iterations = max(1, max_iterations)
        self.messages: list[Any] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def reset(self) -> None:
        """Clear the conversation while keeping the system prompt."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def seed_history(self, history: Iterable[dict[str, str]] | None) -> None:
        """Append prior user/assistant turns (used by the optional web UI)."""
        for turn in history or []:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                self.messages.append({"role": role, "content": content})

    def chat(self, user_message: str) -> str:
        """Send a user message through the bounded tool-calling loop.

        Args:
            user_message: The user's natural-language message.

        Returns:
            The model's final text answer, or a helpful fallback if the loop
            reaches its iteration limit.
        """
        text = (user_message or "").strip()
        if not text:
            return "Please describe the weather conditions you want me to assess."

        self.messages.append({"role": "user", "content": text})

        for _ in range(self.max_iterations):
            response = self.client.chat(
                model=self.model,
                messages=self.messages,
                tools=[PREDICT_RAIN_TOOL],
            )
            message = response.message
            self.messages.append(message)

            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                content = getattr(message, "content", "") or ""
                return content.strip() or (
                    "I could not produce an explanation. Please try rephrasing "
                    "your weather values."
                )

            for call in tool_calls:
                self.messages.append(self._execute_tool(call))

        return (
            "I could not finish the prediction after several tool attempts. "
            "Please check the five values and try again."
        )

    def _execute_tool(self, call: Any) -> dict[str, str]:
        """Run one tool call and return an Ollama ``tool`` message."""
        name = self._tool_name(call)
        arguments = self._tool_arguments(call)

        function = TOOL_IMPLEMENTATIONS.get(name)
        if function is None:
            result: dict[str, Any] = {
                "status": "error",
                "error": f"Unknown tool {name!r}.",
            }
        else:
            try:
                result = function(**arguments)
            except TypeError as exc:
                result = {
                    "status": "error",
                    "error": f"Invalid arguments for {name}: {exc}",
                }
            except Exception as exc:  # defensive: never let a tool kill the loop
                result = {
                    "status": "error",
                    "error": f"Tool {name} failed: {exc}",
                }

        return {
            "role": "tool",
            "tool_name": name or "unknown",
            "content": json.dumps(result),
        }

    @staticmethod
    def _tool_name(call: Any) -> str:
        function = getattr(call, "function", None)
        name = getattr(function, "name", "")
        return name if isinstance(name, str) else ""

    @staticmethod
    def _tool_arguments(call: Any) -> dict[str, Any]:
        function = getattr(call, "function", None)
        arguments = getattr(function, "arguments", {}) or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return {}
        return dict(arguments) if isinstance(arguments, dict) else {}


def main() -> None:
    """Interactive CLI entry point. Type ``exit`` or ``quit`` to stop."""
    agent = ClimateAgent()

    print("CloudClimateML local agent")
    print(f"Model: {agent.model}")
    print(f"Prediction API: {get_api_url()}")
    print('Type "exit" or "quit" to stop.\n')

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_message.lower() in {"exit", "quit"}:
            break
        if not user_message:
            continue

        try:
            reply = agent.chat(user_message)
        except Exception as exc:  # e.g. Ollama is not running
            reply = (
                f"Agent error: {exc}. Make sure Ollama is running and the model "
                f"'{agent.model}' is available (ollama pull {agent.model})."
            )

        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    main()
