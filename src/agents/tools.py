"""Validation helpers and the HTTP prediction tool for the climate agent.

This module deliberately contains no LLM code. That keeps the tool callable
(and testable) without Ollama or network access.
"""

from __future__ import annotations

import math
import os
from typing import Any

import requests

# Default target is the local Flask API. Override with CLIMATE_API_URL.
DEFAULT_API_URL = "http://127.0.0.1:5000"
DEFAULT_API_TIMEOUT = 10.0

# The order the /predict endpoint expects. Keep this tuple as the single
# source of truth so the feature vector cannot silently drift.
FEATURE_ORDER: tuple[str, ...] = (
    "temperature",
    "humidity",
    "wind_speed",
    "cloud_cover",
    "pressure",
)

# Plausible physical ranges used to catch extraction mistakes from the LLM.
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (-10.0, 50.0),   # degrees Celsius
    "humidity": (0.0, 100.0),       # percent
    "wind_speed": (0.0, 150.0),     # km/h
    "cloud_cover": (0.0, 8.0),      # oktas
    "pressure": (950.0, 1060.0),    # hPa
}

FEATURE_UNITS: dict[str, str] = {
    "temperature": "C",
    "humidity": "%",
    "wind_speed": "km/h",
    "cloud_cover": "oktas (0-8)",
    "pressure": "hPa",
}


class FeatureValidationError(ValueError):
    """Raised when a feature is missing, non-numeric, or out of range."""


def _coerce_number(name: str, value: Any) -> float:
    """Convert *value* to a finite float, raising a helpful error otherwise."""
    if isinstance(value, bool) or value is None:
        raise FeatureValidationError(
            f"{name} must be a number in {FEATURE_UNITS[name]}."
        )

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FeatureValidationError(
            f"{name} must be a number in {FEATURE_UNITS[name]}, got {value!r}."
        ) from exc

    if not math.isfinite(number):
        raise FeatureValidationError(f"{name} must be a finite number.")

    return number


def validate_features(
    temperature: Any,
    humidity: Any,
    wind_speed: Any,
    cloud_cover: Any,
    pressure: Any,
) -> list[float]:
    """Validate the five inputs and return them in ``FEATURE_ORDER``.

    Args:
        temperature: Air temperature in degrees Celsius (-10 to 50).
        humidity: Relative humidity in percent (0 to 100).
        wind_speed: Wind speed in km/h (0 to 150).
        cloud_cover: Cloud cover in oktas (0 to 8).
        pressure: Atmospheric pressure in hPa (950 to 1060).

    Returns:
        A list of five floats ordered exactly as ``/predict`` expects:
        ``[temperature, humidity, wind_speed, cloud_cover, pressure]``.

    Raises:
        FeatureValidationError: If a value is missing, non-numeric, or outside
            its plausible range.
    """
    raw_values = {
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "cloud_cover": cloud_cover,
        "pressure": pressure,
    }

    values: dict[str, float] = {}
    for name in FEATURE_ORDER:
        number = _coerce_number(name, raw_values[name])
        low, high = FEATURE_RANGES[name]
        if not low <= number <= high:
            raise FeatureValidationError(
                f"{name}={number:g} {FEATURE_UNITS[name]} is outside the "
                f"plausible range {low:g}-{high:g} {FEATURE_UNITS[name]}."
            )
        values[name] = number

    return [values[name] for name in FEATURE_ORDER]


def get_api_url() -> str:
    """Return the configured prediction API base URL without a trailing slash."""
    return os.getenv("CLIMATE_API_URL", DEFAULT_API_URL).rstrip("/")


def get_api_timeout() -> float:
    """Return the configured request timeout in seconds, falling back safely."""
    raw = os.getenv("CLIMATE_API_TIMEOUT", str(DEFAULT_API_TIMEOUT))
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_API_TIMEOUT
    return timeout if timeout > 0 else DEFAULT_API_TIMEOUT


def predict_rain(
    temperature: Any,
    humidity: Any,
    wind_speed: Any,
    cloud_cover: Any,
    pressure: Any,
) -> dict[str, Any]:
    """Validate the five features and call ``POST /predict``.

    Returns a JSON-serialisable dictionary. Success responses contain
    ``status="success"``, the validated ``features`` list, and whatever the API
    returned (for example ``prediction`` and ``confidence``). All failures are
    returned as ``status="error"`` instead of raising, so the agent can explain
    the problem and ask the user for corrected input.
    """
    try:
        features = validate_features(
            temperature=temperature,
            humidity=humidity,
            wind_speed=wind_speed,
            cloud_cover=cloud_cover,
            pressure=pressure,
        )
    except FeatureValidationError as exc:
        return {"status": "error", "error": str(exc)}

    url = f"{get_api_url()}/predict"
    timeout = get_api_timeout()

    try:
        response = requests.post(
            url,
            json={"features": features},
            timeout=timeout,
        )
    except requests.Timeout:
        return {
            "status": "error",
            "error": f"Prediction API timed out after {timeout:g} seconds.",
        }
    except requests.ConnectionError:
        return {
            "status": "error",
            "error": f"Could not connect to the prediction API at {url}.",
        }
    except requests.RequestException as exc:
        return {"status": "error", "error": f"Prediction API request failed: {exc}"}

    if not response.ok:
        detail = (response.text or "").strip()[:300]
        if response.status_code == 400:
            message = (
                "Prediction API rejected the input (HTTP 400). "
                "Check the five feature values and their ranges."
            )
        elif response.status_code == 503:
            message = (
                "Prediction API is unavailable (HTTP 503). "
                "The prediction model is missing or failed to load."
            )
        else:
            message = f"Prediction API returned HTTP {response.status_code}."
        if detail:
            message = f"{message} Server detail: {detail}"
        return {
            "status": "error",
            "error": message,
            "http_status": response.status_code,
        }

    try:
        data = response.json()
    except ValueError:
        return {
            "status": "error",
            "error": "Prediction API returned a response that was not valid JSON.",
        }

    if not isinstance(data, dict):
        return {
            "status": "error",
            "error": "Prediction API returned an unexpected JSON payload.",
        }

    if data.get("error"):
        return {
            "status": "error",
            "error": str(data["error"]),
            "features": features,
        }

    return {"status": "success", **data, "features": features}


# Ollama/OpenAI-style function schema exposed to the local model.
PREDICT_RAIN_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "predict_rain",
        "description": (
            "Predict whether it will rain tomorrow using the CloudClimateML "
            "API. Call this only after all five weather values are known. "
            "Values outside the stated ranges will be rejected."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "temperature": {
                    "type": "number",
                    "description": "Air temperature in degrees Celsius (-10 to 50).",
                },
                "humidity": {
                    "type": "number",
                    "description": "Relative humidity in percent (0 to 100).",
                },
                "wind_speed": {
                    "type": "number",
                    "description": "Wind speed in km/h (0 to 150).",
                },
                "cloud_cover": {
                    "type": "number",
                    "description": "Cloud cover in oktas (0 to 8).",
                },
                "pressure": {
                    "type": "number",
                    "description": "Atmospheric pressure in hPa (950 to 1060).",
                },
            },
            "required": list(FEATURE_ORDER),
        },
    },
}
