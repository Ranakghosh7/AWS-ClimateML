"""Offline tests for the local agent's prediction tool.

These tests never import Ollama and never touch the network: ``requests.post``
is always mocked.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import requests

from src.agents import tools

VALID_INPUTS = {
    "temperature": 23.5,
    "humidity": 65,
    "wind_speed": 7.4,
    "cloud_cover": 4.0,
    "pressure": 1013.2,
}

VALID_VECTOR = [23.5, 65.0, 7.4, 4.0, 1013.2]


class FakeResponse:
    """Minimal stand-in for a ``requests.Response``."""

    def __init__(
        self,
        status_code: int = 200,
        payload: object = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 400

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of the developer's shell environment."""
    monkeypatch.delenv("CLIMATE_API_URL", raising=False)
    monkeypatch.delenv("CLIMATE_API_TIMEOUT", raising=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", -10.1),
        ("temperature", 50.1),
        ("humidity", -0.1),
        ("humidity", 100.1),
        ("wind_speed", -0.1),
        ("wind_speed", 150.1),
        ("cloud_cover", -0.1),
        ("cloud_cover", 8.1),
        ("pressure", 949.9),
        ("pressure", 1060.1),
    ],
)
def test_validation_rejects_out_of_range_values(field: str, value: float) -> None:
    inputs = {**VALID_INPUTS, field: value}

    with pytest.raises(tools.FeatureValidationError):
        tools.validate_features(**inputs)


@pytest.mark.parametrize("value", ["hot", None, True, float("nan"), float("inf")])
def test_validation_rejects_non_numeric_values(value: object) -> None:
    inputs = {**VALID_INPUTS, "temperature": value}

    with pytest.raises(tools.FeatureValidationError):
        tools.validate_features(**inputs)


def test_validation_accepts_range_boundaries() -> None:
    features = tools.validate_features(
        temperature=-10,
        humidity=100,
        wind_speed=150,
        cloud_cover=8,
        pressure=1060,
    )

    assert features == [-10.0, 100.0, 150.0, 8.0, 1060.0]


def test_feature_vector_uses_api_order() -> None:
    # Deliberately pass the keyword arguments in a different order.
    features = tools.validate_features(
        pressure=1013.2,
        cloud_cover=4.0,
        wind_speed=7.4,
        humidity=65,
        temperature=23.5,
    )

    assert features == VALID_VECTOR


def test_tool_schema_requires_all_five_features_in_order() -> None:
    schema = tools.PREDICT_RAIN_TOOL["function"]["parameters"]

    assert schema["required"] == list(tools.FEATURE_ORDER)
    assert list(schema["properties"]) == list(tools.FEATURE_ORDER)


def test_predict_rain_posts_expected_payload_and_returns_api_data() -> None:
    response = FakeResponse(payload={"prediction": "Rain", "confidence": 0.82})

    with patch.object(tools.requests, "post", return_value=response) as post:
        result = tools.predict_rain(**VALID_INPUTS)

    post.assert_called_once()
    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "http://127.0.0.1:5000/predict"
    assert kwargs["json"] == {"features": VALID_VECTOR}
    assert kwargs["timeout"] == 10.0
    assert result["status"] == "success"
    assert result["prediction"] == "Rain"
    assert result["confidence"] == 0.82
    assert result["features"] == VALID_VECTOR


def test_predict_rain_respects_api_url_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLIMATE_API_URL", "http://localhost:8123/")
    response = FakeResponse(payload={"prediction": "No Rain", "confidence": 0.71})

    with patch.object(tools.requests, "post", return_value=response) as post:
        tools.predict_rain(**VALID_INPUTS)

    assert post.call_args.args[0] == "http://localhost:8123/predict"


def test_predict_rain_does_not_call_api_for_invalid_input() -> None:
    with patch.object(tools.requests, "post") as post:
        result = tools.predict_rain(**{**VALID_INPUTS, "humidity": 150})

    post.assert_not_called()
    assert result["status"] == "error"
    assert "humidity" in result["error"]


def test_predict_rain_handles_timeout() -> None:
    with patch.object(tools.requests, "post", side_effect=requests.Timeout("slow")):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert "timed out" in result["error"].lower()


def test_predict_rain_handles_connection_error() -> None:
    with patch.object(
        tools.requests, "post", side_effect=requests.ConnectionError("no route")
    ):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert "could not connect" in result["error"].lower()


def test_predict_rain_handles_http_error() -> None:
    response = FakeResponse(status_code=500, text="internal error")

    with patch.object(tools.requests, "post", return_value=response):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert "500" in result["error"]
    assert "internal error" in result["error"]


@pytest.mark.parametrize(
    ("status_code", "expected_phrase"),
    [
        (400, "rejected the input"),
        (503, "unavailable"),
    ],
)
def test_predict_rain_surfaces_api_rejection_and_unavailability(
    status_code: int, expected_phrase: str
) -> None:
    response = FakeResponse(status_code=status_code, text="server detail")

    with patch.object(tools.requests, "post", return_value=response):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert result["http_status"] == status_code
    assert expected_phrase in result["error"]
    assert "server detail" in result["error"]


def test_predict_rain_handles_non_json_response() -> None:
    response = FakeResponse(payload=ValueError("not json"), text="<html>oops</html>")

    with patch.object(tools.requests, "post", return_value=response):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert "json" in result["error"].lower()


def test_predict_rain_propagates_api_error_field() -> None:
    response = FakeResponse(payload={"error": "invalid feature count"})

    with patch.object(tools.requests, "post", return_value=response):
        result = tools.predict_rain(**VALID_INPUTS)

    assert result["status"] == "error"
    assert "invalid feature count" in result["error"]
