"""Tests for the Flask ``POST /predict`` endpoint using Flask's test client.

The valid-input test loads the real ``models/model_5feat.pkl`` artifact. The
missing-model test points the app at a nonexistent path and verifies the
explicit 503 response.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "coding" / "AWS-ClimateML" / "app.py"

VALID_PAYLOAD = {"features": [23.5, 65, 7.4, 4.0, 1013.2]}


def load_api_module() -> ModuleType:
    """Import the nested Flask app without relying on package layout."""
    spec = importlib.util.spec_from_file_location("climate_api_app", APP_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load app module from {APP_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def api() -> ModuleType:
    """Fresh app module per test, with the model cache cleared."""
    module = load_api_module()
    module._MODEL = None
    module._MODEL_ERROR = None
    module._MODEL_LOADED_PATH = None
    return module


@pytest.fixture()
def client(api: ModuleType):
    return api.app.test_client()


def test_predict_valid_input_returns_prediction_and_confidence(client) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.get_json()
    assert set(body) == {"prediction", "confidence"}
    assert body["prediction"] in {"Rain", "No Rain"}
    assert isinstance(body["confidence"], float)
    assert 0.0 <= body["confidence"] <= 1.0


@pytest.mark.parametrize(
    "features",
    [
        [],
        [23.5, 65, 7.4, 4.0],
        [23.5, 65, 7.4, 4.0, 1013.2, 99],
    ],
)
def test_predict_wrong_length_returns_400(client, features: list[float]) -> None:
    response = client.post("/predict", json={"features": features})

    assert response.status_code == 400
    assert "exactly 5" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("index", "value", "feature_name"),
    [
        (0, -10.1, "temperature"),
        (0, 50.1, "temperature"),
        (1, -1, "humidity"),
        (1, 101, "humidity"),
        (2, -1, "wind_speed"),
        (2, 151, "wind_speed"),
        (3, -1, "cloud_cover"),
        (3, 9, "cloud_cover"),
        (4, 949, "pressure"),
        (4, 1061, "pressure"),
    ],
)
def test_predict_out_of_range_returns_400(
    client, index: int, value: float, feature_name: str
) -> None:
    features = list(VALID_PAYLOAD["features"])
    features[index] = value

    response = client.post("/predict", json={"features": features})

    assert response.status_code == 400
    assert feature_name in response.get_json()["error"]


def test_predict_non_numeric_returns_400(client) -> None:
    features = list(VALID_PAYLOAD["features"])
    features[4] = "1013.2"

    response = client.post("/predict", json={"features": features})

    assert response.status_code == 400
    assert "must be a number" in response.get_json()["error"]


def test_predict_missing_model_returns_503(
    client, api: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing_model.pkl")

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
    error = response.get_json()["error"].lower()
    assert "model" in error
    assert "could not load" in error
