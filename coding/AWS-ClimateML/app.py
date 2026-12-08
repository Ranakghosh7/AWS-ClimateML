import math
import pickle
from pathlib import Path
from typing import Any

from flask import Flask, render_template, request, jsonify
import requests

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_5feat.pkl"

FEATURE_NAMES = ("temperature", "humidity", "wind_speed", "cloud_cover", "pressure")
FEATURE_RANGES = {
    "temperature": (-10.0, 50.0),   # degrees Celsius
    "humidity": (0.0, 100.0),       # percent
    "wind_speed": (0.0, 150.0),     # km/h
    "cloud_cover": (0.0, 8.0),      # oktas
    "pressure": (950.0, 1060.0),    # hPa
}

_MODEL: Any | None = None
_MODEL_ERROR: str | None = None
_MODEL_LOADED_PATH: Path | None = None


def _load_model() -> tuple[Any | None, str | None]:
    """Load the 5-feature pipeline, returning ``(model, error)``.

    The model is cached after the first successful or failed load. A missing or
    broken artifact is never replaced by a fallback: the route returns 503.
    """
    global _MODEL, _MODEL_ERROR, _MODEL_LOADED_PATH

    if _MODEL is not None and _MODEL_LOADED_PATH == MODEL_PATH:
        return _MODEL, None
    if _MODEL_ERROR is not None and _MODEL_LOADED_PATH == MODEL_PATH:
        return None, _MODEL_ERROR

    try:
        with MODEL_PATH.open("rb") as handle:
            model = pickle.load(handle)
        if not hasattr(model, "predict_proba"):
            raise TypeError("Loaded object does not implement predict_proba().")
    except Exception as exc:
        _MODEL = None
        _MODEL_ERROR = (
            f"Prediction model unavailable: could not load {MODEL_PATH} "
            f"({type(exc).__name__}: {exc})."
        )
        _MODEL_LOADED_PATH = MODEL_PATH
        return None, _MODEL_ERROR

    _MODEL = model
    _MODEL_ERROR = None
    _MODEL_LOADED_PATH = MODEL_PATH
    return _MODEL, None


def _validate_features(payload: Any) -> tuple[list[float] | None, str | None]:
    """Validate the JSON payload and return ``(values, error)``.

    The API accepts exactly the five features in the documented order:
    temperature, humidity, wind_speed, cloud_cover, pressure.
    """
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object with a 'features' list."

    features = payload.get("features")
    if not isinstance(features, list):
        return None, "'features' must be a list of 5 numbers."
    if len(features) != len(FEATURE_NAMES):
        return None, (
            f"'features' must contain exactly {len(FEATURE_NAMES)} values, "
            f"got {len(features)}."
        )

    values: list[float] = []
    for name, raw in zip(FEATURE_NAMES, features):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None, f"Feature '{name}' must be a number."
        value = float(raw)
        if not math.isfinite(value):
            return None, f"Feature '{name}' must be a finite number."
        low, high = FEATURE_RANGES[name]
        if not low <= value <= high:
            return None, (
                f"Feature '{name}'={value:g} is outside the allowed range "
                f"{low:g} to {high:g}."
            )
        values.append(value)

    return values, None


@app.route('/predict', methods=['POST'])
def predict():
    """Predict rain using the retrained 5-feature pipeline."""
    payload = request.get_json(silent=True)
    values, validation_error = _validate_features(payload)
    if validation_error:
        return jsonify({'error': validation_error}), 400

    model, model_error = _load_model()
    if model_error:
        return jsonify({'error': model_error}), 503

    try:
        prediction = int(model.predict([values])[0])
        probabilities = model.predict_proba([values])[0]
        classes = [int(label) for label in getattr(model, "classes_", [])]
        if prediction not in classes:
            raise ValueError(f"Model returned unexpected class {prediction}.")
        confidence = float(probabilities[classes.index(prediction)])
    except Exception as exc:
        return jsonify(
            {'error': f"Prediction failed: {type(exc).__name__}: {exc}"}
        ), 500

    label = "Rain" if prediction == 1 else "No Rain"
    return jsonify({'prediction': label, 'confidence': confidence})


# Route for the Home Page
@app.route('/')
def home():
    return render_template('index.html') 
 

# Route to get Real-Time Weather 
@app.route('/get_weather', methods=['POST']) 
def get_weather():
    city = request.form.get('city')
    
    if not city:
        return jsonify({'error': 'Please enter a city name!'})

    # 1. Geocoding: Convert City Name -> Latitude & Longitude
    # We use Open-Meteo's Geocoding API 
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
    
    try:
        geo_response = requests.get(geo_url).json()
        
        if 'results' not in geo_response:
            return jsonify({'error': 'City not found. Try a bigger city!'})
            
        lat = geo_response['results'][0]['latitude']
        lon = geo_response['results'][0]['longitude']
        city_name = geo_response['results'][0]['name']
        country = geo_response['results'][0]['country']

        # 2. Weather: Get Real Data using Lat/Lon
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        weather_response = requests.get(weather_url).json()
        
        current_weather = weather_response['current_weather']
        
        # 3. Return the real data to your website
        return jsonify({
            'city': city_name,
            'country': country,
            'temperature': current_weather['temperature'],
            'windspeed': current_weather['windspeed'],
            'status': 'Success'
        })

    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
