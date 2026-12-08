"""Local AI agent layer for CloudClimateML.

The agent runs locally with Ollama and calls the remote ``POST /predict``
endpoint over HTTP. Nothing in this package is imported by the deployed Flask
API, so the EC2 Free Tier deployment remains lightweight.
"""

from .tools import (
    FEATURE_ORDER,
    FEATURE_RANGES,
    PREDICT_RAIN_TOOL,
    FeatureValidationError,
    predict_rain,
    validate_features,
)

__all__ = [
    "FEATURE_ORDER",
    "FEATURE_RANGES",
    "PREDICT_RAIN_TOOL",
    "FeatureValidationError",
    "predict_rain",
    "validate_features",
]
