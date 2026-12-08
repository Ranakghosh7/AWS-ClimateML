"""Train the 5-feature CloudClimateML rainfall model.

The API accepts exactly five features, in this order:

    temperature, humidity, wind_speed, cloud_cover, pressure

They are mapped to late-afternoon WeatherAUS observations:

    Temp3pm, Humidity3pm, WindSpeed3pm, Cloud3pm, Pressure3pm

The fitted object is a single scikit-learn ``Pipeline`` containing median
imputation and a RandomForestClassifier. It is saved to
``models/model_5feat.pkl``; the original ``model/model.pkl`` is untouched.

Run from anywhere::

    python coding/AWS-ClimateML/src/train.py
"""

from __future__ import annotations

import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "weatherAUS.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "model_5feat.pkl"
INFO_PATH = MODEL_DIR / "MODEL_INFO.md"

# (API feature name, WeatherAUS column). The tuple order is the API order.
FEATURES: tuple[tuple[str, str], ...] = (
    ("temperature", "Temp3pm"),
    ("humidity", "Humidity3pm"),
    ("wind_speed", "WindSpeed3pm"),
    ("cloud_cover", "Cloud3pm"),
    ("pressure", "Pressure3pm"),
)

TARGET_COLUMN = "RainTomorrow"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series, int]:
    """Load and clean the five WeatherAUS features and binary target.

    Rows with a missing target are dropped. Missing feature values are kept so
    that the pipeline's median imputer can learn medians from the training
    split only (no leakage from the test set).
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the WeatherAUS CSV there before training."
        )

    source_columns = [source for _, source in FEATURES]
    df = pd.read_csv(path, usecols=[*source_columns, TARGET_COLUMN])
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    X = df[source_columns].copy()
    X.columns = [name for name, _ in FEATURES]

    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isna().any():
        unexpected = sorted(df.loc[y.isna(), TARGET_COLUMN].astype(str).unique())
        raise ValueError(f"Unexpected {TARGET_COLUMN} values: {unexpected}")

    return X, y.astype(int), len(df)


def write_model_info(
    accuracy: float,
    f1: float,
    importances: list[tuple[str, float]],
    row_count: int,
    train_count: int,
    test_count: int,
) -> None:
    """Write a reproducible record of the artifact, split, versions and metrics."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    importance_lines = "\n".join(
        f"| {name} | {value:.6f} |" for name, value in importances
    )

    content = f"""# Model Information — model_5feat.pkl

Generated: {generated_at}

## Artifact

- **File:** `models/model_5feat.pkl`
- **Type:** scikit-learn `Pipeline` (`SimpleImputer` + `RandomForestClassifier`)
- **Training script:** `src/train.py`
- **Dataset:** `data/weatherAUS.csv`
- **Rows used (target non-null):** {row_count:,}
- **Train rows:** {train_count:,}
- **Test rows:** {test_count:,}
- **Split:** `train_test_split(test_size={TEST_SIZE}, random_state={RANDOM_STATE}, stratify=y)`

## Features (API order)

| API feature | WeatherAUS column |
| :--- | :--- |
| temperature | `Temp3pm` |
| humidity | `Humidity3pm` |
| wind_speed | `WindSpeed3pm` |
| cloud_cover | `Cloud3pm` |
| pressure | `Pressure3pm` |

Missing feature values are imputed with the **training-set median** inside the
pipeline. The target is `RainTomorrow` (`No` = 0, `Yes` = 1).

## Versions

- **scikit-learn:** {sklearn.__version__}
- **pandas:** {pd.__version__}
- **Python:** {sys.version.split()[0]}

## Test metrics

| Metric | Value |
| :--- | :--- |
| Accuracy | {accuracy:.4f} |
| F1 (positive class = Rain) | {f1:.4f} |

## Feature importances

| Feature | Importance |
| :--- | :--- |
{importance_lines}
"""

    INFO_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Train, evaluate, save the pipeline, and write MODEL_INFO.md."""
    X, y, row_count = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(),
        y.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    classifier = pipeline.named_steps["classifier"]
    importances = list(
        zip(
            [name for name, _ in FEATURES],
            (float(value) for value in classifier.feature_importances_),
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as handle:
        pickle.dump(pipeline, handle)

    write_model_info(
        accuracy=accuracy,
        f1=f1,
        importances=importances,
        row_count=row_count,
        train_count=len(y_train),
        test_count=len(y_test),
    )

    print(f"Saved pipeline to {MODEL_PATH}")
    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test F1 (Rain): {f1:.4f}")
    print("Feature importances:")
    for name, value in importances:
        print(f"  {name:12s} {value:.6f}")


if __name__ == "__main__":
    main()
