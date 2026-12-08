# Model Information — model_5feat.pkl

Generated: 2026-12-08 16:25 UTC

## Artifact

- **File:** `models/model_5feat.pkl`
- **Type:** scikit-learn `Pipeline` (`SimpleImputer` + `RandomForestClassifier`)
- **Training script:** `src/train.py`
- **Dataset:** `data/weatherAUS.csv`
- **Rows used (target non-null):** 142,193
- **Train rows:** 113,754
- **Test rows:** 28,439
- **Split:** `train_test_split(test_size=0.2, random_state=42, stratify=y)`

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

- **scikit-learn:** 1.9.1
- **pandas:** 2.3.3
- **Python:** 3.14.7

## Test metrics

| Metric | Value |
| :--- | :--- |
| Accuracy | 0.8390 |
| F1 (positive class = Rain) | 0.5496 |

## Feature importances

| Feature | Importance |
| :--- | :--- |
| temperature | 0.124381 |
| humidity | 0.504418 |
| wind_speed | 0.062473 |
| cloud_cover | 0.128223 |
| pressure | 0.180505 |
