# ☁️ CloudClimateML — A Cloud-Deployed Machine Learning System for Rainfall Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-EC2-orange?style=for-the-badge&logo=amazon-aws&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

> **Live API:** [http://51.21.220.147:5000](http://51.21.220.147:5000)  
> **Project Type:** Applied Machine Learning / Cloud Systems Research  
> **Author:** Ranak Ghosh  
> **Version:** 1.0   

---

## 📑 Research Summary

### 1. Motivation
Accurate short-term rainfall prediction is essential for agriculture, disaster preparedness, transportation safety, and water resource management. While high-resolution numerical weather models exist, they are computationally expensive and rarely accessible to students or independent researchers.

**CloudClimateML** investigates whether lightweight machine-learning techniques can produce reliable rainfall forecasts and be deployed as an accessible, cloud-based API.

The project demonstrates:
* Fully reproducible ML training.
* Transparent preprocessing pipelines.
* Low-cost deployment on AWS Free Tier.
* Open-access inference via REST API.

![Demo Screenshot](demo_screenshot.png)

### 2. Research Questions
This work aims to answer:
* Can classical ML methods predict rainfall with competitive performance compared to complex simulations?
* Which meteorological factors most influence rain occurrence?
* Can such a model be deployed efficiently in a real-time cloud environment?
* What trade-offs exist between accuracy, simplicity, and deployment cost?

---

## 📊 Methodology

### 3. Dataset
The study utilizes the **WeatherAUS** dataset (Australian Bureau of Meteorology, 2008–2017).
* **Size:** 10 years of historical observations.
* **Scope:** Multiple weather stations across Australia.
* **Target Variable:** `RainTomorrow` (Binary Classification).
* *Data was cleaned and curated to avoid leakage and temporal bias.*

### 4. Preprocessing Pipeline
To ensure reproducibility, a strict pipeline was implemented:
1.  **Imputation:** Handled missing values (Median for numerics, Mode for categoricals).
2.  **Cleaning:** Removed corrupted and inconsistent rows.
3.  **Normalization:** Standardized continuous features.
4.  **Encoding:** Transformed categorical features for machine readability.
5.  **Splitting:** Strict Train/Test separation.

**Final Feature Set:**
* Temperature
* Humidity
* Wind Speed
* Cloud Cover
* Atmospheric Pressure

### 5. Model
**Algorithm:** Random Forest Classifier.

This model was selected because it is interpretable, robust to outliers, resistant to overfitting, and highly efficient in production environments. The trained model is serialized as `model.pkl` for direct loading inside the web API.

---

## 📈 Evaluation & Results

### 6. Performance Metrics
| Metric | Result |
| :--- | :--- |
| **Test Accuracy** | ~0.85 |
| **Training Stability** | High |
| **Overfitting** | Minimal |
| **Key Predictors** | Pressure, Humidity, Temperature |

**Key Observation:**
Drops in atmospheric pressure combined with increased humidity strongly correlate with rainfall. This aligns with meteorological theory, supporting the model's validity rather than it simply being a "black-box" statistical fit.

> **Dataset / split note:** The ~0.85 figure is the **WeatherAUS** test-set accuracy reported for the 80/20 train-test split implemented in `train_model.py` (`test_size=0.2`, `random_state=42`). The benchmark table in the next section comes from a different, synthetic dataset and is not directly comparable.

---

## 🏗️ System Architecture

The system follows a standard MLOps deployment pattern:

```text
Dataset
   ↓
Preprocessing + Training (Python / Scikit-Learn)
   ↓
Saved Model (.pkl)
   ↓
Flask API → Gunicorn
   ↓
AWS EC2 (Ubuntu, Free Tier)

```

### Advantages
* **Scalable:** Can handle increased load via load balancers.
* **Accessible:** Available via standard HTTP requests.
* **Cost-Effective:** Runs efficiently on minimal hardware.
* **Reproducible:** Codebase allows for easy retraining.

---

### 🌐 API Usage
Researchers and developers can access the model via the REST API.

**Endpoint:** `POST /predict`

**Payload Example:**

```json
{
  "features": [23.5, 65, 7.4, 4.0, 1013.2]
}
```
Features must be supplied in this exact order: **temperature (°C), humidity (%), wind speed (km/h), cloud cover (oktas 0–8), pressure (hPa)**.

Response Example:
```json
{
  "prediction": "Rain",
  "confidence": 0.82
}
```

> **Repository note:** The checked-in `coding/AWS-ClimateML/app.py` exposes `/predict` alongside `/` and `/get_weather`. It loads the retrained 5-feature pipeline from `models/model_5feat.pkl`; the original 20-feature `model/model.pkl` is untouched.

---

## 🤖 Local AI Agents

CloudClimateML includes an optional **local AI agent layer** in `src/agents/`. It lets a user describe weather conditions in natural language, uses a local LLM to extract the five model inputs, calls the prediction API, and explains the answer.

### Architecture

```text
User (CLI or optional local web UI)
        ↓
Local Ollama agent  (qwen2.5:7b by default)
  • extracts the 5 features
  • validates ranges / asks for missing values
  • calls predict_rain(...)
        ↓  HTTP POST /predict
Local Flask API  (default: http://127.0.0.1:5000)
  • loads models/model_5feat.pkl
  • returns prediction + confidence
        ↓
Local LLM explains the prediction and confidence
```

By default the agent talks to the local Flask API, so the whole loop runs on
your machine. Set `CLIMATE_API_URL` to the EC2 URL if you want to target the
deployed API instead. The language model and the conversation always stay
local.

### Why local?

* **Privacy:** weather descriptions and conversations do not leave the machine; only the numeric prediction request is sent to the configured API.
* **Free:** no paid LLM API, no GPU instance, and no extra cloud cost.
* **Keeps the API lightweight:** the Flask service only runs the small scikit-learn pipeline and does not host a 7B model.
* **Off by default:** `src/agents/` is not imported by the Flask app, so the existing API behaviour is unchanged.

### Setup

Prerequisites: Python 3.10+ and [Ollama](https://ollama.com/) installed and running locally.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install the Flask API and local agent dependencies
pip install -r coding/AWS-ClimateML/requirements.txt
pip install -r requirements-agent.txt

# 3. Start the local prediction API (terminal 1)
python coding/AWS-ClimateML/app.py

# 4. In terminal 2 (same venv), pull the default local model
ollama pull qwen2.5:7b

# 5. Optional configuration (defaults shown)
export CLIMATE_AGENT_MODEL=qwen2.5:7b
export CLIMATE_API_URL=http://127.0.0.1:5000
export CLIMATE_API_TIMEOUT=10

# 6. Run the interactive CLI
python -m src.agents.climate_agent
```

If the local API is not running, the agent reports the connection error instead
of guessing a prediction.

Type `exit` or `quit` to stop. The agent makes at most four model/tool round trips per message.

### Example conversation

```text
You: Tomorrow looks like 24 C, 68% humidity, 12 km/h wind, 6 oktas of cloud,
     and the pressure is 1004 hPa. Will it rain?

Agent: [calls predict_rain(temperature=24, humidity=68, wind_speed=12,
        cloud_cover=6, pressure=1004)]

Agent: The model predicts Rain with about 51% confidence. Falling pressure
combined with high humidity is the strongest rain signal in these values.
Keep in mind that the model was trained on Australian WeatherAUS data, so it
may not generalise to other climates.
```

### Optional local web UI

A separate Flask app exposes the same agent at `POST /chat` and serves a small chat page. It runs only when started manually and never affects the EC2 deployment:

```bash
python -m src.agents.chat_server
# open http://127.0.0.1:5001
```

Request body: `{"message": "...", "history": [{"role": "user", "content": "..."}]}`.

### Tests

The agent tests are fully offline — no Ollama process and no network access are required:

```bash
pip install -r requirements-dev.txt
pytest
```

### Limitation: small local models can mis-extract numbers

A 7B local model is convenient and private, but it can misread values such as "1013" as "103", confuse units, or swap fields. This is why the agent:

1. validates every input against a plausible physical range before calling the API;
2. returns a clear error and asks the model to request corrected values instead of predicting;
3. is instructed to ask for missing values rather than guess them.

Always check the extracted values when a prediction looks surprising.

---

### 📊 Experimental Results
To validate the choice of Random Forest, we benchmarked it against standard baselines using a controlled dataset. The experiments confirm that the ensemble approach offers superior predictive performance.

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression (Baseline) | 0.9300 | 0.9346 |
| Decision Tree | 0.9500 | 0.9519 |
| **Random Forest (Proposed)** | **0.9650** | **0.9671** |

> **Dataset / split note:** These scores are produced by `src/experiment_runner.py` on a synthetic `sklearn.datasets.make_classification` dataset (1,000 samples, 5 features, 80/20 split), **not on WeatherAUS**. They are a model-family sanity check only. The WeatherAUS result is the ~0.85 test accuracy reported above; the two sets of numbers should not be compared directly.

**Key Findings:**
* **Non-Linear Capability:** The Random Forest outperformed the Logistic Regression baseline (3.5 percentage points improvement), indicating that the weather data contains complex, non-linear feature interactions that simple linear models cannot capture.
* **Stability:** Unlike the single Decision Tree, which is prone to overfitting, the Random Forest (ensemble method) maintained the highest accuracy by averaging predictions across multiple estimators.

---





### DIscussion

### 9.Limitations
* **Spatial constraints:** The model does not currently incorporate spatial relationships between neighboring weather stations.

* **Temporal limits:** No time-series forecasting (single-day prediction only).

* **Geography:** Data is limited to the Australian climate context.

  ![Image](https://github.com/user-attachments/assets/b0bf4b57-5a19-4d96-b24b-082941c34935)

### 10. Future Directions
Next phases of research include:

* [x] **Local AI agents** — optional Ollama-powered assistant that extracts features from natural language and explains API predictions (see [Local AI Agents](#-local-ai-agents)).
* [ ] Add LSTM / Temporal Deep-Learning forecasting.
* [ ] Implement Automated Retraining Pipelines (CI/CD for ML).
* [ ] Dockerized Deployment (AWS ECS / Kubernetes).
* [ ] Explainability using SHAP and feature attribution.
* [ ] Uncertainty quantification.

### 11. Research Impact
CloudClimateML demonstrates that high-quality, deployable AI systems can be built by researchers using open-source tools and cloud infrastructure — without requiring expensive hardware. This project serves as a template for real-world systems engineering in academic settings.

---

### Repository Structure
```
AWS-ClimateML/
│
├── coding/
│   └── AWS-ClimateML/          # Existing Flask app + ML pipeline
│       ├── app.py              # Flask API (/, /get_weather, /predict)
│       ├── preprocess.py
│       ├── train_model.py
│       ├── src/                # Training / experiment scripts
│       │   └── train.py        # Trains the 5-feature pipeline
│       ├── model/model.pkl     # Original 20-feature artifact (untouched)
│       ├── models/
│       │   ├── model_5feat.pkl # New 5-feature Pipeline used by /predict
│       │   └── MODEL_INFO.md   # Metrics, split, versions
│       ├── data/weatherAUS.csv
│       ├── templates/index.html
│       └── requirements.txt    # Production API dependencies
│
├── src/
│   └── agents/                 # Local AI agent layer (not deployed)
│       ├── __init__.py
│       ├── climate_agent.py    # Ollama tool-calling loop + CLI
│       ├── tools.py            # Validation + POST /predict client
│       ├── chat_server.py      # Optional local Flask /chat wrapper
│       └── templates/chat.html
│
├── tests/                      # Offline pytest suite
│   ├── test_agent_tools.py
│   └── test_predict_endpoint.py
│
├── requirements-agent.txt      # Local agent dependencies
├── requirements-dev.txt        # Agent + test dependencies
├── pytest.ini
└── README.md                   # Project documentation
```
### Acknowledgements
* Australian Bureau of Meteorology for the open-access dataset.

* Scikit-Learn Contributors for the robust ML tools.

* AWS Free Tier for providing accessible infrastructure.

### License
MIT License — Open for academic and educational use.

### Built by Ranak Ghosh.

### 🖊️ Citation
If you use this code or methodology in your research, please cite it as follows:

> **Ghosh, R.** (2025). *CloudClimateML: A Scalable Framework for Australian Climate Prediction*. GitHub Repository.

**BibTeX:**
```bibtex
@misc{ghosh2025cloudclimate,
  author = {Ghosh, Ranak},
  title = {CloudClimateML: A Scalable Framework for Australian Climate Prediction},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Ranakghosh7/AWS-ClimateML}}
}
```
