# ⛅ AgentWeather

Autonomous, serverless 24-hour weather & air-quality forecasting system powered by **PyTorch (LSTM)**, **Scikit-learn**, **SARIMAX**, **SHAP**, **Hopsworks Feature Store**, **LangGraph**, **Groq LLM**, **GitHub Actions**, and **Streamlit + Plotly**.

- **Live Dashboard**: https://agent-weather-app.streamlit.app/
- **Repository**: https://github.com/Shayan121363/Agent-Weather

## Forecasted Metrics (Next 24 Hours)
1. **Air Quality Index (AQI)**
2. **Temperature (°C)**
3. **Precipitation (`mm` & Rain Probability `%`)**
4. **Humidity (`%`)**
5. **UV Index**
6. **Wind (Speed `km/h` & Direction `°`)**

## Architecture & Key Features
- **Multi-Source Feature Pipeline**: Fetches live telemetry from OpenWeather & AQICN plus continuous hourly backfill from Open-Meteo (with deterministic meteorological fallback), aligns timestamps to UTC, imputes gaps, and engineers cyclical, lag (`1h–24h`), rate-of-change, and rolling features.
- **Model Training & Registry Gate**: Chronological train/validation split comparing **SARIMAX**, **Ridge**, **Random Forest**, and **PyTorch LSTM** against a 24-hour naive persistence baseline using **RMSE**, **MAE**, and **R²**. Only replaces the registered model when validation RMSE improves for the target city.
- **4-Agent LangGraph Workflow**:
  - **Forecast Agent**: Generates 24-hour predictions and logs them to the Forecast Ledger.
  - **Alert Agent**: Evaluates hazard thresholds for **General Public**, **Sensitive Groups**, and **Outdoor Workers**.
  - **Weather Report Agent**: Synthesizes a broadcast-style report via Groq LLM (with deterministic fallback) and logs every call/failure.
  - **Drift Agent**: Monitors data drift (Z-score) and model drift (RMSE ratio), triggering automated retraining when thresholds are exceeded.
- **Explainability & Responsive Dashboard**: Interactive 4-tab Streamlit + Plotly UI with 24h forecasts, wind compass, alerts, EDA, model leaderboard, SHAP attributions, and drift/audit ledgers—responsive across desktop, tablet, and mobile.

## Project Structure
```text
├── app.py                        # Responsive Streamlit + Plotly dashboard
├── run_feature_pipeline.py       # Hourly ingestion, fusion, imputation & feature engineering
├── run_training_pipeline.py      # Chronological split, multi-family training & registry gate
├── run_agent_workflow.py         # LangGraph 4-agent execution & drift-triggered retraining
├── src/
│   ├── config.py                 # Metrics, hazard thresholds, .env loading & paths
│   ├── hopsworks_client.py       # Hopsworks Feature Store & Model Registry (+ Parquet fallback)
│   ├── data_pipeline/
│   │   └── feature_pipeline.py   # OpenWeather, AQICN, Open-Meteo & FeaturePipeline
│   ├── models/
│   │   └── train_evaluate.py     # Baseline, SARIMAX, Ridge, Random Forest & PyTorch LSTM
│   ├── explainability/
│   │   └── shap_explainer.py     # SHAP global & local feature attribution
│   └── agents/
│       ├── langgraph_ensemble.py # 4-node LangGraph StateGraph & Groq LLM client
│       └── logging_engine.py     # Forecast, agent call, failure & drift ledgers
├── .github/workflows/
│   ├── hourly_feature_pipeline.yml # Hourly ingestion + agent workflow
│   └── daily_training.yml          # Daily training + pytest suite
├── tests/
│   └── test_pipeline.py          # Pytest verification suite
├── requirements.txt
└── REPORT.md                     # Technical report on data, models & agent performance
```

## Quickstart (Local)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
python run_feature_pipeline.py
python run_training_pipeline.py
python run_agent_workflow.py
python -m streamlit run app.py
```

Run tests:
```bash
python -m pytest tests/ -v
```

## Environment Variables (`.env` / GitHub Secrets)
Create a `.env` file in the project root (ignored by `.gitignore`) or add these as **GitHub Actions Secrets**. Everything works out-of-the-box with Open-Meteo and deterministic fallbacks if omitted:
- `OPENWEATHER_API_KEY` — OpenWeather Current Weather API key
- `AQICN_API_KEY` — AQICN / WAQI air-quality token
- `GROQ_API_KEY` — Groq API key for Weather Report synthesis
- `GROQ_MODEL` — Optional Groq model override (default: `openai/gpt-oss-120b`)
- `HOPSWORKS_API_KEY` — Hopsworks Feature Store & Model Registry API key
- `HOPSWORKS_PROJECT_NAME` — Hopsworks project name
- `TARGET_CITY` — Default city (default: `London`)
- `TARGET_LAT` / `TARGET_LON` — Optional default coordinates

## Deployment (Streamlit Community Cloud / Render / Hugging Face Spaces)
1. Push this repository to GitHub (ensure `.env` is not committed).
2. Connect the repository to **Streamlit Community Cloud** (main file: `app.py`) or **Render** (`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`).
3. Add your API keys in the hosting platform's environment secrets.
