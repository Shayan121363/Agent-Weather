# AgentWeather — Technical Report

- **GitHub Repository**: https://github.com/Shayan121363/Agent-Weather
- **Live Dashboard**: https://agent-weather-app.streamlit.app/

## 1. Data Sources & Multi-Source Fusion
- **Live Weather Telemetry**: OpenWeather Current Weather API (`temperature_c`, `humidity_pct`, `wind_speed_kmh`, `wind_direction_deg`, `precipitation_mm`).
- **Live Air Quality Telemetry**: AQICN / WAQI Geo-Feed API (`aqi`).
- **Historical & Continuous Backfill**: Open-Meteo Archive & Air Quality APIs (`temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `us_aqi`, `uv_index`), with a deterministic meteorological synthetic generator fallback for zero-credential / offline CI/CD execution.
- **Time Alignment**: All sources are normalized to UTC hourly timestamps (`floor("h")`), outer-merged with source priority (`combine_first`), and reindexed onto a continuous hourly grid.

## 2. Imputation Strategy
1. **Short Gaps (<= 3 hours)**: Time-weighted interpolation on a `DatetimeIndex`.
2. **Persistent Gaps**: Diurnal 24-hour seasonal median grouped by hour-of-day.
3. **Boundary Edges**: Backward-fill followed by forward-fill.
4. **Physical Clamping**: `humidity_pct` and `rain_probability_pct` in `[0, 100]`, `uv_index`, `precipitation_mm`, `wind_speed_kmh`, `aqi >= 0`, and `wind_direction_deg % 360`.

## 3. Feature Engineering & Targets
- **Temporal Cyclics**: `sin_hour`, `cos_hour`, `sin_month`, `cos_month`, `dayofweek`, `dayofyear`.
- **Autoregressive & Rolling Features**: Lags (`1h, 2h, 3h, 6h, 12h, 24h`), 1h/3h rates of change (`diff_1h`, `diff_3h`), and rolling statistics (`mean`, `std`, `max`, `min` over `3h, 6h, 12h, 24h`).
- **Targets**: Shifted 24 hours ahead (`target_24h_<metric>`). The newest 24 hours have `NaN` targets and are reserved strictly for live forecasting.

## 4. Model Choices, Validation & Registry Gate
Each of the 8 target series is trained using a chronological time-based split (last 7 days held out for validation) across three distinct families plus a 24-hour naive persistence baseline:
- **Statistical**: `SARIMAX(1,1,1)x(1,0,0,24)`
- **Classical ML**: `RandomForestRegressor` and `StandardScaler + Ridge`
- **Deep Learning**: `StandardScaler + PyTorchLSTMRegressor` (`torch.nn.LSTM` + `nn.Linear`, with `MLPRegressor` fallback if `torch` is unavailable)
- **Evaluation**: Compared using **RMSE**, **MAE**, and **R²** against the 24-hour naive baseline.
- **Registry Gate**: `ModelRegistryManager` only replaces the production model when the new candidate achieves a strictly lower validation RMSE.

## 5. Issues Encountered & Fixes
- **Pandas Time-Interpolation Error**: Calling `interpolate(method="time")` on a DataFrame with a `RangeIndex` raised `ValueError`. Fixed by constructing a temporary `DatetimeIndex` series during interpolation.
- **Python 3.15 / Pandas 3.1 Deprecations**: Replaced `datetime.datetime.utcnow()` and `dayofyear` with timezone-aware `datetime.now(timezone.utc)` and `day_of_year`.
- **Forecast Agent Model Bypass**: The initial Forecast Agent loaded `.joblib` artifacts but used hardcoded sine curves instead of `model.predict()`. Fixed to construct 24-hour shifted feature vectors and run true model inference (with physical bounds).
- **Unscaled Linear/Neural Models**: Added `StandardScaler` pipelines for `Ridge` and `MLPRegressor` to stabilize convergence.

## 6. Agent Performance, Alerts, Drift & LLM Reliability
- **LangGraph Orchestration**: Wired a 4-node `StateGraph` (`forecast -> alert -> weather_report -> drift`) sharing `AgentWeatherState` and persisting `latest_agent_state.json` + Feature Store ledgers.
- **Alert Quality**: Fixed-rule hazard engine evaluates all 6 core metrics for **General Public**, **Sensitive Groups**, and **Outdoor Workers** across `ADVISORY`, `WARNING`, and `CRITICAL` tiers.
- **Drift Detection**: Dual-mode monitoring checks **Data Drift** (live telemetry Z-score vs saved `training_feature_stats.json`, threshold `2.5`) and **Model Drift** (recent Forecast Ledger RMSE vs validation RMSE, threshold `1.5x`), automatically triggering `run_training_pipeline()` when exceeded.
- **LLM Call Failures & Fallbacks**: Every Groq Llama-3.3-70B call logs prompt, response, latency, and status to `agent_calls.jsonl`; any missing key, HTTP error, or timeout logs to `agent_failures.jsonl` and seamlessly falls back to a deterministic broadcast-style bulletin.
