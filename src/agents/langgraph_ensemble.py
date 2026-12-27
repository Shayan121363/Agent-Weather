"""
LangGraph Multi-Agent Architecture for AgentWeather.
Four specialized agents arranged in a LangGraph StateGraph:
1. Forecast Agent: Loads latest features & best trained models, produces 24h predictions across all metrics.
2. Alert Agent: Evaluates public safety, sensitive groups, and outdoor worker hazard thresholds.
3. Weather Report Agent: Generates news-style broadcast summary (Groq LLM + deterministic fallback).
4. Drift Agent: Checks both Data Drift (live vs training stats) and Model Drift (recent error vs val RMSE).
"""

import os
import time
import json
import datetime
import numpy as np
import pandas as pd
import requests
import joblib
import logging
from typing import Dict, Any, List, TypedDict, Optional, Tuple

from src.config import (
    TARGET_METRICS, HAZARD_THRESHOLDS, GROQ_API_KEY, MODELS_DIR
)
from src.agents.logging_engine import LedgerManager
from src.hopsworks_client import FeatureStoreManager

logger = logging.getLogger("agentweather.langgraph")


class AgentWeatherState(TypedDict):
    timestamp: str
    city: str
    current_features: Dict[str, Any]
    forecast_24h: Dict[str, List[Dict[str, Any]]]
    forecast_summary: Dict[str, Dict[str, float]]
    alerts: List[Dict[str, Any]]
    weather_report: str
    drift_status: Dict[str, Any]
    retrain_triggered: bool
    status: str


class LLMClient:
    """Handles LLM synthesis using Groq API with deterministic broadcast fallback."""
    def __init__(self, api_key: str = GROQ_API_KEY):
        self.api_key = api_key
        self.endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        city: str = "London",
        summary: Optional[Dict[str, Any]] = None,
        alerts: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
    ) -> Tuple[str, float, str, Optional[str]]:
        start_time = time.time()
        if not self.api_key:
            latency = (time.time() - start_time) * 1000
            return (
                self._fallback_synthesis(city, summary or {}, alerts or []),
                latency,
                "FALLBACK",
                "No GROQ_API_KEY provided; used deterministic broadcast synthesis",
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        primary_model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        candidate_models = list(dict.fromkeys([primary_model, "openai/gpt-oss-120b", "openai/gpt-oss-20b"]))
        last_err = None
        try:
            for candidate in candidate_models:
                payload = {
                    "model": candidate,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.4,
                    "max_tokens": 2048,
                }
                resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=12)
                latency = (time.time() - start_time) * 1000
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    return content, latency, "SUCCESS", None
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code != 404 and "model_not_found" not in resp.text:
                    break
            return self._fallback_synthesis(city, summary or {}, alerts or []), (time.time() - start_time) * 1000, "FAILED", last_err
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return self._fallback_synthesis(city, summary or {}, alerts or []), latency, "FAILED", str(e)

    def _fallback_synthesis(self, city: str, summ: Dict[str, Any], alerts: List[Dict[str, Any]]) -> str:
        """Deterministic news-style weather bulletin when LLM endpoint is unavailable."""
        t = summ.get("temperature_c", {})
        aqi = summ.get("aqi", {})
        rain = summ.get("precipitation_mm", {})
        prob = summ.get("rain_probability_pct", {})
        hum = summ.get("humidity_pct", {})
        uv = summ.get("uv_index", {})
        wind = summ.get("wind_speed_kmh", {})

        alert_lines = (
            "\n".join([f"- **{a['severity']} ({a['audience']})**: {a['headline']} — {a['advice']}" for a in alerts])
            if alerts
            else "- All clear: No severe meteorological or air-quality hazards forecasted over the next 24 hours."
        )

        return (
            f"### 24-Hour Weather & Air Quality Desk — {city}\n\n"
            f"**Headline:** Expect temperatures between **{t.get('min', 0)}°C** and **{t.get('max', 0)}°C** "
            f"(mean **{t.get('mean', 0)}°C**) with peak air quality reaching **{aqi.get('max', 0)} AQI**.\n\n"
            f"**Atmospheric & Precipitation Outlook:**\n"
            f"- **Rain & Humidity:** Precipitation peaks around **{rain.get('max', 0)} mm/h** "
            f"(rain probability up to **{prob.get('max', 0)}%**), with relative humidity ranging from "
            f"**{hum.get('min', 0)}%** to **{hum.get('max', 0)}%**.\n"
            f"- **Solar & Wind:** UV Index peaks at **{uv.get('max', 0)}**, while surface winds reach up to "
            f"**{wind.get('max', 0)} km/h**.\n\n"
            f"**Safety & Hazard Advisories:**\n{alert_lines}\n"
        )


def _clamp_metric(metric: str, val: float, hour: int) -> float:
    """Enforces physical bounds on forecasted values."""
    if metric in ("humidity_pct", "rain_probability_pct"):
        return float(np.clip(val, 0.0, 100.0))
    if metric == "uv_index":
        return 0.0 if (hour < 6 or hour > 19) else float(np.clip(val, 0.0, 13.0))
    if metric in ("precipitation_mm", "wind_speed_kmh", "aqi"):
        return float(max(0.0, val))
    if metric == "wind_direction_deg":
        return float(val % 360.0)
    return float(val)


class AgentWeatherGraph:
    """Coordinates the four LangGraph agent nodes via StateGraph."""
    def __init__(self):
        self.ledger = LedgerManager()
        self.fs_manager = FeatureStoreManager()
        self.llm = LLMClient()
        self.graph = self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import StateGraph, END
            builder = StateGraph(AgentWeatherState)
            builder.add_node("forecast", self.forecast_agent_node)
            builder.add_node("alert", self.alert_agent_node)
            builder.add_node("weather_report", self.weather_report_agent_node)
            builder.add_node("drift", self.drift_agent_node)

            builder.set_entry_point("forecast")
            builder.add_edge("forecast", "alert")
            builder.add_edge("alert", "weather_report")
            builder.add_edge("weather_report", "drift")
            builder.add_edge("drift", END)
            return builder.compile()
        except Exception as e:
            logger.warning(f"LangGraph StateGraph unavailable ({e}); using sequential runner.")
            return None

    # --- Node 1: Forecast Agent ---
    def forecast_agent_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """
        Loads the latest feature row from Feature Store and the best trained model per metric,
        generates 24-hour predictions, and saves them to the Forecast Ledger.
        """
        logger.info("[Forecast Agent] Generating 24-hour forecast ensemble...")
        now = datetime.datetime.fromisoformat(state["timestamp"]).replace(minute=0, second=0, microsecond=0)

        # Load latest engineered feature row if available and sync current_features
        feat_df = self.fs_manager.get_feature_group("weather_airquality_features", version=1)
        latest_row = feat_df.iloc[-1].to_dict() if not feat_df.empty else {}
        for m, v in state["current_features"].items():
            latest_row[m] = float(v)

        forecast_horizon_records = []
        forecast_24h = {}
        forecast_summary = {}

        for metric in TARGET_METRICS:
            model_path = os.path.join(MODELS_DIR, f"best_model_{metric}.joblib")
            current_val = float(state["current_features"].get(metric, latest_row.get(metric, 20.0)))
            predictions = []

            if os.path.exists(model_path):
                artifact = joblib.load(model_path)
                model = artifact["model"]
                model_name = artifact.get("model_name", "ensemble")
                feature_cols = artifact["feature_cols"]

                # Check if winner is SARIMAX (statsmodels) vs tabular ML (RF/Ridge/MLP)
                if model_name == "sarimax" and hasattr(model, "forecast"):
                    raw_preds = model.forecast(steps=24)
                    for h in range(1, 25):
                        target_time = now + datetime.timedelta(hours=h)
                        val = round(_clamp_metric(metric, float(raw_preds[h - 1]), target_time.hour), 2)
                        predictions.append({"hour_ahead": h, "timestamp": target_time.isoformat(), "value": val})
                        forecast_horizon_records.append({
                            "timestamp": state["timestamp"],
                            "forecast_for_time": target_time.isoformat(),
                            "metric": metric,
                            "predicted_value": val,
                            "model_name": model_name,
                        })
                else:
                    # Build 24 hourly feature vectors using latest feature context + shifted time cyclics
                    def _safe_float(v, default=0.0):
                        try:
                            return float(v) if v is not None and not pd.isna(v) else default
                        except (TypeError, ValueError):
                            return default

                    rows = []
                    for h in range(1, 25):
                        t = now + datetime.timedelta(hours=h)
                        row = {
                            col: _safe_float(latest_row.get(col), current_val if col == metric else 0.0)
                            for col in feature_cols
                        }
                        if "sin_hour" in row:
                            row["sin_hour"] = float(np.sin(2 * np.pi * t.hour / 24.0))
                        if "cos_hour" in row:
                            row["cos_hour"] = float(np.cos(2 * np.pi * t.hour / 24.0))
                        if "sin_month" in row:
                            row["sin_month"] = float(np.sin(2 * np.pi * t.month / 12.0))
                        if "cos_month" in row:
                            row["cos_month"] = float(np.cos(2 * np.pi * t.month / 12.0))
                        if "dayofweek" in row:
                            row["dayofweek"] = float(t.weekday())
                        if "dayofyear" in row:
                            row["dayofyear"] = float(t.timetuple().tm_yday)
                        rows.append(row)

                    X_pred = pd.DataFrame(rows, columns=feature_cols).fillna(0.0)
                    raw_preds = model.predict(X_pred)

                    for h in range(1, 25):
                        target_time = now + datetime.timedelta(hours=h)
                        val = round(_clamp_metric(metric, float(raw_preds[h - 1]), target_time.hour), 2)
                        predictions.append({"hour_ahead": h, "timestamp": target_time.isoformat(), "value": val})
                        forecast_horizon_records.append({
                            "timestamp": state["timestamp"],
                            "forecast_for_time": target_time.isoformat(),
                            "metric": metric,
                            "predicted_value": val,
                            "model_name": model_name,
                        })
            else:
                # Naive persistence fallback if no trained model exists yet
                for h in range(1, 25):
                    target_time = now + datetime.timedelta(hours=h)
                    val = round(_clamp_metric(metric, current_val, target_time.hour), 2)
                    predictions.append({"hour_ahead": h, "timestamp": target_time.isoformat(), "value": val})
                    forecast_horizon_records.append({
                        "timestamp": state["timestamp"],
                        "forecast_for_time": target_time.isoformat(),
                        "metric": metric,
                        "predicted_value": val,
                        "model_name": "naive_persistence",
                    })

            forecast_24h[metric] = predictions
            vals = [p["value"] for p in predictions]
            forecast_summary[metric] = {
                "mean": round(float(np.mean(vals)), 2),
                "max": round(float(np.max(vals)), 2),
                "min": round(float(np.min(vals)), 2),
            }

        self.ledger.log_forecasts(forecast_horizon_records)
        state["forecast_24h"] = forecast_24h
        state["forecast_summary"] = forecast_summary
        return state

    # --- Node 2: Alert Agent ---
    def alert_agent_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """
        Fixed-rule hazard evaluation across all 6 metrics for:
        General Public, Sensitive Groups, and Outdoor Workers.
        """
        logger.info("[Alert Agent] Evaluating hazard thresholds...")
        alerts = []
        summ = state["forecast_summary"]

        # 1. AQI
        max_aqi = summ.get("aqi", {}).get("max", 0.0)
        if max_aqi >= HAZARD_THRESHOLDS["aqi"]["outdoor_workers"]:
            alerts.append({
                "severity": "CRITICAL", "audience": "Outdoor Workers & General Public", "metric": "aqi",
                "headline": f"Hazardous Air Quality Warning (Peak AQI: {max_aqi})",
                "advice": "Pause non-essential outdoor work. Mandatory N95/FFP2 masks and indoor HEPA filtration.",
            })
        elif max_aqi >= HAZARD_THRESHOLDS["aqi"]["general"]:
            alerts.append({
                "severity": "WARNING", "audience": "General Public", "metric": "aqi",
                "headline": f"Unhealthy Air Quality Advisory (Peak AQI: {max_aqi})",
                "advice": "Avoid prolonged outdoor exertion and keep windows closed during peak hours.",
            })
        elif max_aqi >= HAZARD_THRESHOLDS["aqi"]["sensitive"]:
            alerts.append({
                "severity": "ADVISORY", "audience": "Sensitive Groups", "metric": "aqi",
                "headline": f"Elevated Air Pollution (Peak AQI: {max_aqi})",
                "advice": "People with asthma, heart/lung disease, children, and elderly should limit strenuous outdoor activity.",
            })

        # 2. Temperature
        max_temp = summ.get("temperature_c", {}).get("max", 20.0)
        min_temp = summ.get("temperature_c", {}).get("min", 20.0)
        if max_temp >= HAZARD_THRESHOLDS["temperature_c"]["heat_outdoor_workers"]:
            alerts.append({
                "severity": "CRITICAL", "audience": "Outdoor Workers", "metric": "temperature_c",
                "headline": f"Extreme Heat Stress Hazard (Peak {max_temp}°C)",
                "advice": "Enforce mandatory 15-minute shaded hydration breaks every 45 minutes.",
            })
        elif max_temp >= HAZARD_THRESHOLDS["temperature_c"]["heat_general"]:
            alerts.append({
                "severity": "WARNING", "audience": "General Public & Sensitive Groups", "metric": "temperature_c",
                "headline": f"Heat Advisory (Peak {max_temp}°C)",
                "advice": "Stay hydrated and avoid direct sun exposure between 11:00 and 16:00.",
            })
        if min_temp <= HAZARD_THRESHOLDS["temperature_c"]["cold_severe"]:
            alerts.append({
                "severity": "CRITICAL", "audience": "General Public & Outdoor Workers", "metric": "temperature_c",
                "headline": f"Severe Freezing Hazard (Low {min_temp}°C)",
                "advice": "Frostbite and hypothermia risk; insulated PPE and heated shelter breaks required.",
            })

        # 3. UV Index
        max_uv = summ.get("uv_index", {}).get("max", 0.0)
        if max_uv >= HAZARD_THRESHOLDS["uv_index"]["very_high_outdoor"]:
            alerts.append({
                "severity": "WARNING", "audience": "Outdoor Workers & Sensitive Groups", "metric": "uv_index",
                "headline": f"Very High UV Radiation (Index {max_uv})",
                "advice": "SPF 50+ sunscreen, UV-blocking eyewear, and wide-brimmed hats required.",
            })
        elif max_uv >= HAZARD_THRESHOLDS["uv_index"]["high"]:
            alerts.append({
                "severity": "ADVISORY", "audience": "General Public", "metric": "uv_index",
                "headline": f"High UV Exposure Window (Index {max_uv})",
                "advice": "Seek shade during solar noon and wear sun protection.",
            })

        # 4. Precipitation & Humidity
        max_rain = summ.get("precipitation_mm", {}).get("max", 0.0)
        max_rain_prob = summ.get("rain_probability_pct", {}).get("max", 0.0)
        max_humidity = summ.get("humidity_pct", {}).get("max", 0.0)
        if max_rain >= HAZARD_THRESHOLDS["precipitation_mm"]["heavy_rain"]:
            alerts.append({
                "severity": "WARNING", "audience": "General Public & Commuters", "metric": "precipitation_mm",
                "headline": f"Heavy Rainfall & Localized Flood Alert ({max_rain} mm/h)",
                "advice": "Allow extra transit time and avoid low-lying flood-prone roadways.",
            })
        elif max_rain_prob >= 75.0:
            alerts.append({
                "severity": "ADVISORY", "audience": "General Public & Outdoor Workers", "metric": "rain_probability_pct",
                "headline": f"High Rain Probability ({max_rain_prob}%)",
                "advice": "Plan waterproof gear and protect moisture-sensitive outdoor equipment.",
            })

        if max_humidity >= HAZARD_THRESHOLDS["humidity_pct"]["high_heat_risk"] and max_temp >= 28.0:
            alerts.append({
                "severity": "ADVISORY", "audience": "Sensitive Groups & Outdoor Workers", "metric": "humidity_pct",
                "headline": f"Muggy Heat-Index Discomfort (Humidity {max_humidity}%)",
                "advice": "High humidity reduces evaporative cooling; increase hydration frequency.",
            })

        # 5. Wind Speed
        max_wind = summ.get("wind_speed_kmh", {}).get("max", 0.0)
        if max_wind >= HAZARD_THRESHOLDS["wind_speed_kmh"]["gale_outdoor_workers"]:
            alerts.append({
                "severity": "CRITICAL", "audience": "Outdoor Workers", "metric": "wind_speed_kmh",
                "headline": f"Gale Force Wind Warning ({max_wind} km/h)",
                "advice": "Halt high-altitude crane, scaffolding, and roofing operations immediately.",
            })
        elif max_wind >= HAZARD_THRESHOLDS["wind_speed_kmh"]["high_wind_general"]:
            alerts.append({
                "severity": "WARNING", "audience": "General Public", "metric": "wind_speed_kmh",
                "headline": f"High Wind Advisory ({max_wind} km/h)",
                "advice": "Secure loose outdoor objects and use caution when driving high-profile vehicles.",
            })

        state["alerts"] = alerts
        return state

    # --- Node 3: Weather Report Agent ---
    def weather_report_agent_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """Synthesizes forecasts and alerts into a news-style broadcast report."""
        logger.info("[Weather Report Agent] Synthesizing news-style report...")
        summ = state["forecast_summary"]
        alerts = state["alerts"]
        alert_text = "\n".join([f"- [{a['severity']}] {a['headline']}: {a['advice']}" for a in alerts]) or "No active severe hazard warnings."

        prompt_data = (
            f"City: {state['city']}\nTimestamp: {state['timestamp']}\n"
            f"24h Forecast Summary:\n"
            f"- Temperature: {summ.get('temperature_c', {}).get('min', 0)}°C to {summ.get('temperature_c', {}).get('max', 0)}°C (mean {summ.get('temperature_c', {}).get('mean', 0)}°C)\n"
            f"- AQI: Peak {summ.get('aqi', {}).get('max', 0)} (mean {summ.get('aqi', {}).get('mean', 0)})\n"
            f"- Precipitation: Peak {summ.get('precipitation_mm', {}).get('max', 0)} mm/h (Rain Prob max {summ.get('rain_probability_pct', {}).get('max', 0)}%)\n"
            f"- Humidity: {summ.get('humidity_pct', {}).get('min', 0)}% to {summ.get('humidity_pct', {}).get('max', 0)}%\n"
            f"- UV Index: Peak {summ.get('uv_index', {}).get('max', 0)}\n"
            f"- Wind: Peak {summ.get('wind_speed_kmh', {}).get('max', 0)} km/h\n\n"
            f"Active Alerts:\n{alert_text}"
        )

        system_prompt = (
            "You are a broadcast meteorologist for AgentWeather News. Write a crisp, engaging "
            "news-style 24-hour weather and air quality report with clear headings, key numbers, "
            "and practical advice for the general public, sensitive groups, and outdoor workers."
        )

        report, latency, status, err = self.llm.complete(
            system_prompt, prompt_data, city=state["city"], summary=summ, alerts=alerts
        )

        self.ledger.log_agent_call(
            agent_name="WeatherReportAgent",
            prompt=prompt_data,
            response=report,
            latency_ms=latency,
            status=status,
            model="Groq-Llama-3.3-70B" if status == "SUCCESS" else "Deterministic-Fallback",
            error_msg=err,
        )

        state["weather_report"] = report
        return state

    # --- Node 4: Drift Agent ---
    def drift_agent_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """
        Checks both:
        1. Data Drift: Live feature values vs saved training distribution stats (Z-score > 2.5).
        2. Model Drift: Recent forecast error vs validation RMSE (ratio > 1.5x).
        """
        logger.info("[Drift Agent] Checking data and model drift metrics...")
        drift_results = {}
        retrain_needed = False

        stats_path = os.path.join(MODELS_DIR, "training_feature_stats.json")
        train_stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

        eval_path = os.path.join(MODELS_DIR, "model_evaluation_summary.json")
        eval_summary = json.load(open(eval_path)) if os.path.exists(eval_path) else {}

        # 1. Data Drift checks
        for metric in ["aqi", "temperature_c", "wind_speed_kmh", "humidity_pct"]:
            curr_val = float(state["current_features"].get(metric, 20.0))
            m_stats = train_stats.get(metric, {})
            hist_mean = m_stats.get("mean", 20.0 if metric == "temperature_c" else 50.0)
            hist_std = m_stats.get("std", 6.0 if metric == "temperature_c" else 15.0)
            z_score = abs(curr_val - hist_mean) / max(hist_std, 1e-4)

            drift_detected = z_score > 2.5
            action = "TRIGGER_RETRAINING" if drift_detected else "NO_ACTION"
            if drift_detected:
                retrain_needed = True

            drift_results[f"{metric}_data"] = {
                "drift_type": "data_drift_zscore",
                "metric": metric,
                "score": round(float(z_score), 3),
                "threshold": 2.5,
                "drift_detected": drift_detected,
                "action": action,
            }
            self.ledger.log_drift_event(
                metric=metric,
                drift_type="data_drift_zscore",
                score=z_score,
                threshold=2.5,
                action_taken=action,
                details=f"Live={curr_val:.2f}, TrainMean={hist_mean:.2f}, TrainStd={hist_std:.2f}",
            )

        # 2. Model Drift checks (recent forecast residual vs validation RMSE)
        forecast_df = self.ledger.get_forecast_ledger()
        feat_df = self.fs_manager.get_feature_group("weather_airquality_features", version=1)
        if not forecast_df.empty and not feat_df.empty:
            feat_df["timestamp_str"] = pd.to_datetime(feat_df["timestamp"], format="ISO8601").dt.floor("h").astype(str)
            forecast_df["target_str"] = pd.to_datetime(forecast_df["forecast_for_time"], format="ISO8601").dt.floor("h").astype(str)
            for metric in ["aqi", "temperature_c"]:
                val_rmse = eval_summary.get(metric, {}).get("best_rmse", 5.0)
                sub_fc = forecast_df[forecast_df["metric"] == metric]
                merged = pd.merge(sub_fc, feat_df[["timestamp_str", metric]], left_on="target_str", right_on="timestamp_str")
                if len(merged) >= 3:
                    recent_rmse = float(np.sqrt(np.mean((merged["predicted_value"] - merged[metric]) ** 2)))
                    ratio = recent_rmse / max(val_rmse, 1e-4)
                    m_drift = ratio > 1.5
                    action = "TRIGGER_RETRAINING" if m_drift else "NO_ACTION"
                    if m_drift:
                        retrain_needed = True
                    drift_results[f"{metric}_model"] = {
                        "drift_type": "model_drift_rmse_ratio",
                        "metric": metric,
                        "score": round(ratio, 3),
                        "threshold": 1.5,
                        "drift_detected": m_drift,
                        "action": action,
                    }
                    self.ledger.log_drift_event(
                        metric=metric,
                        drift_type="model_drift_rmse_ratio",
                        score=ratio,
                        threshold=1.5,
                        action_taken=action,
                        details=f"RecentRMSE={recent_rmse:.2f}, ValRMSE={val_rmse:.2f}",
                    )

        state["drift_status"] = drift_results
        state["retrain_triggered"] = retrain_needed
        state["status"] = "COMPLETED"
        return state

    def run(self, city: str, current_features: Dict[str, Any]) -> AgentWeatherState:
        """Executes the LangGraph StateGraph and persists the latest shared state."""
        initial_state: AgentWeatherState = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(),
            "city": city,
            "current_features": current_features,
            "forecast_24h": {},
            "forecast_summary": {},
            "alerts": [],
            "weather_report": "",
            "drift_status": {},
            "retrain_triggered": False,
            "status": "INITIALIZED",
        }

        if self.graph is not None:
            final_state = self.graph.invoke(initial_state)
        else:
            s1 = self.forecast_agent_node(initial_state)
            s2 = self.alert_agent_node(s1)
            s3 = self.weather_report_agent_node(s2)
            final_state = self.drift_agent_node(s3)

        self.ledger.save_latest_state(final_state)
        return final_state
