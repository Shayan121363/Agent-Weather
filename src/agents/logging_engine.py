"""
Auditing and Logging Engine for AgentWeather.
Maintains persistent ledgers:
1. Forecast Ledger: Every model forecast, timestamp, horizon, metric, and predicted value.
2. Agent Call Log: Prompt, response, latency, model used, timestamp, status.
3. Agent Failure Log: Records any failed LLM calls, exceptions, and fallback triggers.
4. Drift Log: Live vs baseline KS-statistic / PSI, metric, score, threshold, action taken.

All ledgers support persistence to local Parquet/JSON and syncing to Hopsworks Feature Store.
"""

import os
import json
import time
import uuid
import datetime
import pandas as pd
from typing import Dict, Any, List, Optional
import logging

from src.config import LOGS_DIR, DATA_PROCESSED_DIR
from src.hopsworks_client import FeatureStoreManager

logger = logging.getLogger("agentweather.logging")
logging.basicConfig(level=logging.INFO)

class LedgerManager:
    def __init__(self):
        os.makedirs(LOGS_DIR, exist_ok=True)
        self.fs_manager = FeatureStoreManager()
        self.forecast_ledger_file = os.path.join(LOGS_DIR, "forecast_ledger.parquet")
        self.agent_calls_file = os.path.join(LOGS_DIR, "agent_calls.jsonl")
        self.agent_failures_file = os.path.join(LOGS_DIR, "agent_failures.jsonl")
        self.drift_log_file = os.path.join(LOGS_DIR, "drift_ledger.parquet")
        self.latest_state_file = os.path.join(LOGS_DIR, "latest_agent_state.json")

    def _safe_read_parquet(self, path: str) -> pd.DataFrame:
        if os.path.exists(path):
            try:
                return pd.read_parquet(path)
            except Exception as e:
                logger.warning(f"Could not read parquet '{path}' ({e}); resetting local cache.")
        return pd.DataFrame()

    def _safe_write_parquet(self, df: pd.DataFrame, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    # 1. Forecast Ledger
    def log_forecasts(self, forecast_records: List[Dict[str, Any]]):
        """
        Logs generated forecasts.
        Each record: {timestamp, forecast_for_time, metric, predicted_value, model_name, confidence_interval}
        """
        new_df = pd.DataFrame(forecast_records)
        existing_df = self._safe_read_parquet(self.forecast_ledger_file)
        if not existing_df.empty:
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["timestamp", "forecast_for_time", "metric"])
        else:
            combined = new_df
        
        self._safe_write_parquet(combined, self.forecast_ledger_file)
        logger.info(f"Logged {len(forecast_records)} forecast records to Forecast Ledger.")
        
        # Sync to Hopsworks
        self.fs_manager.save_feature_group(
            combined,
            name="forecast_ledger",
            version=1,
            description="Historical forecast ledger for AgentWeather predictions",
            primary_key=["timestamp", "forecast_for_time", "metric"]
        )

    def get_forecast_ledger(self) -> pd.DataFrame:
        return self._safe_read_parquet(self.forecast_ledger_file)

    # 2. Agent Call Log
    def log_agent_call(self, agent_name: str, prompt: str, response: str, latency_ms: float, status: str = "SUCCESS", model: str = "Groq-Llama3/Fallback", error_msg: Optional[str] = None):
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(),
            "agent_name": agent_name,
            "model": model,
            "prompt_length": len(prompt),
            "response_length": len(response) if response else 0,
            "latency_ms": round(latency_ms, 2),
            "status": status,
            "error_msg": error_msg or "",
            "prompt_snippet": prompt[:160] + "..." if len(prompt) > 160 else prompt,
            "response_snippet": response[:200] + "..." if response and len(response) > 200 else (response or "")
        }
        with open(self.agent_calls_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        calls_df = pd.DataFrame(self.get_agent_calls(limit=500))
        if not calls_df.empty:
            self.fs_manager.save_feature_group(
                calls_df,
                name="agent_calls",
                version=1,
                description="AgentWeather LLM call audit log",
                primary_key=["timestamp", "agent_name"]
            )

        if status == "FAILED":
            with open(self.agent_failures_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            failures_df = pd.DataFrame(self.get_agent_failures())
            if not failures_df.empty:
                self.fs_manager.save_feature_group(
                    failures_df,
                    name="agent_failures",
                    version=1,
                    description="AgentWeather failed LLM call log",
                    primary_key=["timestamp", "agent_name"]
                )

    def get_agent_calls(self, limit: int = 100) -> List[Dict[str, Any]]:
        calls = []
        if os.path.exists(self.agent_calls_file):
            with open(self.agent_calls_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        calls.append(json.loads(line))
        return calls[-limit:]

    def get_agent_failures(self) -> List[Dict[str, Any]]:
        failures = []
        if os.path.exists(self.agent_failures_file):
            with open(self.agent_failures_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        failures.append(json.loads(line))
        return failures

    # 3. Drift Log
    def log_drift_event(self, metric: str, drift_type: str, score: float, threshold: float, action_taken: str, details: str = ""):
        entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(),
            "metric": metric,
            "drift_type": drift_type,
            "score": round(score, 4),
            "threshold": threshold,
            "drift_detected": bool(score > threshold),
            "action_taken": action_taken,
            "details": details
        }
        new_df = pd.DataFrame([entry])
        existing_df = self._safe_read_parquet(self.drift_log_file)
        if not existing_df.empty:
            combined = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined = new_df
        self._safe_write_parquet(combined, self.drift_log_file)
        logger.info(f"Drift event logged: {metric} ({drift_type}) score={score:.4f} > th={threshold} => {action_taken}")

        # Sync to Hopsworks
        self.fs_manager.save_feature_group(
            combined,
            name="drift_ledger",
            version=1,
            description="AgentWeather Data and Model Drift monitoring events",
            primary_key=["timestamp", "metric", "drift_type"]
        )

    def get_drift_events(self) -> pd.DataFrame:
        return self._safe_read_parquet(self.drift_log_file)

    # 4. Latest Shared Agent State (for Dashboard & Cross-Run Context)
    def save_latest_state(self, state: Dict[str, Any]):
        serializable = {
            "timestamp": state.get("timestamp"),
            "city": state.get("city"),
            "forecast_summary": state.get("forecast_summary", {}),
            "alerts": state.get("alerts", []),
            "weather_report": state.get("weather_report", ""),
            "drift_status": state.get("drift_status", {}),
            "retrain_triggered": state.get("retrain_triggered", False),
            "status": state.get("status", "COMPLETED"),
        }
        with open(self.latest_state_file, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)

    def get_latest_state(self) -> Dict[str, Any]:
        if os.path.exists(self.latest_state_file):
            with open(self.latest_state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

