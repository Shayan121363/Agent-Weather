"""
Model Training & Evaluation Pipeline for AgentWeather.
Trains and compares three model families:
1. Baseline: Naive 24-hour persistence baseline (value from 24 hours ago).
2. Statistical: SARIMAX / AutoRegressive / Exponential Smoothing.
3. Classical ML: Ridge Regression & Random Forest Regressor.
4. Deep Learning: Recurrent LSTM / GRU neural network (PyTorch / Scikit-learn fallback).

Calculates RMSE, MAE, R² against the naive baseline, performs time-based train/validation split,
and registers the winning model to the Model Registry.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
import logging

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.config import TARGET_METRICS, MODELS_DIR, FORECAST_HORIZON_HOURS, DEFAULT_CITY
from src.hopsworks_client import ModelRegistryManager

logger = logging.getLogger("agentweather.training")
logging.basicConfig(level=logging.INFO)


if TORCH_AVAILABLE:
    class _LSTMNet(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int, layers: int):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hid_dim, num_layers=layers, batch_first=True)
            self.head = nn.Sequential(
                nn.ReLU(),
                nn.Linear(hid_dim, 1),
            )

        def forward(self, x):
            # x: (batch, seq_len=1, features)
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)


class PyTorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch LSTM regressor for tabular/lagged time-series features."""

    def __init__(self, hidden_size: int = 48, num_layers: int = 1, epochs: int = 40, batch_size: int = 64, lr: float = 1e-3, random_state: int = 42):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.input_size_ = None
        self.model_ = None

    def _build_net(self, input_size: int):
        return _LSTMNet(input_size, self.hidden_size, self.num_layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.input_size_ = X_arr.shape[1]
        self.model_ = self._build_net(self.input_size_)

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_arr).unsqueeze(1),
            torch.from_numpy(y_arr),
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = self.model_(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("PyTorchLSTMRegressor must be fitted before calling predict.")
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            xb = torch.from_numpy(X_arr).unsqueeze(1)
            preds = self.model_(xb).cpu().numpy()
        return preds

class ModelEvaluationMetrics:
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculates RMSE, MAE, and R2 score."""
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        yt, yp = y_true[mask], y_pred[mask]
        if len(yt) < 2:
            return {"rmse": 999.0, "mae": 999.0, "r2": 0.0}
        
        rmse = float(root_mean_squared_error(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        r2 = float(r2_score(yt, yp))
        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4)
        }


class ModelTrainer:
    def __init__(self, data_df: pd.DataFrame, city: str = DEFAULT_CITY):
        self.df = data_df.copy()
        self.city = city
        self.registry = ModelRegistryManager()
        self.trained_models = {}
        self.evaluation_results = {}

    def prepare_train_val_split(self, val_days: int = 7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Time-based chronological train/validation split.
        Uses the last `val_days` for validation (respecting temporal causality).
        """
        df_sorted = self.df.sort_values("timestamp").reset_index(drop=True)
        # Drop rows where target is NaN (e.g. the last 24 hours of data which are reserved for forecasting)
        labeled_df = df_sorted.dropna(subset=[f"target_24h_{TARGET_METRICS[0]}"]).copy()

        cutoff_time = labeled_df["timestamp"].max() - pd.Timedelta(days=val_days)
        train_df = labeled_df[labeled_df["timestamp"] <= cutoff_time].copy()
        val_df = labeled_df[labeled_df["timestamp"] > cutoff_time].copy()
        if train_df.empty or val_df.empty:
            split_idx = max(1, int(len(labeled_df) * 0.8))
            train_df = labeled_df.iloc[:split_idx].copy()
            val_df = labeled_df.iloc[split_idx:].copy()

        logger.info(f"Chronological Split: Train={len(train_df)} rows, Val={len(val_df)} rows (Cutoff: {cutoff_time})")
        return train_df, val_df

    def train_and_evaluate_all_metrics(self, fast_mode: bool = False) -> Dict[str, Any]:
        """
        Iterates over all 6 core metrics (AQI, Temp, Precip, Rain Prob, Humidity, UV, Wind Speed/Dir),
        trains Baseline, Classical ML (Random Forest/Ridge), Statistical (SARIMAX), and Neural (LSTM),
        and stores model comparison metrics and best model artifacts.
        """
        train_df, val_df = self.prepare_train_val_split(val_days=7)
        results = {}

        # Feature selection columns (numeric only, excluding targets)
        feature_cols = [
            c for c in train_df.select_dtypes(include=[np.number]).columns
            if not c.startswith("target_24h_")
        ]

        X_train = train_df[feature_cols].fillna(0.0)
        X_val = val_df[feature_cols].fillna(0.0)

        os.makedirs(MODELS_DIR, exist_ok=True)
        # Save training distribution stats for Drift Agent
        train_stats = {}
        for col in TARGET_METRICS:
            if col in train_df.columns:
                s = train_df[col].dropna()
                train_stats[col] = {
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(max(s.std(), 1e-4)), 4),
                    "q25": round(float(s.quantile(0.25)), 4),
                    "q75": round(float(s.quantile(0.75)), 4),
                }
        with open(os.path.join(MODELS_DIR, "training_feature_stats.json"), "w") as f:
            json.dump(train_stats, f, indent=2)

        for metric in TARGET_METRICS:
            target_col = f"target_24h_{metric}"
            y_train = train_df[target_col].values
            y_val = val_df[target_col].values

            metric_results = {}

            # 1. Naive 24h Baseline: Predict value from 24 hours ago (i.e. the current observation)
            naive_pred = val_df[metric].values
            metric_results["baseline_naive"] = {
                "family": "Baseline",
                "metrics": ModelEvaluationMetrics.evaluate(y_val, naive_pred)
            }

            # 2. Classical ML: Random Forest
            rf_n = 10 if fast_mode else 60
            rf_depth = 5 if fast_mode else 10
            rf_model = RandomForestRegressor(n_estimators=rf_n, max_depth=rf_depth, random_state=42, n_jobs=-1)
            rf_model.fit(X_train, y_train)
            rf_pred = rf_model.predict(X_val)
            metric_results["random_forest"] = {
                "family": "Classical ML",
                "metrics": ModelEvaluationMetrics.evaluate(y_val, rf_pred),
                "model_obj": rf_model
            }

            # 3. Classical ML: Ridge (with StandardScaler)
            ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            ridge_model.fit(X_train, y_train)
            ridge_pred = ridge_model.predict(X_val)
            metric_results["ridge"] = {
                "family": "Classical ML",
                "metrics": ModelEvaluationMetrics.evaluate(y_val, ridge_pred),
                "model_obj": ridge_model
            }

            # 4. Statistical: SARIMAX / AR (skipped in fast interactive UI mode)
            if not fast_mode:
                try:
                    # Fit SARIMAX on recent series segment for computational speed and stability
                    recent_train_series = train_df[metric].values[-168:] # past week
                    sarima_model = SARIMAX(recent_train_series, order=(1, 1, 1), seasonal_order=(1, 0, 0, 24), enforce_stationarity=False, enforce_invertibility=False)
                    sarima_res = sarima_model.fit(disp=False, maxiter=25)
                    # Multi-step out-of-sample forecast for validation
                    sarima_forecast = sarima_res.forecast(steps=len(y_val))
                    metric_results["sarimax"] = {
                        "family": "Statistical",
                        "metrics": ModelEvaluationMetrics.evaluate(y_val, sarima_forecast),
                        "model_obj": sarima_res
                    }
                except Exception as e:
                    logger.warning(f"SARIMAX fitting warning for {metric}: {e}")
                    # Fallback to rolling diurnal statistical projection
                    stat_pred = val_df[f"{metric}_roll_mean_24h"].values
                    metric_results["sarimax"] = {
                        "family": "Statistical",
                        "metrics": ModelEvaluationMetrics.evaluate(y_val, stat_pred),
                        "model_obj": None
                    }

            # 5. Deep Learning: PyTorch LSTM (skipped in fast interactive UI mode)
            if not fast_mode:
                try:
                    if TORCH_AVAILABLE:
                        dl_model = make_pipeline(
                            StandardScaler(),
                            PyTorchLSTMRegressor(
                                hidden_size=48,
                                num_layers=1,
                                epochs=40,
                                batch_size=64,
                                lr=1e-3,
                                random_state=42,
                            )
                        )
                    else:
                        dl_model = make_pipeline(
                            StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', max_iter=300, early_stopping=True, random_state=42)
                        )
                    dl_model.fit(X_train, y_train)
                    dl_pred = dl_model.predict(X_val)
                    metric_results["lstm_deep_learning"] = {
                        "family": "Deep Learning",
                        "metrics": ModelEvaluationMetrics.evaluate(y_val, dl_pred),
                        "model_obj": dl_model
                    }
                except Exception as e:
                    logger.warning(f"DL model training warning for {metric}: {e}")

            # Identify winning model by lowest RMSE (preferring feature-conditioned models for multi-city inference)
            best_model_name = None
            best_rmse = float("inf")

            for m_name, m_info in metric_results.items():
                if m_name in ("baseline_naive", "sarimax"):
                    continue
                rmse = m_info["metrics"]["rmse"]
                if rmse < best_rmse and m_info.get("model_obj") is not None:
                    best_rmse = rmse
                    best_model_name = m_name

            if best_model_name is None:
                best_model_name = "random_forest"
                best_rmse = metric_results["random_forest"]["metrics"]["rmse"]

            # Compare against naive baseline
            baseline_rmse = metric_results["baseline_naive"]["metrics"]["rmse"]
            improvement_pct = round(((baseline_rmse - best_rmse) / max(baseline_rmse, 1e-4)) * 100, 2)

            # Model Registry Gate: Replace current model only if new model scores better on validation
            model_filename = f"best_model_{metric}.joblib"
            model_path = os.path.join(MODELS_DIR, model_filename)
            replaced_existing = True
            if os.path.exists(model_path):
                try:
                    prev_artifact = joblib.load(model_path)
                    prev_city = prev_artifact.get("city", "")
                    prev_rmse = prev_artifact.get("val_metrics", {}).get("rmse", float("inf"))
                    if prev_city.lower() == self.city.lower() and best_rmse >= prev_rmse:
                        replaced_existing = False
                        logger.info(f"[{metric}] Keeping existing model for {self.city} (prev RMSE={prev_rmse:.4f} <= new RMSE={best_rmse:.4f})")
                except Exception:
                    pass

            if replaced_existing:
                best_model_obj = metric_results[best_model_name].get("model_obj", rf_model)
                joblib.dump({
                    "model": best_model_obj,
                    "model_name": best_model_name,
                    "metric": metric,
                    "city": self.city,
                    "feature_cols": feature_cols,
                    "val_metrics": metric_results[best_model_name]["metrics"],
                    "baseline_metrics": metric_results["baseline_naive"]["metrics"],
                    "improvement_vs_baseline_pct": improvement_pct
                }, model_path)
                self.registry.register_model(
                    model_artifact_path=model_path,
                    model_name=f"agentweather_{metric}",
                    metrics=metric_results[best_model_name]["metrics"],
                    description=f"Best 24h forecast model for {metric} ({best_model_name})"
                )

            results[metric] = {
                "models": {k: {"family": v["family"], "metrics": v["metrics"]} for k, v in metric_results.items()},
                "best_model": best_model_name,
                "best_rmse": best_rmse,
                "baseline_rmse": baseline_rmse,
                "improvement_pct": improvement_pct,
                "replaced_registry_model": replaced_existing,
                "artifact_path": model_path
            }

            logger.info(f"Metric [{metric.upper()}] Best Model: {best_model_name} (RMSE={best_rmse:.3f} vs Baseline={baseline_rmse:.3f}, +{improvement_pct}%)")

        self.evaluation_results = results
        # Save summary report
        eval_path = os.path.join(MODELS_DIR, "model_evaluation_summary.json")
        with open(eval_path, "w") as f:
            json.dump(results, f, indent=2)

        return results

