import os
import pytest
import pandas as pd
import numpy as np

from src.config import TARGET_METRICS
from src.data_pipeline.feature_pipeline import FeaturePipeline
from src.models.train_evaluate import ModelEvaluationMetrics, ModelTrainer
from src.agents.langgraph_ensemble import AgentWeatherGraph


def test_feature_pipeline_generation():
    pipeline = FeaturePipeline()
    raw_df = pipeline.create_synthetic_historical_dataset(days=5)
    assert not raw_df.empty
    assert len(raw_df) > 100

    # Test fusion & alignment
    fused_df = pipeline.fuse_and_align([raw_df])
    assert not fused_df.empty

    # Test imputation
    clean_df = pipeline.impute_missing(fused_df)
    assert clean_df[TARGET_METRICS].isnull().sum().sum() == 0

    # Test feature computation
    features_df = pipeline.compute_features(clean_df)
    assert "sin_hour" in features_df.columns
    assert "cos_hour" in features_df.columns
    assert f"{TARGET_METRICS[0]}_lag_24h" in features_df.columns
    assert f"target_24h_{TARGET_METRICS[0]}" in features_df.columns


def test_model_evaluation_metrics():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([11.0, 19.0, 31.0, 39.0])
    res = ModelEvaluationMetrics.evaluate(y_true, y_pred)
    assert res["rmse"] == 1.0
    assert res["mae"] == 1.0
    assert res["r2"] > 0.95


def test_alert_agent_hazard_rules():
    graph = AgentWeatherGraph()
    state = {
        "timestamp": "2026-12-12T10:00:00",
        "city": "TestCity",
        "current_features": {},
        "forecast_24h": {},
        "forecast_summary": {
            "aqi": {"min": 80, "mean": 140, "max": 210},
            "temperature_c": {"min": 22, "mean": 31, "max": 39},
            "uv_index": {"min": 0, "mean": 4, "max": 9},
            "precipitation_mm": {"min": 0, "mean": 2, "max": 18},
            "rain_probability_pct": {"min": 10, "mean": 50, "max": 85},
            "humidity_pct": {"min": 40, "mean": 65, "max": 85},
            "wind_speed_kmh": {"min": 10, "mean": 30, "max": 60},
            "wind_direction_deg": {"min": 0, "mean": 180, "max": 350},
        },
        "alerts": [],
        "weather_report": "",
        "drift_status": {},
        "retrain_triggered": False,
        "status": "INITIALIZED",
    }
    out = graph.alert_agent_node(state)
    metrics_alerted = {a["metric"] for a in out["alerts"]}
    assert "aqi" in metrics_alerted
    assert "temperature_c" in metrics_alerted
    assert "uv_index" in metrics_alerted
    assert "precipitation_mm" in metrics_alerted
    assert "wind_speed_kmh" in metrics_alerted


def test_agent_graph_execution():
    graph = AgentWeatherGraph()
    mock_features = {m: 25.0 for m in TARGET_METRICS}
    state = graph.run(city="TestCity", current_features=mock_features)
    assert state["status"] == "COMPLETED"
    assert "forecast_24h" in state
    assert len(state["forecast_24h"]) == len(TARGET_METRICS)
    assert "weather_report" in state
    assert len(state["weather_report"]) > 0
    assert "drift_status" in state
