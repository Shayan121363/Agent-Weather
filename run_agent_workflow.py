import os
import sys
import logging
from src.hopsworks_client import FeatureStoreManager
from src.agents.langgraph_ensemble import AgentWeatherGraph
from src.config import DEFAULT_CITY, TARGET_METRICS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("agent_orchestration")

def run_agent_workflow():
    logger.info(">>> Launching AgentWeather Multi-Agent Reasoning Graph...")
    fs_manager = FeatureStoreManager()
    
    # Get latest features
    df = fs_manager.get_feature_group("weather_airquality_features", version=1)
    if df.empty:
        logger.info("Features not found, generating...")
        from run_feature_pipeline import run_hourly_ingestion
        df = run_hourly_ingestion()

    latest_row = df.iloc[-1].to_dict()
    current_features = {m: latest_row.get(m, 20.0) for m in TARGET_METRICS}

    graph = AgentWeatherGraph()
    state = graph.run(city=DEFAULT_CITY, current_features=current_features)

    logger.info("Agent State Execution Complete!")
    logger.info(f"Generated Alerts: {len(state['alerts'])}")
    logger.info(f"Retrain Triggered: {state['retrain_triggered']}")

    if state.get("retrain_triggered"):
        logger.warning("Drift threshold exceeded! Triggering automated retraining pipeline...")
        from run_training_pipeline import run_training_pipeline
        run_training_pipeline()

    return state

if __name__ == "__main__":
    run_agent_workflow()

