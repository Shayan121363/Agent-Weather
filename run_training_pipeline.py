import os
import sys
import logging
from src.config import DEFAULT_CITY
from src.hopsworks_client import FeatureStoreManager
from src.models.train_evaluate import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("training_pipeline")

def run_training_pipeline(city: str = DEFAULT_CITY, fast_mode: bool = False):
    logger.info(f">>> Starting AgentWeather Model Training & Evaluation Pipeline for {city}...")
    fs_manager = FeatureStoreManager()

    # 1. Fetch feature dataset
    df = fs_manager.get_feature_group("weather_airquality_features", version=1)
    if df.empty:
        logger.warning("Feature group empty. Running feature pipeline first...")
        from run_feature_pipeline import run_hourly_ingestion
        df = run_hourly_ingestion(city=city)

    # 2. Train and evaluate models
    trainer = ModelTrainer(df, city=city)
    results = trainer.train_and_evaluate_all_metrics(fast_mode=fast_mode)

    logger.info(">>> Model training pipeline completed successfully!")
    return results

if __name__ == "__main__":
    run_training_pipeline()

