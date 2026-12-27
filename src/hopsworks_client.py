"""
Feature Store and Model Registry Abstraction with Hopsworks Integration
and Resilient High-Performance Local Parquet Fallback.
"""

import os
import json
import logging
import pandas as pd
from typing import Optional, Dict, Any
from src.config import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT_NAME, DATA_PROCESSED_DIR, MODELS_DIR

logger = logging.getLogger("agentweather.hopsworks")
logging.basicConfig(level=logging.INFO)

class FeatureStoreManager:
    """
    Manages reading and writing feature groups to Hopsworks Feature Store.
    Provides automatic fallback to local Parquet/CSV storage if credentials
    are not set or if offline.
    """
    def __init__(self, project_name: str = HOPSWORKS_PROJECT_NAME, api_key: str = HOPSWORKS_API_KEY):
        self.project_name = project_name
        self.api_key = api_key
        self.project = None
        self.fs = None
        self._init_hopsworks()

    def _init_hopsworks(self):
        if self.api_key and self.api_key.strip():
            try:
                import hopsworks
                self.project = hopsworks.login(project=self.project_name, api_key=self.api_key)
                self.fs = self.project.get_feature_store()
                logger.info(f"Connected successfully to Hopsworks Feature Store: {self.project_name}")
            except Exception as e:
                logger.warning(f"Failed to connect to Hopsworks ({e}). Using local feature store storage.")
                self.fs = None
        else:
            logger.info("No HOPSWORKS_API_KEY provided. Operating with local feature store.")

    def save_feature_group(self, df: pd.DataFrame, name: str, version: int = 1, description: str = "", primary_key: list = None) -> bool:
        """
        Saves DataFrame to Hopsworks feature group and local parquet fallback.
        """
        os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
        local_path = os.path.join(DATA_PROCESSED_DIR, f"{name}_v{version}.parquet")
        df.to_parquet(local_path, index=False)
        logger.info(f"Saved feature group '{name}' locally to {local_path} ({len(df)} records)")

        if self.fs is not None:
            try:
                pk = primary_key or ["timestamp"]
                fg = self.fs.get_or_create_feature_group(
                    name=name,
                    version=version,
                    description=description,
                    primary_key=pk,
                    event_time="timestamp"
                )
                fg.insert(df)
                logger.info(f"Inserted {len(df)} rows to Hopsworks feature group '{name}:v{version}'")
                return True
            except Exception as e:
                logger.error(f"Error inserting into Hopsworks: {e}")
                return False
        return True

    def get_feature_group(self, name: str, version: int = 1) -> pd.DataFrame:
        """
        Fetches feature group from Hopsworks or local storage.
        """
        if self.fs is not None:
            try:
                fg = self.fs.get_feature_group(name=name, version=version)
                return fg.read()
            except Exception as e:
                logger.warning(f"Could not read '{name}' from Hopsworks: {e}. Falling back to local.")

        local_path = os.path.join(DATA_PROCESSED_DIR, f"{name}_v{version}.parquet")
        if os.path.exists(local_path):
            try:
                return pd.read_parquet(local_path)
            except Exception as e:
                logger.warning(f"Failed to read local parquet '{local_path}': {e}")
        
        # Also check csv
        local_csv = os.path.join(DATA_PROCESSED_DIR, f"{name}_v{version}.csv")
        if os.path.exists(local_csv):
            return pd.read_csv(local_csv)

        logger.warning(f"Feature group '{name}_v{version}' not found anywhere.")
        return pd.DataFrame()


class ModelRegistryManager:
    """
    Manages saving, versioning, and deploying models to Hopsworks Model Registry
    or local model directory.
    """
    def __init__(self, project_name: str = HOPSWORKS_PROJECT_NAME, api_key: str = HOPSWORKS_API_KEY):
        self.project_name = project_name
        self.api_key = api_key
        self.mr = None
        self._init_hopsworks_mr()

    def _init_hopsworks_mr(self):
        if self.api_key and self.api_key.strip():
            try:
                import hopsworks
                project = hopsworks.login(project=self.project_name, api_key=self.api_key)
                self.mr = project.get_model_registry()
                logger.info("Connected to Hopsworks Model Registry.")
            except Exception as e:
                logger.warning(f"Hopsworks Model Registry unavailable: {e}. Using local model registry.")
                self.mr = None
        else:
            self.mr = None

    def register_model(self, model_artifact_path: str, model_name: str, metrics: Dict[str, float], description: str = ""):
        """
        Registers model artifact with validation metrics.
        """
        os.makedirs(MODELS_DIR, exist_ok=True)
        # Save metadata locally
        metadata_path = os.path.join(MODELS_DIR, f"{model_name}_metadata.json")
        meta = {
            "model_name": model_name,
            "metrics": metrics,
            "description": description,
            "artifact_path": model_artifact_path
        }
        with open(metadata_path, "w") as f:
            json.dump(meta, f, indent=2)

        if self.mr is not None:
            try:
                hw_model = self.mr.python.create_model(
                    name=model_name,
                    metrics=metrics,
                    description=description
                )
                hw_model.save(model_artifact_path)
                logger.info(f"Registered model {model_name} in Hopsworks Model Registry.")
            except Exception as e:
                logger.warning(f"Failed to register in Hopsworks Model Registry: {e}")

