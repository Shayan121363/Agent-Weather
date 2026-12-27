import os
import sys
import datetime
import pandas as pd
import logging
from concurrent.futures import ThreadPoolExecutor

from src.data_pipeline.feature_pipeline import DataCollector, FeaturePipeline
from src.hopsworks_client import FeatureStoreManager
from src.config import DEFAULT_CITY, DEFAULT_LAT, DEFAULT_LON

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hourly_pipeline")

def run_hourly_ingestion(days_backfill: int = 40, city: str = DEFAULT_CITY):
    logger.info(f">>> Starting AgentWeather Hourly Feature Pipeline for {city}...")
    collector = DataCollector(city=city)
    pipeline = FeaturePipeline()
    fs_manager = FeatureStoreManager()

    today = datetime.date.today()
    start_date = (today - datetime.timedelta(days=days_backfill)).isoformat()
    end_date = today.isoformat()

    logger.info(f"Fetching / updating continuous series for {city} ({collector.lat}, {collector.lon}) from {start_date} to {end_date}...")

    # Fetch OpenWeather, AQICN, and Open-Meteo in parallel
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_ow = pool.submit(collector.fetch_openweather_current)
        f_aq = pool.submit(collector.fetch_aqicn_current)
        f_om = pool.submit(collector.fetch_openmeteo_hourly, start_date, end_date, days_backfill)
        live_openweather = f_ow.result()
        live_aqicn = f_aq.result()
        hist_df = f_om.result()

    live_df_list = []
    if live_openweather:
        live_df_list.append(pd.DataFrame([live_openweather]))
    if live_aqicn:
        live_df_list.append(pd.DataFrame([live_aqicn]))

    if hist_df.empty:
        logger.info(f"Using city-specific meteorological backfill generator for {city}...")
        hist_df = pipeline.create_synthetic_historical_dataset(days=days_backfill, city=city, lat=collector.lat)

    # Combine historical and live observations
    all_sources = [hist_df] + live_df_list
    fused_df = pipeline.fuse_and_align(all_sources)

    # 3. Impute missing values
    clean_df = pipeline.impute_missing(fused_df)

    # 4. Compute temporal cyclics, lag, and rolling features
    features_df = pipeline.compute_features(clean_df)

    # 5. Save to Hopsworks Feature Store & local storage
    fs_manager.save_feature_group(
        features_df,
        name="weather_airquality_features",
        version=1,
        description="Hourly time-aligned weather and pollutant features with 24h targets",
        primary_key=["timestamp"]
    )
    logger.info(f"Feature pipeline completed successfully! Output shape: {features_df.shape}")
    return features_df

if __name__ == "__main__":
    run_hourly_ingestion()

