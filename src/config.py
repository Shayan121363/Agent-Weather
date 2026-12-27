import os
from dataclasses import dataclass
from typing import List, Dict, Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Target metrics defined in user requirements:
# 1. AQI
# 2. Temperature (°C)
# 3. Precipitation (mm and rain probability)
# 4. Humidity (%)
# 5. UV Index
# 6. Wind (speed and direction)

TARGET_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg"
]

METRIC_UNITS = {
    "aqi": "AQI",
    "temperature_c": "°C",
    "precipitation_mm": "mm",
    "rain_probability_pct": "%",
    "humidity_pct": "%",
    "uv_index": "Index (0-12+)",
    "wind_speed_kmh": "km/h",
    "wind_direction_deg": "°"
}

# Alert hazard thresholds for general public, sensitive groups, outdoor workers
HAZARD_THRESHOLDS = {
    "aqi": {
        "sensitive": 100,     # Unhealthy for Sensitive Groups (101-150)
        "general": 150,       # Unhealthy for General Public (151-200)
        "outdoor_workers": 200 # Very Unhealthy / Hazardous (200+)
    },
    "temperature_c": {
        "heat_sensitive": 32.0,
        "heat_general": 36.0,
        "heat_outdoor_workers": 38.0,
        "cold_general": 0.0,
        "cold_severe": -10.0
    },
    "uv_index": {
        "moderate": 3.0,
        "high": 6.0,
        "very_high_outdoor": 8.0,
        "extreme": 11.0
    },
    "wind_speed_kmh": {
        "high_wind_general": 40.0,
        "gale_outdoor_workers": 55.0
    },
    "precipitation_mm": {
        "heavy_rain": 15.0, # mm/hr
        "flash_flood_risk": 35.0
    },
    "humidity_pct": {
        "high_heat_risk": 80.0
    }
}

DEFAULT_CITY = os.getenv("TARGET_CITY", "London")
DEFAULT_LAT = float(os.getenv("TARGET_LAT", "51.5074"))
DEFAULT_LON = float(os.getenv("TARGET_LON", "-0.1278"))

# API credentials
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_API_KEY = os.getenv("AQICN_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME", "agentweather")

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models_registry")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Forecast horizons
FORECAST_HORIZON_HOURS = 24
LAG_HOURS = [1, 2, 3, 6, 12, 24]
ROLLING_WINDOWS = [3, 6, 12, 24]

