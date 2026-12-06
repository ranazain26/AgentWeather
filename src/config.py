"""Shared configuration for AgentWeather."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

CITY = "Lahore"
COUNTRY = "Pakistan"
LAT = 31.5204
LON = 74.3587
TIMEZONE = "Asia/Karachi"
AQICN_QUERY = "geo:31.5204;74.3587"

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_API_KEY = os.getenv("AQICN_API_KEY", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "")
HOPSWORKS_HOST = (
    os.getenv("HOPSWORKS_HOST") or "eu-west.cloud.hopsworks.ai"
).strip().rstrip("/")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GH_PAT = os.getenv("GH_PAT", "")
GH_REPO = os.getenv("GH_REPO", "")

DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

FEATURE_GROUP_NAME = "weather_features"
FORECAST_GROUP_NAME = "forecast_ledger"
FEATURE_GROUP_VERSION = 1
MODEL_NAME = "agentweather_best_model"

METRICS = (
    "aqi",
    "temperature",
    "precipitation_mm",
    "rain_probability",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
)
BASE_WEATHER_METRICS = (
    "aqi",
    "temperature",
    "precipitation_mm",
    "rain_probability",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_u",
    "wind_v",
)
TARGET_COLUMNS = [
    "target_aqi", "target_temperature", "target_precipitation_mm",
    "target_rain_probability", "target_humidity", "target_uv_index",
    "target_wind_u", "target_wind_v",
]
TIME_FEATURES = [
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "day_of_week", "is_weekend",
]
LAG_FEATURES = [
    f"{metric}_{suffix}"
    for metric in BASE_WEATHER_METRICS
    for suffix in ("lag_1h", "lag_3h", "lag_24h", "rolling_mean_6h",
                   "rolling_std_24h", "diff_1h")
]
FEATURE_COLUMNS = [*BASE_WEATHER_METRICS, "imputed_flag",
                   *TIME_FEATURES, *LAG_FEATURES]
MODEL_PATHS = {
    "24h Naive Baseline": ARTIFACTS_DIR / "naive_baseline.pkl",
    "Random Forest": ARTIFACTS_DIR / "random_forest.pkl",
    "LSTM": ARTIFACTS_DIR / "lstm.pt",
    "SARIMAX": ARTIFACTS_DIR / "sarimax.pkl",
}

HAZARD_THRESHOLDS = {
    "aqi": {"high": 150},
    "temperature": {"high": 40, "low": 4},
    "precipitation_mm": {"high": 10},
    "rain_probability": {"high": 70},
    "humidity": {"high": 85, "low": 20},
    "uv_index": {"high": 8},
    "wind_speed": {"high": 40},
    "wind_direction": {"high": None},
}
