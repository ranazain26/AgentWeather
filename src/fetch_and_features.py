"""Fetch, align, impute, engineer, and persist Lahore weather observations."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import (
    AQICN_API_KEY, AQICN_QUERY, BASE_WEATHER_METRICS, DATA_DIR, LAT,
    LON, OPENWEATHER_API_KEY, TIMEZONE,
)
from .hopsworks_utils import insert_frame

OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPENWEATHER_CURRENT = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST = "https://api.openweathermap.org/data/2.5/forecast"
AQICN_URL = f"https://api.waqi.info/feed/{AQICN_QUERY}/"
logger = logging.getLogger(__name__)


def _http_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected response from {url}")
    return payload


def _open_meteo_hourly() -> pd.DataFrame:
    weather = _http_json(OPEN_METEO_FORECAST, {
        "latitude": LAT, "longitude": LON, "timezone": "UTC",
        "forecast_days": 3,
        "hourly": ",".join([
            "temperature_2m", "relative_humidity_2m", "precipitation",
            "precipitation_probability", "uv_index", "wind_speed_10m",
            "wind_direction_10m",
        ]),
    })
    hourly = weather.get("hourly", {})
    times = pd.to_datetime(hourly.get("time", []), utc=True)
    if len(times) == 0:
        raise ValueError("Open-Meteo returned no hourly weather")
    frame = pd.DataFrame({
        "timestamp_dt": times,
        "temperature": hourly.get("temperature_2m"),
        "humidity": hourly.get("relative_humidity_2m"),
        "precipitation_mm": hourly.get("precipitation"),
        "rain_probability": hourly.get("precipitation_probability"),
        "uv_index": hourly.get("uv_index"),
        "wind_speed": hourly.get("wind_speed_10m"),
        "wind_direction": hourly.get("wind_direction_10m"),
    })
    air = _http_json(OPEN_METEO_AIR, {
        "latitude": LAT, "longitude": LON, "timezone": "UTC",
        "forecast_days": 3, "hourly": "us_aqi",
    }).get("hourly", {})
    air_frame = pd.DataFrame({
        "timestamp_dt": pd.to_datetime(air.get("time", []), utc=True),
        "aqi": air.get("us_aqi", []),
    })
    if air_frame.empty:
        raise ValueError("Open-Meteo air-quality endpoint returned no hourly data")
    return frame.merge(air_frame, on="timestamp_dt", how="left")


def _openweather_hourly() -> pd.DataFrame:
    if not OPENWEATHER_API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY is not configured")
    current = _http_json(OPENWEATHER_CURRENT, {
        "lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY, "units": "metric",
    })
    payload = _http_json(OPENWEATHER_FORECAST, {
        "lat": LAT, "lon": LON, "appid": OPENWEATHER_API_KEY, "units": "metric",
    })
    rows = []
    for entry in payload.get("list", []):
        rows.append({
            "timestamp_dt": pd.to_datetime(entry["dt"], unit="s", utc=True).floor("h"),
            "temperature": entry["main"].get("temp"),
            "humidity": entry["main"].get("humidity"),
            "precipitation_mm": float(entry.get("rain", {}).get("3h", 0.0)) / 3,
            "rain_probability": float(entry.get("pop", 0)) * 100,
            "uv_index": np.nan,
            "wind_speed": float(entry.get("wind", {}).get("speed", 0)) * 3.6,
            "wind_direction": entry.get("wind", {}).get("deg"),
            "aqi": np.nan,
        })
    current_wind = current.get("wind", {})
    current_main = current.get("main", {})
    rows.append({
        "timestamp_dt": pd.to_datetime(current["dt"], unit="s", utc=True).floor("h"),
        "temperature": current_main.get("temp"),
        "humidity": current_main.get("humidity"),
        "precipitation_mm": float(current.get("rain", {}).get("1h", 0.0)),
        "rain_probability": 0.0,
        "uv_index": np.nan,
        "wind_speed": float(current_wind.get("speed", 0)) * 3.6,
        "wind_direction": current_wind.get("deg"),
        "aqi": np.nan,
    })
    if not rows:
        raise ValueError("OpenWeatherMap returned no forecast entries")
    return pd.DataFrame(rows).groupby("timestamp_dt", as_index=False).mean(numeric_only=True)


def _aqicn_observation() -> tuple[pd.Timestamp, float] | None:
    if not AQICN_API_KEY:
        return None
    payload = _http_json(AQICN_URL, {"token": AQICN_API_KEY})
    if payload.get("status") != "ok":
        raise ValueError("AQICN returned a non-ok status")
    data = payload.get("data", {})
    value = data.get("aqi")
    if value is None or value == "-":
        return None
    time_value = data.get("time", {}).get("iso")
    timestamp = pd.to_datetime(time_value, utc=True) if time_value else pd.Timestamp.now(tz="UTC")
    return timestamp.floor("h"), float(value)


def fetch_live_observations() -> pd.DataFrame:
    """Fuse provider forecasts onto one UTC-hour Open-Meteo time grid."""
    try:
        openweather = _openweather_hourly()
    except (requests.RequestException, RuntimeError, ValueError, KeyError, TypeError) as exc:
        logger.warning("OpenWeatherMap unavailable; using Open-Meteo: %s", exc)
        return _overlay_aqicn(_open_meteo_hourly())

    weather = _open_meteo_hourly()
    openweather = openweather[
        (openweather["timestamp_dt"] >= weather["timestamp_dt"].min()) &
        (openweather["timestamp_dt"] <= weather["timestamp_dt"].max())
    ]
    shared = weather.merge(
        openweather.drop(columns=["aqi", "uv_index"]),
        on="timestamp_dt",
        how="left",
        suffixes=("_openmeteo", "_openweather"),
    )
    for metric in (
        "temperature", "humidity", "precipitation_mm", "rain_probability",
        "wind_speed", "wind_direction",
    ):
        weather_value = shared.pop(f"{metric}_openweather")
        meteo_value = shared.pop(f"{metric}_openmeteo")
        shared[metric] = weather_value.combine_first(meteo_value)
    weather = _overlay_aqicn(shared)
    required = [
        "aqi", "temperature", "precipitation_mm", "rain_probability",
        "humidity", "uv_index", "wind_speed", "wind_direction",
    ]
    if weather[required].isna().any().any():
        raise ValueError("Weather provider fusion left missing observations after hourly alignment.")
    return weather


def _overlay_aqicn(weather: pd.DataFrame) -> pd.DataFrame:
    try:
        observation = _aqicn_observation()
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        logger.warning("AQICN unavailable; using Open-Meteo air quality: %s", exc)
        return weather
    if observation is None:
        return weather
    timestamp, value = observation
    matching = weather["timestamp_dt"] == timestamp
    if matching.any():
        weather.loc[matching, "aqi"] = value
    else:
        logger.warning("AQICN observation timestamp is outside the weather forecast horizon.")
    return weather


def _impute_short_gaps(series: pd.Series, timestamps: pd.Series) -> tuple[pd.Series, pd.Series]:
    values = series.astype(float).copy()
    imputed = values.isna()
    missing = values.isna().to_numpy()
    index = 0
    while index < len(missing):
        if not missing[index]:
            index += 1
            continue
        end = index
        while end < len(missing) and missing[end]:
            end += 1
        if end - index <= 3 and index > 0 and end < len(missing):
            left, right = values.iloc[index - 1], values.iloc[end]
            for position in range(index, end):
                fraction = (timestamps.iloc[position] - timestamps.iloc[index - 1]).total_seconds() / (
                    timestamps.iloc[end] - timestamps.iloc[index - 1]
                ).total_seconds()
                values.iloc[position] = left + fraction * (right - left)
        index = end
    values = values.ffill(limit=12)
    hourly_medians = pd.DataFrame({"value": values, "hour": timestamps.dt.hour}).groupby("hour")["value"].median()
    missing_after_fill = values.isna()
    if missing_after_fill.any():
        values.loc[missing_after_fill] = timestamps.loc[missing_after_fill].dt.hour.map(hourly_medians)
    if values.isna().any():
        values = values.fillna(series.median())
    if values.isna().any():
        raise ValueError("Hourly feature contains only missing values and cannot be imputed.")
    return values, imputed


def engineer_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Normalize timestamps and produce the shared historical/live feature schema."""
    frame = observations.copy()
    if "timestamp_dt" not in frame:
        if "timestamp" in frame:
            frame["timestamp_dt"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
        else:
            frame["timestamp_dt"] = pd.to_datetime(frame["time"], utc=True)
    frame["timestamp_dt"] = pd.to_datetime(frame["timestamp_dt"], utc=True).dt.floor("h")
    frame = frame.sort_values("timestamp_dt").drop_duplicates("timestamp_dt", keep="last")
    if "wind_direction" not in frame:
        frame["wind_direction"] = np.nan
    for metric in BASE_WEATHER_METRICS:
        if metric not in frame:
            frame[metric] = np.nan
    wind_direction = pd.to_numeric(frame["wind_direction"], errors="coerce").round()
    frame["wind_direction"] = wind_direction.astype("Int64")
    wind_rad = np.deg2rad(wind_direction.to_numpy(dtype=float, na_value=np.nan))
    speed = pd.to_numeric(frame["wind_speed"], errors="coerce")
    frame["wind_u"] = -speed * np.sin(wind_rad)
    frame["wind_v"] = -speed * np.cos(wind_rad)

    flags = pd.to_numeric(
        frame.get("source_imputed_flag", pd.Series(0, index=frame.index)),
        errors="coerce",
    ).fillna(0).gt(0)
    frame["source_imputed_flag"] = flags.astype(int)
    for metric in BASE_WEATHER_METRICS:
        frame[metric], was_imputed = _impute_short_gaps(
            pd.to_numeric(frame[metric], errors="coerce"), frame["timestamp_dt"],
        )
        flags |= was_imputed
    frame["imputed_flag"] = flags.astype(int)
    local_time = frame["timestamp_dt"].dt.tz_convert(TIMEZONE)
    frame["hour_sin"] = np.sin(2 * np.pi * local_time.dt.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * local_time.dt.hour / 24)
    frame["month_sin"] = np.sin(2 * np.pi * (local_time.dt.month - 1) / 12)
    frame["month_cos"] = np.cos(2 * np.pi * (local_time.dt.month - 1) / 12)
    frame["day_of_week"] = local_time.dt.dayofweek
    frame["is_weekend"] = (local_time.dt.dayofweek >= 5).astype(int)
    for metric in BASE_WEATHER_METRICS:
        series = frame[metric]
        frame[f"{metric}_lag_1h"] = series.shift(1)
        frame[f"{metric}_lag_3h"] = series.shift(3)
        frame[f"{metric}_lag_24h"] = series.shift(24)
        frame[f"{metric}_rolling_mean_6h"] = series.rolling(6, min_periods=1).mean()
        frame[f"{metric}_rolling_std_24h"] = series.rolling(24, min_periods=2).std().fillna(0)
        frame[f"{metric}_diff_1h"] = series.diff().fillna(0)
    frame["timestamp"] = (frame["timestamp_dt"].astype("int64") // 10**9).astype("int64")
    frame["timestamp_iso"] = frame["timestamp_dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return frame.drop(columns=["timestamp_dt"])


def fetch_and_upsert() -> pd.DataFrame:
    observations = fetch_live_observations()
    features = engineer_features(observations)
    from .config import TARGET_COLUMNS
    for target in TARGET_COLUMNS:
        if target not in features:
            features[target] = np.nan
    insert_frame(
        features,
        primary_key=["timestamp"],
    )
    local_path = DATA_DIR / "training_features.csv"
    if local_path.exists():
        existing = pd.read_csv(local_path)
        if "timestamp" in existing:
            target_columns = [column for column in existing if column.startswith("target_")]
            if target_columns:
                target_values = existing.drop_duplicates("timestamp", keep="last").set_index("timestamp")
                for column in target_columns:
                    features[column] = features["timestamp"].map(target_values[column])
        combined = pd.concat([existing, features], ignore_index=True, sort=False)
        combined = combined.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    else:
        combined = features.copy()
    combined.tail(90 * 24 + 48).to_csv(local_path, index=False)
    current_epoch = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp())
    completed = combined[combined["timestamp"].astype("int64") <= current_epoch].tail(48)
    (DATA_DIR / "latest_features.json").write_text(
        completed.to_json(orient="records", date_format="iso"), encoding="utf-8",
    )
    return features


if __name__ == "__main__":
    result = fetch_and_upsert()
    print(f"Prepared {len(result)} hourly rows through {datetime.now(timezone.utc).isoformat()}")
