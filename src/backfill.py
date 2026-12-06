"""Backfill 90 days of hourly Lahore history and 24-hour targets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from .config import DATA_DIR, LAT, LON, METRICS, TARGET_COLUMNS
from .fetch_and_features import engineer_features
from .hopsworks_utils import insert_frame, read_frame

MIN_TRAINING_ROWS = 72


def fetch_history(days: int = 90) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=days)
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "timezone": "UTC",
        "hourly": ",".join([
            "temperature_2m", "relative_humidity_2m", "precipitation",
            "precipitation_probability", "uv_index", "wind_speed_10m",
            "wind_direction_10m",
        ]),
    }
    weather_response = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=30)
    weather_response.raise_for_status()
    weather = weather_response.json().get("hourly", {})
    air_response = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": LAT, "longitude": LON,
            "start_date": params["start_date"], "end_date": params["end_date"],
            "timezone": "UTC", "hourly": "us_aqi",
        },
        timeout=30,
    )
    air_response.raise_for_status()
    air = air_response.json().get("hourly", {})
    frame = pd.DataFrame({
        "timestamp_dt": pd.to_datetime(weather.get("time", []), utc=True),
        "temperature": weather.get("temperature_2m"),
        "humidity": weather.get("relative_humidity_2m"),
        "precipitation_mm": weather.get("precipitation"),
        "rain_probability": weather.get("precipitation_probability"),
        "uv_index": weather.get("uv_index"),
        "wind_speed": weather.get("wind_speed_10m"),
        "wind_direction": weather.get("wind_direction_10m"),
    })
    if air.get("time") == weather.get("time"):
        frame["aqi"] = air.get("us_aqi")
    else:
        frame = frame.merge(pd.DataFrame({
            "timestamp_dt": pd.to_datetime(air.get("time", []), utc=True),
            "aqi": air.get("us_aqi", []),
        }), on="timestamp_dt", how="left")
    latest_completed = pd.Timestamp.now(tz="UTC").floor("h")
    frame = frame[
        (frame["timestamp_dt"] >= start) &
        (frame["timestamp_dt"] <= latest_completed)
    ].copy()

    # Open-Meteo archive does not publish these two forecast variables for all
    # historical products. Preserve training coverage using explicit proxies.
    missing_probability = frame["rain_probability"].isna()
    if missing_probability.any():
        frame.loc[missing_probability, "rain_probability"] = (
            frame.loc[missing_probability, "precipitation_mm"].gt(0).astype(float) * 100
        )
    missing_uv = frame["uv_index"].isna()
    if missing_uv.any():
        local_time = frame.loc[missing_uv, "timestamp_dt"].dt.tz_convert("Asia/Karachi")
        day_of_year = local_time.dt.dayofyear.to_numpy(dtype=float)
        hour_angle = np.deg2rad((local_time.dt.hour + local_time.dt.minute / 60 - 12) * 15)
        declination = np.deg2rad(23.44) * np.sin(
            2 * np.pi * (284 + day_of_year) / 365.25
        )
        latitude = np.deg2rad(LAT)
        sin_elevation = (
            np.sin(latitude) * np.sin(declination)
            + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
        )
        frame.loc[missing_uv, "uv_index"] = 12 * np.maximum(sin_elevation, 0) ** 1.4
    frame["source_imputed_flag"] = (missing_probability | missing_uv).astype(int)
    return frame


def create_targets(features: pd.DataFrame) -> pd.DataFrame:
    result = features.copy()
    for metric in METRICS[:6]:
        result[f"target_{metric}"] = result[metric].shift(-24)
    result["target_wind_u"] = result["wind_u"].shift(-24)
    result["target_wind_v"] = result["wind_v"].shift(-24)
    return result


def backfill() -> pd.DataFrame:
    frame = create_targets(engineer_features(fetch_history()))
    # Keep history for model training and the newest 24 forecast rows with NaN targets.
    for target in TARGET_COLUMNS:
        if target not in frame:
            frame[target] = float("nan")
    insert_frame(frame, primary_key=["timestamp"])
    frame.tail(90 * 24).to_csv(DATA_DIR / "training_features.csv", index=False)
    frame.tail(48).to_json(DATA_DIR / "latest_features.json", orient="records", date_format="iso")
    return frame


def _labeled_training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if any(column not in frame for column in TARGET_COLUMNS):
        return frame.iloc[0:0].copy()
    return frame.dropna(subset=TARGET_COLUMNS).sort_values("timestamp").reset_index(drop=True)


def ensure_training_data() -> pd.DataFrame:
    """Return enough labeled rows, backfilling history when the feature group is not ready."""
    remote_frame = read_frame(missing_as_empty=True)
    if remote_frame is not None:
        labeled = _labeled_training_rows(remote_frame)
        if len(labeled) >= MIN_TRAINING_ROWS:
            return labeled
    else:
        local_path = DATA_DIR / "training_features.csv"
        if local_path.exists():
            local_frame = _labeled_training_rows(pd.read_csv(local_path))
            if len(local_frame) >= MIN_TRAINING_ROWS:
                return local_frame

    return _labeled_training_rows(backfill())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--if-needed",
        action="store_true",
        help="Backfill only when Hopsworks and local data lack enough labeled rows.",
    )
    arguments = parser.parse_args()
    result = ensure_training_data() if arguments.if_needed else backfill()
    print(
        f"Ready with {len(result.dropna(subset=TARGET_COLUMNS))} labeled hourly rows; "
        f"{result[TARGET_COLUMNS].isna().all(axis=1).sum()} rows await forecasts."
    )
