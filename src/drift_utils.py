"""Data and model drift measurements for AgentWeather."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import DATA_DIR, FEATURE_COLUMNS, METRICS
from .hopsworks_utils import read_frame

DRIFT_PATH = DATA_DIR / "drift_history.json"


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 2 or len(actual) < 2:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    expected_counts = np.histogram(expected, bins=edges)[0].astype(float)
    actual_counts = np.histogram(actual, bins=edges)[0].astype(float)
    expected_pct = np.clip(expected_counts / max(expected_counts.sum(), 1), 1e-6, None)
    actual_pct = np.clip(actual_counts / max(actual_counts.sum(), 1), 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def compute_drift() -> list[dict[str, object]]:
    frame = read_frame()
    if frame is None:
        local_file = DATA_DIR / "training_features.csv"
        if not local_file.exists():
            return []
        frame = pd.read_csv(local_file)
    frame = frame.sort_values("timestamp")
    current_hour = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp())
    frame = frame[frame["timestamp"].astype("int64") <= current_hour]
    if len(frame) < 48:
        return []
    baseline, recent = frame.iloc[:-24], frame.iloc[-24:]
    events: list[dict[str, object]] = []
    now = pd.Timestamp.now(tz="UTC").isoformat()
    for feature in FEATURE_COLUMNS:
        if feature not in frame or feature in ("timestamp", "imputed_flag"):
            continue
        expected = pd.to_numeric(baseline[feature], errors="coerce").dropna().to_numpy()
        actual = pd.to_numeric(recent[feature], errors="coerce").dropna().to_numpy()
        if len(expected) < 2 or len(actual) < 2:
            continue
        ks_score = float(ks_2samp(expected, actual).statistic)
        psi = population_stability_index(expected, actual)
        for kind, score, threshold in (("KS", ks_score, 0.2), ("PSI", psi, 0.2)):
            events.append({
                "timestamp": now, "metric": feature, "drift_type": kind,
                "score": score, "threshold": threshold,
                "action_taken": "retraining_triggered" if score > threshold else "monitor",
            })
    validation_rmse = _validation_rmse()
    if validation_rmse:
        actuals = _recent_actuals(frame)
        ledger_path = DATA_DIR / "forecast_ledger.json"
        forecasts = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else []
        forecasts_frame = pd.DataFrame(forecasts)
        for metric, actual_frame in actuals.items():
            subset = forecasts_frame[forecasts_frame.get("metric", pd.Series(dtype=str)) == metric]
            baseline_rmse = validation_rmse.get(metric)
            if baseline_rmse is None:
                continue
            rmse = _ledger_rmse(subset, actual_frame)
            if rmse is None:
                continue
            threshold = 1.25 * baseline_rmse
            events.append({
                "timestamp": now, "metric": metric, "drift_type": "model_rmse",
                "score": rmse, "threshold": threshold,
                "action_taken": "retraining_triggered" if rmse > threshold else "monitor",
            })
    previous = []
    if DRIFT_PATH.exists():
        try:
            previous = json.loads(DRIFT_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = []
    combined = (previous + events)[-500:]
    DRIFT_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return events


def _validation_rmse() -> dict[str, float]:
    path = DATA_DIR / "model_metrics.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = [r for r in data["models"] if r["model_family"] == data["best_model"]["model_family"]]
        return {row["metric"]: float(row["rmse"]) for row in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _recent_actuals(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    recent = frame.tail(24)
    result = {}
    for metric in METRICS[:6]:
        if metric in recent:
            result[metric] = pd.DataFrame({
                "timestamp": recent["timestamp"],
                "actual": pd.to_numeric(recent[metric], errors="coerce"),
            }).dropna()
    if "wind_u" in recent and "wind_v" in recent:
        u = pd.to_numeric(recent["wind_u"], errors="coerce")
        v = pd.to_numeric(recent["wind_v"], errors="coerce")
        result["wind_speed"] = pd.DataFrame({
            "timestamp": recent["timestamp"], "actual": np.hypot(u, v),
        }).dropna()
        result["wind_direction"] = pd.DataFrame({
            "timestamp": recent["timestamp"],
            "actual": np.degrees(np.arctan2(-u, -v)) % 360,
        }).dropna()
    return result


def _ledger_rmse(ledger: pd.DataFrame, actual: pd.DataFrame) -> float | None:
    if ledger.empty or "forecast_value" not in ledger:
        return None
    if "target_time" not in ledger or "timestamp" not in actual:
        return None
    joined = ledger.merge(actual, left_on="target_time", right_on="timestamp", how="inner")
    predictions = pd.to_numeric(joined["forecast_value"], errors="coerce")
    expected = pd.to_numeric(joined["actual"], errors="coerce")
    valid = predictions.notna() & expected.notna()
    if not valid.any():
        return None
    errors = predictions[valid] - expected[valid]
    if "metric" in joined and joined["metric"].eq("wind_direction").all():
        errors = (errors + 180) % 360 - 180
    return float(np.sqrt(np.mean(errors ** 2)))
