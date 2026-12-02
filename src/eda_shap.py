"""Generate EDA summaries and per-target tree SHAP importance data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

from .config import DATA_DIR, FEATURE_COLUMNS, METRICS
from .hopsworks_utils import read_frame


def generate_summary() -> dict[str, object]:
    frame = read_frame()
    if frame is None:
        local_path = DATA_DIR / "training_features.csv"
        if not local_path.exists():
            raise RuntimeError("No training feature data available; run src.backfill first.")
        frame = pd.read_csv(local_path)
    if "timestamp_iso" in frame:
        timestamps = pd.to_datetime(frame["timestamp_iso"], utc=True, errors="coerce")
    else:
        timestamps = pd.to_datetime(frame["timestamp"], unit="s", utc=True, errors="coerce")
    local_hours = timestamps.dt.tz_convert("Asia/Karachi").dt.hour
    available_metrics = [metric for metric in METRICS if metric in frame]
    metrics_frame = frame[available_metrics].apply(pd.to_numeric, errors="coerce")
    features = [column for column in FEATURE_COLUMNS if column in frame]
    x = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = x.ffill().fillna(0)
    shap_importance: dict[str, list[dict[str, float | str]]] = {}
    for metric in METRICS:
        target = f"target_{metric}"
        if metric == "wind_speed":
            y = np.hypot(frame["target_wind_u"], frame["target_wind_v"])
        elif metric == "wind_direction":
            y = np.degrees(np.arctan2(-frame["target_wind_u"], -frame["target_wind_v"])) % 360
        elif target in frame:
            y = pd.to_numeric(frame[target], errors="coerce")
        else:
            shap_importance[metric] = []
            continue
        if len(features) == 0:
            shap_importance[metric] = []
            continue
        mask = y.notna()
        if mask.sum() < 5:
            shap_importance[metric] = []
            continue
        estimator = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=7, n_jobs=-1)
        estimator.fit(x.loc[mask], y.loc[mask])
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(x.loc[mask].tail(128))
        mean_abs = np.abs(np.asarray(values)).mean(axis=0)
        shap_importance[metric] = [
            {"feature": feature, "importance": float(value)}
            for feature, value in sorted(zip(features, mean_abs), key=lambda pair: pair[1], reverse=True)[:15]
        ]
    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "statistics": {
            metric: {
                "count": int(metrics_frame[metric].count()),
                "mean": _json_number(metrics_frame[metric].mean()),
                "std": _json_number(metrics_frame[metric].std()),
                "min": _json_number(metrics_frame[metric].min()),
                "median": _json_number(metrics_frame[metric].median()),
                "max": _json_number(metrics_frame[metric].max()),
                "missing_pct": _json_number(metrics_frame[metric].isna().mean() * 100),
            }
            for metric in available_metrics
        },
        "diurnal": _diurnal(metrics_frame, local_hours),
        "correlation": _correlation(metrics_frame),
        "shap_importance": shap_importance,
    }
    (DATA_DIR / "eda_shap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _json_number(value: object) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _diurnal(frame: pd.DataFrame, hours: pd.Series) -> list[dict[str, object]]:
    data = frame.copy()
    data["hour"] = hours
    return [
        {"hour": int(hour), **{
            metric: _json_number(value)
            for metric, value in row.items() if metric != "hour"
        }}
        for hour, row in data.groupby("hour").mean(numeric_only=True).iterrows()
    ]


def _correlation(frame: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    corr = frame.corr(numeric_only=True)
    return {
        row: {column: _json_number(corr.loc[row, column]) for column in corr.columns}
        for row in corr.index
    }


if __name__ == "__main__":
    summary = generate_summary()
    print(
        f"EDA and SHAP summary generated for {len(summary['statistics'])} metrics "
        f"at {DATA_DIR / 'eda_shap_summary.json'}."
    )
