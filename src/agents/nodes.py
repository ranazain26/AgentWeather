"""LangGraph node implementations."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import (
    DATA_DIR, FEATURE_COLUMNS, HAZARD_THRESHOLDS, METRICS, MODEL_PATHS,
    TIMEZONE,
)
from ..drift_utils import compute_drift
from ..hopsworks_utils import (
    best_registered_model, download_registered_model, insert_frame, read_frame,
)
from .state import AgentWeatherState

AUDIENCES = ("General Public", "Sensitive Groups", "Outdoor Workers")
logger = logging.getLogger(__name__)


def _read_cache(path: str, default: Any) -> Any:
    file_path = DATA_DIR / path
    if not file_path.exists():
        return default
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_cache(path: str, data: Any) -> None:
    (DATA_DIR / path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _input_frame() -> pd.DataFrame:
    frame = read_frame()
    if frame is None:
        local = _read_cache("latest_features.json", [])
        if not local:
            raise RuntimeError("No feature data available; run the hourly feature pipeline first.")
        frame = pd.DataFrame(local)
    if "timestamp" not in frame:
        raise ValueError("weather_features is missing its timestamp key")
    frame = frame.sort_values("timestamp")
    current_hour = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp())
    frame = frame[frame["timestamp"].astype("int64") <= current_hour]
    return frame.tail(48).reset_index(drop=True)


def _forecast_values(frame: pd.DataFrame, best_model: str, artifact_override=None) -> np.ndarray:
    origins = frame.tail(24).copy()
    artifact = artifact_override or MODEL_PATHS.get(best_model)
    if artifact and artifact.exists() and best_model == "Random Forest":
        import joblib
        bundle = joblib.load(artifact)
        features = bundle["features"]
        rows = origins.reindex(columns=features, fill_value=0)
        outputs = np.asarray(bundle["model"].predict(rows))
        return _to_metric_values(outputs)
    if artifact and artifact.exists() and best_model == "LSTM":
        import joblib
        import torch
        from ..train import ForecastLSTM
        bundle = joblib.load(artifact)
        features = bundle["features"]
        scaler = bundle["scaler"]
        all_x = scaler.transform(frame.reindex(columns=features, fill_value=0).to_numpy(dtype=float))
        origin_start = len(frame) - len(origins)
        windows = []
        for index in range(origin_start, len(frame)):
            window = all_x[max(0, index - 23):index + 1]
            if len(window) < 24:
                window = np.concatenate([np.repeat(window[:1], 24 - len(window), axis=0), window])
            windows.append(window)
        windows = np.asarray(windows)
        model = ForecastLSTM(windows.shape[-1], bundle["output_count"])
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        with torch.no_grad():
            return _to_metric_values(model(torch.tensor(windows, dtype=torch.float32)).numpy())
    if artifact and artifact.exists() and best_model == "SARIMAX":
        import joblib
        models = joblib.load(artifact)
        outputs = []
        for model in models:
            if model is None:
                target_feature = ("aqi", "temperature", "precipitation_mm",
                                  "rain_probability", "humidity", "uv_index",
                                  "wind_u", "wind_v")[len(outputs)]
                outputs.append(pd.to_numeric(origins[target_feature], errors="coerce").to_numpy())
            else:
                outputs.append(np.asarray(model.forecast(len(origins))))
        return _to_metric_values(np.column_stack(outputs))
    baseline = np.column_stack((
        origins.reindex(columns=METRICS[:6], fill_value=0).to_numpy(dtype=float),
        origins.reindex(columns=["wind_u", "wind_v"], fill_value=0).to_numpy(dtype=float),
    ))
    return _to_metric_values(baseline)


def _to_metric_values(values: np.ndarray) -> np.ndarray:
    wind_u, wind_v = values[:, 6], values[:, 7]
    wind_speed = np.hypot(wind_u, wind_v)
    wind_direction = np.degrees(np.arctan2(-wind_u, -wind_v)) % 360
    return np.column_stack((values[:, :6], wind_speed, wind_direction))


def forecast_node(state: AgentWeatherState) -> AgentWeatherState:
    frame = _input_frame()
    if len(frame) < 24:
        raise RuntimeError("At least 24 completed hourly feature rows are required to forecast.")
    registry = _read_cache("model_registry.json", {})
    artifact = None
    best_model = registry.get("model_family", "24h Naive Baseline")
    local_artifact = MODEL_PATHS.get(best_model)
    if local_artifact and local_artifact.exists():
        artifact = local_artifact
    elif best_model != "24h Naive Baseline":
        try:
            if not registry.get("registry_version"):
                registry = best_registered_model() or registry
                best_model = registry.get("model_family", best_model)
            artifact = download_registered_model(registry.get("registry_version"))
        except Exception:
            logger.exception("Hopsworks model download failed; considering local persistence fallback.")
        if artifact is None:
            logger.warning("Promoted %s artifact is unavailable; using the 24-hour persistence baseline.", best_model)
            best_model = "24h Naive Baseline"
    forecasts = _forecast_values(frame, best_model, artifact)
    origins = frame.tail(24).reset_index(drop=True)
    rows = []
    for origin_index, origin in origins.iterrows():
        target_time = pd.to_datetime(int(origin["timestamp"]), unit="s", utc=True) + pd.Timedelta(hours=24)
        for index, metric in enumerate(METRICS):
            value = float(forecasts[origin_index, index])
            rows.append({
                "timestamp": int(origin["timestamp"]),
                "target_time": int(target_time.timestamp()),
                "target_time_iso": target_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "metric": metric,
                "forecast_value": value,
                "model_family": best_model,
            })
    rows = sorted(rows, key=lambda row: row["target_time"])
    previous_rows = _read_cache("forecast_ledger.json", [])
    combined_rows = previous_rows + rows
    deduplicated = {
        (row["timestamp"], row["target_time"], row["metric"]): row
        for row in combined_rows
    }
    ledger = sorted(deduplicated.values(), key=lambda row: row["target_time"])[-5000:]
    _write_cache("forecast_ledger.json", ledger)
    insert_frame(pd.DataFrame(rows), name="forecast_ledger", primary_key=["timestamp", "target_time", "metric"])
    return {"forecasts": rows}


def _triggered(metric: str, value: float) -> str | None:
    thresholds = HAZARD_THRESHOLDS.get(metric, {})
    high = thresholds.get("high")
    if high is not None and (value >= high if metric in ("temperature", "uv_index") else value > high):
        return "high"
    low = thresholds.get("low")
    if low is not None and (
        value <= low if metric == "temperature" else value < low
    ):
        return "low"
    return None


def _groq_completion(agent_name: str, prompt: str) -> tuple[str | None, list[dict[str, Any]]]:
    from ..config import GROQ_API_KEY
    if not GROQ_API_KEY:
        return None, []
    from groq import APIError, Groq
    from httpx import HTTPError

    client = Groq(api_key=GROQ_API_KEY)
    logs = []
    for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        start = time.perf_counter()
        try:
            result = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=450,
            )
            text = result.choices[0].message.content or ""
            logs.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent_name": agent_name, "prompt": prompt, "response": text,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "status": "success", "model": model,
            })
            return text, logs
        except (APIError, HTTPError, TimeoutError, OSError) as exc:
            logs.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent_name": agent_name, "prompt": prompt, "response": str(exc),
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "status": "failed", "model": model,
            })
    return None, logs


def alert_node(state: AgentWeatherState) -> AgentWeatherState:
    previous_alerts = _read_cache("alerts.json", [])
    previous_hazards = {
        (hazard.get("metric"), hazard.get("severity"))
        for alert in previous_alerts
        for hazard in alert.get("hazards", [])
    }
    forecasts = state.get("forecasts", [])
    triggered = []
    for row in forecasts:
        severity = _triggered(row["metric"], float(row["forecast_value"]))
        if severity:
            triggered.append({**row, "severity": severity})
    logs = list(state.get("llm_logs", []))
    alerts = []
    if triggered:
        summary = ", ".join(
            f'{item["metric"]}={item["forecast_value"]:.1f} ({item["severity"]})'
            for item in triggered[:8]
        )
        prompt = (
            "Write concise, actionable Lahore weather hazard guidance for these groups: "
            "General Public, Sensitive Groups, Outdoor Workers. Clearly label each group, "
            "avoid unsupported claims, and use plain language. Hazards: " + summary
        )
        response, call_logs = _groq_completion("alert_agent", prompt)
        logs.extend(call_logs)
        paragraphs = response.split("\n") if response else []
        for audience in AUDIENCES:
            tailored = next((line.split(":", 1)[1].strip() for line in paragraphs
                             if line.lower().startswith(audience.lower() + ":")), None)
            if not tailored:
                details = "; ".join(
                    f'{item["metric"].replace("_", " ")} {item["forecast_value"]:.1f}'
                    for item in triggered[:4]
                )
                tailored = f"Take precautions for {details}. Follow local advisories and reduce exposure."
            alerts.append({
                "audience": audience,
                "severity": "high" if any(item["severity"] == "high" for item in triggered) else "low",
                "message": tailored,
                "hazards": triggered[:12],
                "issued_at": datetime.now(timezone.utc).isoformat(),
            })
    _write_cache("alerts.json", alerts)
    if logs:
        _persist_logs(logs, "agent_call_logs")
    current_hazards = {(row["metric"], row["severity"]) for row in triggered}
    new_hazard = bool(current_hazards - previous_hazards)
    return {"alerts": alerts, "llm_logs": logs, "new_hazard": new_hazard}


def weather_report_node(state: AgentWeatherState) -> AgentWeatherState:
    local_now = datetime.now(ZoneInfo(TIMEZONE))
    should_run = state.get("new_hazard", False) or (
        local_now.hour == 6 and local_now.minute < 15
    )
    existing = _read_cache("news_report.json", None)
    if not should_run:
        return {"news_report": existing}
    forecast = state.get("forecasts", [])
    overview = {}
    for metric in METRICS:
        values = [row["forecast_value"] for row in forecast if row["metric"] == metric]
        if values:
            overview[metric] = {
                "min": round(float(min(values)), 1),
                "max": round(float(max(values)), 1),
            }
    prompt = (
        "Write a concise news-style weather broadcast for Lahore, Pakistan for the next 24 hours. "
        "Mention practical implications, avoid inventing details, and use the provided forecast only: "
        + json.dumps(overview)
    )
    text, logs = _groq_completion("weather_report_agent", prompt)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "headline": "Lahore 24-hour weather outlook",
        "body": text or _report_template(overview),
        "source": "Groq" if text else "Deterministic fallback",
    }
    _write_cache("news_report.json", report)
    if logs:
        _persist_logs(logs, "agent_call_logs")
    return {"news_report": report, "llm_logs": list(state.get("llm_logs", [])) + logs}


def _report_template(overview: dict[str, dict[str, float]]) -> str:
    temperature = overview.get("temperature", {})
    rain = overview.get("rain_probability", {})
    aqi = overview.get("aqi", {})
    return (
        f"Lahore's 24-hour outlook indicates temperatures from {temperature.get('min', 0):.1f} "
        f"to {temperature.get('max', 0):.1f} °C, rain probability up to "
        f"{rain.get('max', 0):.0f}%, and AQI ranging {aqi.get('min', 0):.0f}–"
        f"{aqi.get('max', 0):.0f}. Check updated local advisories before planning outdoor activity."
    )


def drift_node(state: AgentWeatherState) -> AgentWeatherState:
    events = compute_drift()
    if events:
        _persist_logs(events, "drift_logs")
    if any(row["action_taken"] == "retraining_triggered" for row in events):
        dispatch_event = _dispatch_training()
        events.append(dispatch_event)
        _persist_logs([dispatch_event], "drift_logs")
        history = _read_cache("drift_history.json", [])
        _write_cache("drift_history.json", (history + [dispatch_event])[-500:])
    return {"drift_logs": events}


def _dispatch_training() -> dict[str, Any]:
    from ..config import GH_PAT, GH_REPO
    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metric": "training_workflow",
        "drift_type": "workflow_dispatch",
        "score": 1.0,
        "threshold": 0.0,
    }
    if os.getenv("AGENTWEATHER_DISABLE_WORKFLOW_DISPATCH", "").lower() in ("1", "true", "yes"):
        logger.warning("Drift exceeded threshold; GitHub workflow dispatch is disabled for this run.")
        return {**result, "action_taken": "dispatch_disabled"}
    if not GH_PAT or not GH_REPO or "/" not in GH_REPO:
        message = "GH_PAT and GH_REPO must be configured to dispatch retraining."
        logger.warning("Drift exceeded threshold; %s", message)
        return {**result, "action_taken": "dispatch_skipped", "error": message}
    import requests
    try:
        response = requests.post(
            f"https://api.github.com/repos/{GH_REPO}/actions/workflows/daily_training.yml/dispatches",
            headers={
                "Authorization": f"Bearer {GH_PAT}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={"ref": "main"},
            timeout=15,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("GitHub retraining dispatch failed: %s", exc)
        return {**result, "action_taken": "dispatch_failed", "error": str(exc)}
    return {**result, "action_taken": "dispatched"}


def _persist_logs(rows: list[dict[str, Any]], group_name: str) -> None:
    filename = "llm_logs.json" if group_name == "agent_call_logs" else group_name + ".json"
    current = _read_cache(filename, [])
    _write_cache(filename, (current + rows)[-1000:])
    if group_name == "agent_call_logs":
        failed = [row for row in rows if row.get("status") == "failed"]
        if failed:
            failures = _read_cache("llm_failures.json", [])
            _write_cache("llm_failures.json", (failures + failed)[-1000:])
    keys = ["timestamp", "metric", "drift_type"] if group_name == "drift_logs" else ["timestamp"]
    persisted_rows = rows
    if group_name == "drift_logs":
        columns = (
            "timestamp", "metric", "drift_type", "score", "threshold", "action_taken",
        )
        persisted_rows = [{column: row.get(column) for column in columns} for row in rows]
    insert_frame(pd.DataFrame(persisted_rows), name=group_name, primary_key=keys)
