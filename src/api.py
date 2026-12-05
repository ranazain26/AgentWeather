"""FastAPI API and static dashboard hosting."""
from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import DATA_DIR, ROOT_DIR
from .hopsworks_utils import read_frame

logger = logging.getLogger(__name__)
app = FastAPI(title="AgentWeather", version="1.0.0", description="Lahore weather intelligence and forecasting")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _read_json(filename: str, default: Any) -> Any:
    path = DATA_DIR / filename
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _dashboard_cache() -> dict[str, Any]:
    return _read_json("dashboard_cache.json", {})


def _feature_group_rows(name: str) -> list[dict[str, Any]]:
    try:
        frame = read_frame(name=name)
        return frame.to_dict(orient="records") if frame is not None else []
    except Exception:
        logger.exception("Hopsworks %s read failed; using the local cache.", name)
        return []


def _forecasts() -> list[dict[str, Any]]:
    cache = _dashboard_cache()
    forecasts = cache.get("forecasts") or _read_json("forecast_ledger.json", [])
    if forecasts:
        return forecasts
    return _feature_group_rows("forecast_ledger")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "AgentWeather"}


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    return {
        "city": "Lahore, Pakistan",
        "timezone": "Asia/Karachi",
        "forecasts": _forecasts(),
        "news_report": _dashboard_cache().get("news_report") or _read_json("news_report.json", None),
        "updated_at": _dashboard_cache().get("updated_at"),
    }


@app.get("/api/agents")
def agents() -> dict[str, Any]:
    cache = _dashboard_cache()
    alerts = cache.get("alerts") or _read_json("alerts.json", [])
    return {"alerts": alerts, "forecast_ledger": _forecasts()}


@app.get("/api/eda-shap")
def eda_shap() -> dict[str, Any]:
    return {
        "eda": _read_json("eda_shap_summary.json", {}),
        "model_metrics": _read_json("model_metrics.json", {"models": [], "best_model": None}),
    }


@app.get("/api/drift")
def drift() -> dict[str, Any]:
    cache = _dashboard_cache()
    events = cache.get("drift_logs") or _read_json("drift_history.json", [])
    return {"events": events or _feature_group_rows("drift_logs")}


@app.get("/api/logs")
def logs() -> dict[str, Any]:
    cache = _dashboard_cache()
    call_logs = cache.get("llm_logs") or _read_json("llm_logs.json", [])
    call_logs = call_logs or _feature_group_rows("agent_call_logs")
    failures = cache.get("failures") or _read_json(
        "llm_failures.json",
        [row for row in call_logs if row.get("status") == "failed"],
    )
    return {"calls": call_logs, "failures": failures}


@app.get("/api/data")
def data_status() -> dict[str, Any]:
    """Expose data freshness without requiring cloud credentials."""
    cache = _dashboard_cache()
    return {
        "cache_available": bool(cache),
        "feature_rows": len(_read_json("latest_features.json", [])),
        "data_dir": str(DATA_DIR),
    }


frontend_dist = ROOT_DIR / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
