"""Shared state schema for the AgentWeather graph."""
from typing import Any, TypedDict


class AgentWeatherState(TypedDict, total=False):
    forecasts: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    news_report: dict[str, Any] | None
    drift_logs: list[dict[str, Any]]
    llm_logs: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    new_hazard: bool
