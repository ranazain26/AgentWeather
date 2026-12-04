"""Compiled AgentWeather LangGraph and dashboard snapshot export."""
from __future__ import annotations

import json
from typing import Any
from datetime import datetime, timezone

from langgraph.graph import END, START, StateGraph

from ..config import DATA_DIR
from .nodes import alert_node, drift_node, forecast_node, weather_report_node
from .state import AgentWeatherState


def build_graph() -> Any:
    graph = StateGraph(AgentWeatherState)
    graph.add_node("forecast_node", forecast_node)
    graph.add_node("alert_node", alert_node)
    graph.add_node("weather_report_node", weather_report_node)
    graph.add_node("drift_node", drift_node)
    graph.add_edge(START, "forecast_node")
    graph.add_edge("forecast_node", "alert_node")
    graph.add_edge("alert_node", "weather_report_node")
    graph.add_edge("weather_report_node", "drift_node")
    graph.add_edge("drift_node", END)
    return graph.compile()


def export_dashboard_cache(state: AgentWeatherState) -> dict[str, Any]:
    def read_history(filename: str, fallback: list[dict[str, Any]]) -> list[dict[str, Any]]:
        path = DATA_DIR / filename
        if not path.exists():
            return fallback
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return fallback

    llm_logs = read_history("llm_logs.json", state.get("llm_logs", []))
    drift_logs = read_history("drift_history.json", state.get("drift_logs", []))
    cache = {
        "forecasts": state.get("forecasts", []),
        "alerts": state.get("alerts", []),
        "news_report": state.get("news_report"),
        "drift_logs": drift_logs,
        "llm_logs": llm_logs,
        "failures": [log for log in llm_logs if log.get("status") == "failed"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (DATA_DIR / "dashboard_cache.json").write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return cache


app_graph = build_graph()


if __name__ == "__main__":
    initial = {
        "forecasts": [], "alerts": [], "news_report": None,
        "drift_logs": [], "llm_logs": [], "failures": [],
    }
    state = app_graph.invoke(initial)
    export_dashboard_cache(state)
    print("AgentWeather graph completed.")
