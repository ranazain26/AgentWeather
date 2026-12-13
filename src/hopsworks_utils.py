"""Optional Hopsworks integration; local JSON cache remains usable offline."""
from __future__ import annotations

import json
import shutil
import tempfile
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import (
    FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION, HOPSWORKS_API_KEY,
    HOPSWORKS_HOST, HOPSWORKS_PROJECT, MODEL_NAME, MODEL_PATHS,
)

logger = logging.getLogger(__name__)


def get_project() -> Any | None:
    if not HOPSWORKS_API_KEY or not HOPSWORKS_PROJECT:
        return None
    import hopsworks

    try:
        return hopsworks.login(
            host=HOPSWORKS_HOST,
            project=HOPSWORKS_PROJECT,
            api_key_value=HOPSWORKS_API_KEY,
            engine="python",
        )
    except requests.RequestException as exc:
        logger.warning("Hopsworks is unreachable; continuing with local persistence: %s", exc)
        return None


def get_feature_group(name: str = FEATURE_GROUP_NAME, version: int = FEATURE_GROUP_VERSION,
                      primary_key: list[str] | None = None) -> Any | None:
    project = get_project()
    if project is None:
        return None
    from hopsworks.client.exceptions import RestAPIError

    fs = project.get_feature_store()
    try:
        group = fs.get_feature_group(name=name, version=version)
    except RestAPIError as exc:
        if primary_key is None or exc.response.status_code != RestAPIError.STATUS_CODE_NOT_FOUND:
            raise
        group = None
    if group is not None or primary_key is None:
        return group
    logger.info("Creating Hopsworks feature group %s v%s.", name, version)
    return fs.create_feature_group(
        name=name,
        version=version,
        primary_key=primary_key,
        online_enabled=False,
        description=f"AgentWeather {name} records",
    )


def insert_frame(frame: pd.DataFrame, name: str = FEATURE_GROUP_NAME,
                 version: int = FEATURE_GROUP_VERSION,
                 primary_key: list[str] | None = None) -> bool:
    group = get_feature_group(name, version, primary_key)
    if group is None:
        return False
    try:
        group.insert(frame, write_options={"wait_for_job": True})
    except requests.RequestException as exc:
        logger.warning("Hopsworks write failed for %s; local data remains active: %s", name, exc)
        return False
    return True


def read_frame(name: str = FEATURE_GROUP_NAME, version: int = FEATURE_GROUP_VERSION,
               missing_as_empty: bool = False) -> pd.DataFrame | None:
    from hopsworks.client.exceptions import RestAPIError

    try:
        group = get_feature_group(name, version)
    except RestAPIError as exc:
        if exc.response.status_code != RestAPIError.STATUS_CODE_NOT_FOUND:
            raise
        logger.info("Hopsworks feature group %s v%s does not exist yet.", name, version)
        return pd.DataFrame() if missing_as_empty else None
    if group is None:
        logger.info("Hopsworks feature group %s v%s does not exist yet.", name, version)
        return pd.DataFrame() if missing_as_empty else None
    try:
        return group.read()
    except requests.RequestException as exc:
        logger.warning("Hopsworks read failed for %s; checking local data: %s", name, exc)
        return None


def registered_model_status() -> tuple[bool, dict[str, Any] | None]:
    project = get_project()
    if project is None:
        return False, None
    registry = project.get_model_registry()
    models = registry.get_models(name=MODEL_NAME)
    candidates = []
    for model in models:
        metrics = getattr(model, "training_metrics", None) or {}
        rmse = metrics.get("validation_rmse")
        if rmse is None:
            continue
        description = getattr(model, "description", "") or ""
        family = next(
            (name for name in ("Random Forest", "LSTM", "SARIMAX", "24h Naive Baseline")
             if name in description),
            "Random Forest",
        )
        candidates.append({
            "model_family": family,
            "validation_rmse": float(rmse),
            "registry_version": int(model.version),
            "updated_at": str(getattr(model, "created", "")),
        })
    best = min(candidates, key=lambda item: item["validation_rmse"]) if candidates else None
    return True, best


def best_registered_model() -> dict[str, Any] | None:
    return registered_model_status()[1]


def register_model_artifact(artifact_path: Path, model_family: str,
                            validation_rmse: float) -> int | None:
    project = get_project()
    if project is None:
        return None
    registry = project.get_model_registry()
    with tempfile.TemporaryDirectory(prefix="agentweather-registry-") as directory:
        export_dir = Path(directory)
        shutil.copy2(artifact_path, export_dir / "model.pkl")
        (export_dir / "model_metadata.json").write_text(json.dumps({
            "model_name": MODEL_NAME,
            "model_family": model_family,
            "validation_rmse": validation_rmse,
        }, indent=2), encoding="utf-8")
        registered = registry.python.create_model(
            name=MODEL_NAME,
            metrics={"validation_rmse": validation_rmse},
            description=f"AgentWeather 24-hour {model_family} forecaster",
        )
        registered.save(str(export_dir))
        return int(registered.version)


def download_registered_model(version: int | None = None) -> Path | None:
    project = get_project()
    if project is None:
        return None
    registry = project.get_model_registry()
    if version is None:
        best = best_registered_model()
        if best is None:
            return None
        version = int(best["registry_version"])
    model = registry.get_model(name=MODEL_NAME, version=version)
    with tempfile.TemporaryDirectory(prefix="agentweather-model-") as directory:
        downloaded = Path(model.download(local_path=directory))
        artifacts = list(downloaded.rglob("model.pkl"))
        if not artifacts:
            raise FileNotFoundError(f"Registered model artifact was not found under {downloaded}")
        metadata_paths = list(downloaded.rglob("model_metadata.json"))
        family = "Random Forest"
        if metadata_paths:
            metadata = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
            family = metadata.get("model_family", family)
        destination = MODEL_PATHS.get(family)
        if destination is None:
            raise ValueError(f"Unsupported registered model family: {family}")
        shutil.copy2(artifacts[0], destination)
    return destination
