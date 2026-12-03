"""Chronological model comparison and promotion for 24-hour weather forecasts."""
from __future__ import annotations

import json
import shutil
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import ARTIFACTS_DIR, DATA_DIR, FEATURE_COLUMNS, METRICS, MODEL_PATHS, MODEL_NAME, TARGET_COLUMNS
from .hopsworks_utils import best_registered_model, read_frame, register_model_artifact

warnings.filterwarnings("ignore", category=UserWarning)
METRICS_PATH = DATA_DIR / "model_metrics.json"
REGISTRY_PATH = DATA_DIR / "model_registry.json"
CANDIDATE_PATHS = {
    "24h Naive Baseline": ARTIFACTS_DIR / "naive_baseline_candidate.pkl",
    "Random Forest": ARTIFACTS_DIR / "random_forest_candidate.pkl",
    "LSTM": ARTIFACTS_DIR / "lstm_candidate.pt",
    "SARIMAX": ARTIFACTS_DIR / "sarimax_candidate.pkl",
}


class ForecastLSTM(nn.Module):
    def __init__(self, feature_count: int, output_count: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(feature_count, 48, batch_first=True)
        self.output = nn.Linear(48, output_count)

    def forward(self, values):
        output, _ = self.lstm(values)
        return self.output(output[:, -1])


def _scores(actual: np.ndarray, predicted: np.ndarray,
            circular: bool = False) -> dict[str, float]:
    residual = predicted - actual
    if circular:
        residual = (residual + 180) % 360 - 180
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else 0.0,
    }


def _to_metric_values(values: np.ndarray) -> np.ndarray:
    wind_u, wind_v = values[:, 6], values[:, 7]
    wind_speed = np.hypot(wind_u, wind_v)
    wind_direction = np.degrees(np.arctan2(-wind_u, -wind_v)) % 360
    return np.column_stack((values[:, :6], wind_speed, wind_direction))


def _lstm_predictions(train_x: np.ndarray, train_y: np.ndarray,
                      test_x: np.ndarray, scaler: StandardScaler,
                      features: list[str]) -> np.ndarray:
    import torch

    torch.manual_seed(7)
    model = ForecastLSTM(train_x.shape[-1], train_y.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    x_tensor = torch.tensor(train_x, dtype=torch.float32)
    y_tensor = torch.tensor(train_y, dtype=torch.float32)
    model.train()
    for _ in range(18):
        optimizer.zero_grad()
        loss = loss_fn(model(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(test_x, dtype=torch.float32)).numpy()
    import joblib
    joblib.dump({
        "state_dict": model.state_dict(), "scaler": scaler,
        "features": features, "output_count": train_y.shape[-1],
    }, CANDIDATE_PATHS["LSTM"])
    return predictions


def _build_sequences(x: np.ndarray, y: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    seq_x, seq_y = [], []
    for index in range(length - 1, len(x)):
        seq_x.append(x[index - length + 1:index + 1])
        seq_y.append(y[index])
    return np.asarray(seq_x), np.asarray(seq_y)


def _load_training_data() -> pd.DataFrame:
    frame = read_frame()
    if frame is None:
        local_path = DATA_DIR / "training_features.csv"
        if not local_path.exists():
            raise RuntimeError("No Hopsworks connection or local training data; run src.backfill first.")
        frame = pd.read_csv(local_path)
    missing = [column for column in TARGET_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Training feature group is missing target columns: {missing}")
    return frame.dropna(subset=TARGET_COLUMNS).sort_values("timestamp").reset_index(drop=True)


def train() -> list[dict[str, object]]:
    frame = _load_training_data()
    features = [column for column in FEATURE_COLUMNS if column in frame]
    if len(frame) < 72 or not features:
        raise ValueError("At least 72 labeled hourly rows and feature columns are required.")
    x = frame[features].replace([np.inf, -np.inf], np.nan).ffill().fillna(0).to_numpy(dtype=np.float32)
    y = frame[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    split = int(len(frame) * 0.8)
    if split < 24 or len(frame) - split < 2:
        raise ValueError("Insufficient rows for the chronological 80/20 split.")
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    results: list[dict[str, object]] = []

    # At origin t, persistence predicts the observation at t for target time t+24.
    naive = np.column_stack((
        frame.iloc[split:][list(METRICS[:6])].to_numpy(dtype=float),
        frame.iloc[split:][["wind_u", "wind_v"]].to_numpy(dtype=float),
    ))
    models: dict[str, np.ndarray] = {"24h Naive Baseline": naive}

    rf = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=160, min_samples_leaf=2, random_state=7, n_jobs=-1,
    ))
    rf.fit(x_train, y_train)
    models["Random Forest"] = rf.predict(x_test)
    import joblib

    lstm_scaler = StandardScaler()
    lstm_scaler.fit(x_train)
    scaled_x = lstm_scaler.transform(x)
    seq_x, seq_y = _build_sequences(scaled_x, y, 24)
    sequence_split = max(1, split - 23)
    if sequence_split >= len(seq_x):
        raise ValueError("Insufficient validation sequences for LSTM.")
    models["LSTM"] = _lstm_predictions(
        seq_x[:sequence_split], seq_y[:sequence_split],
        seq_x[sequence_split:], lstm_scaler, features,
    )
    # SARIMAX is fit independently per target using only observations before validation.
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    sarimax_predictions = np.zeros_like(y_test)
    sarimax_models = []
    for target_index in range(y.shape[1]):
        try:
            model = SARIMAX(
                y_train[:, target_index], order=(1, 0, 1),
                seasonal_order=(1, 0, 0, 24),
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False, maxiter=80)
            sarimax_models.append(model)
            sarimax_predictions[:, target_index] = model.forecast(len(y_test))
        except (ValueError, np.linalg.LinAlgError):
            sarimax_models.append(None)
            sarimax_predictions[:, target_index] = np.mean(y_train[:, target_index])
    import joblib
    joblib.dump(sarimax_models, CANDIDATE_PATHS["SARIMAX"])
    models["SARIMAX"] = sarimax_predictions

    for family, predictions in models.items():
        expected = _to_metric_values(y_test)
        predicted = _to_metric_values(predictions)
        for index, target in enumerate(TARGET_COLUMNS):
            results.append({
                "model_family": family,
                "metric": METRICS[index],
                **_scores(
                    expected[:, index], predicted[:, index],
                    circular=METRICS[index] == "wind_direction",
                ),
                "validation_rows": int(len(expected)),
            })
    best_family = min(
        {row["model_family"] for row in results},
        key=lambda family: np.mean([
            row["rmse"] for row in results if row["model_family"] == family
        ]),
    )
    current_best = _current_best_rmse()
    winning_rmse = float(np.mean([row["rmse"] for row in results if row["model_family"] == best_family]))
    promoted = current_best is None or winning_rmse < current_best
    registry = {
        "model_name": MODEL_NAME,
        "model_family": best_family,
        "validation_rmse": winning_rmse,
        "promoted": promoted,
        "updated_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    if promoted:
        if best_family == "24h Naive Baseline":
            joblib.dump(
                {"model_family": best_family},
                CANDIDATE_PATHS[best_family],
            )
        elif best_family == "Random Forest":
            rf.fit(x, y)
            joblib.dump({"model": rf, "features": features}, CANDIDATE_PATHS[best_family])
        elif best_family == "LSTM":
            production_lstm = _fit_lstm(seq_x, seq_y)
            joblib.dump({
                "state_dict": production_lstm.state_dict(), "scaler": lstm_scaler,
                "features": features, "output_count": y.shape[-1],
            }, CANDIDATE_PATHS[best_family])
        elif best_family == "SARIMAX":
            production_sarimax = []
            for target_index in range(y.shape[1]):
                try:
                    production_sarimax.append(SARIMAX(
                        y[:, target_index], order=(1, 0, 1),
                        seasonal_order=(1, 0, 0, 24),
                        enforce_stationarity=False, enforce_invertibility=False,
                    ).fit(disp=False, maxiter=80))
                except (ValueError, np.linalg.LinAlgError):
                    production_sarimax.append(None)
            joblib.dump(production_sarimax, CANDIDATE_PATHS[best_family])
        registry_version = register_model_artifact(
            CANDIDATE_PATHS[best_family], best_family, winning_rmse,
        )
        if registry_version is not None:
            registry["registry_version"] = registry_version
        shutil.copy2(CANDIDATE_PATHS[best_family], MODEL_PATHS[best_family])
        REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    deployed = registry if promoted else _read_registry() or best_registered_model() or registry
    output = {"models": results, "best_model": deployed, "candidate": registry}
    METRICS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for candidate in CANDIDATE_PATHS.values():
        if candidate.exists():
            candidate.unlink()
    return results


def _current_best_rmse() -> float | None:
    current = _read_registry()
    values = []
    if current and current.get("validation_rmse") is not None:
        values.append(float(current["validation_rmse"]))
    remote = best_registered_model()
    if remote and remote.get("validation_rmse") is not None:
        values.append(float(remote["validation_rmse"]))
    return min(values) if values else None


def _read_registry() -> dict[str, object] | None:
    if not REGISTRY_PATH.exists():
        return None
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def _fit_lstm(train_x: np.ndarray, train_y: np.ndarray) -> ForecastLSTM:
    import torch

    torch.manual_seed(7)
    model = ForecastLSTM(train_x.shape[-1], train_y.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    x_tensor = torch.tensor(train_x, dtype=torch.float32)
    y_tensor = torch.tensor(train_y, dtype=torch.float32)
    model.train()
    for _ in range(18):
        optimizer.zero_grad()
        loss = loss_fn(model(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    return model


if __name__ == "__main__":
    results = train()
    best = _read_registry()
    print(
        f"Evaluated {len(results)} model/metric combinations. "
        f"Active model: {best.get('model_family') if best else 'unchanged'}."
    )
