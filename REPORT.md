# AgentWeather technical report

> **Status:** implementation template. Populate measured values from the generated
> `data/model_metrics.json`, `data/eda_shap_summary.json`, and drift history after
> running the workflows against configured data sources.

## System overview

AgentWeather forecasts Lahore, Pakistan (31.5204° N, 74.3587° E) hourly for the
next 24 hours. FastAPI serves the API and the built React dashboard from one
container. A compiled LangGraph coordinates forecasting, hazard alerts, the
daily/news broadcast, and drift monitoring. Hopsworks, Groq, and GitHub Actions
are optional integrations; local JSON snapshots keep the dashboard available
when credentials or remote services are unavailable.

## Data sources and fusion

The hourly collection job requests OpenWeatherMap current conditions and its
forecast, and AQICN air quality. If the primary weather or AQICN source fails,
Open-Meteo forecast and air-quality endpoints provide the fallback. Historical
backfill uses the Open-Meteo archive and air-quality APIs. All timestamps are
floored and joined on UTC hour; each record includes a UTC epoch `timestamp` and
an ISO-8601 `timestamp_iso`. Dashboard labels use Asia/Karachi.

### Imputation

For each sensor field, only bounded missing runs of up to three consecutive
hours are linearly interpolated. Remaining gaps are forward-filled for at most
12 hours, then filled from the same hour-of-day median. Historical Open-Meteo
archive data may omit rain probability and UV index; for those rows the
probability target is a rain-occurrence proxy derived from measured
precipitation, and UV is estimated from solar elevation using a documented
clear-sky approximation. `imputed_flag` marks both these proxies and ordinary
imputed observations. Live forecast values use provider estimates when
available. These historical proxies should be replaced with observed data if
an appropriate source is provisioned.

## Features and targets

Features include cyclic hour/month encodings, weekday/weekend indicators, wind
vector components, 1/3/24-hour lags, six-hour rolling means, 24-hour rolling
standard deviations, and one-hour differences. The backfill labels each row
with values shifted 24 hours into the future. The most recent 24 rows remain
unlabeled for live forecasting.

## EDA and model selection

The daily EDA job exports per-metric descriptive statistics, missingness,
Lahore-local diurnal profiles, metric correlations, and per-target
`shap.TreeExplainer` importances to `data/eda_shap_summary.json`. Model
validation uses a chronological 80/20 split. The comparison includes a 24-hour
naive baseline, SARIMAX, multi-output Random Forest, and a multi-output PyTorch
LSTM using 24-hour sequences. RMSE, MAE, and R² by target and family are stored
in `data/model_metrics.json`.

The best validation family is registered only when its average validation RMSE
improves on the current Hopsworks Model Registry model. The registry version and
family are also recorded in `data/model_registry.json` so the hourly agent can
download the promoted artifact; local-only runs use this JSON manifest as their
registry fallback. Registry permissions should be verified before deployment.

## Drift and alerting

The drift job compares the newest 24 rows with earlier feature distributions
using Kolmogorov-Smirnov statistic and PSI (threshold 0.20). It also evaluates
recent forecast ledger errors against 1.25 times validation RMSE. A breach is
logged and can dispatch `.github/workflows/daily_training.yml` via GitHub REST.
Deterministic hazard rules are used regardless of LLM availability: AQI > 150;
temperature >= 40 °C or <= 4 °C; precipitation > 10 mm or rain probability >
70%; humidity > 85% or < 20%; UV >= 8; and wind speed > 40 km/h.

## LLM fallback and operational controls

When configured, Groq is tried with `openai/gpt-oss-120b` and then
`openai/gpt-oss-20b`. Missing credentials or API failures use deterministic,
rule-based alert and news templates. Each attempted LLM call records its
timestamp, agent, prompt, response/error, latency, model, and status. Configure
secrets using the deployment platform; do not commit `.env` files.

## Production checklist

- Configure the required weather, AQICN, Hopsworks, Groq, and GitHub secrets.
- Run `python -m src.backfill` once, then `python -m src.train` and
  `python -m src.eda_shap`.
- Confirm Hopsworks feature-group schemas and registry permissions in the
  project before enabling scheduled workflows.
- Set GitHub Actions secrets and grant workflow dispatch permissions.
- Build and deploy the Docker image with port 7860 exposed.
- Monitor source quotas, provider schema changes, imputation rates, model
  quality, and drift logs.
