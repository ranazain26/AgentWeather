# AgentWeather technical report

## System and deployment

AgentWeather forecasts Lahore, Pakistan (31.5204° N, 74.3587° E,
`Asia/Karachi`). Its production dashboard is a static React + Vite + Tailwind
application deployed at [agent-weather.vercel.app](https://agent-weather.vercel.app/).
On non-local hosts, the browser reads public JSON files from this repository's
`main` branch on `raw.githubusercontent.com`; the production site does not
call a FastAPI backend. `src/api.py` is retained as a local development API
and is proxied by Vite when the frontend is opened on `localhost` or
`127.0.0.1`.

GitHub Actions runs the hourly live ingestion/agent pipeline and daily model
training/EDA pipeline. Both commit changed `data/*.json` artifacts to `main`.
Those files are the dashboard's published data interface. Hopsworks provides
the shared Feature Store and Model Registry; LangGraph coordinates the four
agent nodes, with Groq as an optional language-model provider.

## Data sources and alignment

### Live pipeline

- **OpenWeatherMap** current weather (`/data/2.5/weather`) and forecast
  (`/data/2.5/forecast`) are preferred for weather observations. The live
  pipeline aligns them to an hourly UTC grid. OpenWeatherMap's rain `3h`
  amount is converted to an hourly rate and wind speed from m/s to km/h.
- **AQICN** supplies an observed AQI value when its timestamp matches an
  hourly weather timestamp.
- **Open-Meteo forecast and air-quality APIs** provide aligned weather and
  AQI data when OpenWeatherMap is unavailable, fill missing provider fields,
  and provide AQI for forecast hours without an AQICN observation.

The fused live table is persisted to the Hopsworks `weather_features` Feature
Group, version 1, keyed by `timestamp`. Records use UTC epoch timestamps plus
an ISO timestamp string; dashboard labels are rendered in `Asia/Karachi`.

### Historical training data

`src.backfill` downloads up to 90 days of hourly observations from the
Open-Meteo Historical Weather and Air Quality APIs. It applies the same
feature-engineering function used by live ingestion, creates 24-hour targets
with a `shift(-24)`, leaves the newest 24 rows without targets for forecasting,
and inserts records into `weather_features`.

The archive may not contain precipitation probability or UV for all periods.
Missing historical rain probability is represented by a 0/100 rain-occurrence
proxy derived from precipitation. Missing UV is estimated from solar
elevation. These proxy values are flagged through `imputed_flag`; they are not
independent observed labels.

## Imputation and feature engineering

For each engineered weather series, bounded missing runs of at most three
hours are linearly interpolated. Remaining gaps are forward-filled for up to
12 hours, then filled from the median for the matching local hour. A final
series-wide median fallback is used if necessary; a wholly missing series
raises an error. `imputed_flag` records source proxies and values filled by
this process.

Features include:

- Local hour and month sine/cosine encodings, weekday, and weekend flag.
- Wind vector components `wind_u` and `wind_v`.
- One-, three-, and 24-hour lags.
- Six-hour rolling means and 24-hour rolling standard deviations.
- One-hour differences.

The six dashboard metric groups are represented by eight output series:
`aqi`, `temperature`, `precipitation_mm`, `rain_probability`, `humidity`,
`uv_index`, `wind_speed`, and `wind_direction`. Wind is trained as vector
components and reconstructed from them; it is not trained as a direct linear
angle target.

## EDA snapshot

The committed `data/eda_shap_summary.json` snapshot was generated at
`2026-12-13T12:03:32Z`. It contains descriptive statistics, missingness,
Lahore-local diurnal profiles, correlations, and per-output Random Forest
`shap.TreeExplainer` importances. In this snapshot each series has 2,382
observations and 0% missing values after feature processing.

| Output series | Mean | Median | Min–max | Missing |
| --- | ---: | ---: | ---: | ---: |
| AQI | 175.058 | 165.0 | 77–357 | 0% |
| Temperature (°C) | 23.047 | 23.4 | 7.1–36.4 | 0% |
| Precipitation (mm) | 0.033 | 0.0 | 0–9.9 | 0% |
| Rain probability (%) | 4.978 | 0.0 | 0–100 | 0% |
| Humidity (%) | 69.591 | 72.0 | 11–100 | 0% |
| UV index | 1.950 | 0.0 | 0–10.289 | 0% |
| Wind speed (km/h) | 4.502 | 4.3 | 0–27 | 0% |
| Wind direction (degrees) | 188.301 | 180.0 | 0–360 | 0% |

These are artifact snapshot values, not fixed climatological estimates. Re-run
the daily workflow to refresh the EDA and SHAP results.

## Model validation and registry

`src.train` uses a strict chronological 80/20 split. It compares a 24-hour
persistence baseline, independent SARIMAX models, a multi-output
`RandomForestRegressor`, and a multi-output PyTorch LSTM using 24-hour feature
sequences. Each model is scored on 428 validation rows in the committed
`data/model_metrics.json` snapshot. The table shows **RMSE / MAE / R²** in
that order; error units are those of the corresponding output, except wind
direction errors use circular angular differences.

| Output series | 24h Naive Baseline | Random Forest | LSTM | SARIMAX |
| --- | --- | --- | --- | --- |
| AQI | 42.4733 / 33.3668 / 0.3429 | 56.8473 / 47.4213 / -0.1772 | 234.8106 / 228.9211 / -19.0841 | 136.8164 / 115.5803 / -5.8186 |
| Temperature | 0.8134 / 0.5918 / 0.9521 | 1.0730 / 0.7871 / 0.9166 | 16.5062 / 16.1064 / -18.7437 | 11.3089 / 10.1379 / -8.2678 |
| Precipitation | 0.1085 / 0.0182 / -0.7198 | 0.1014 / 0.0448 / -0.5014 | 0.1324 / 0.0775 / -1.5601 | 0.0834 / 0.0107 / -0.0169 |
| Rain probability | 19.3347 / 3.7383 / -0.6383 | 15.2945 / 7.5316 / -0.0251 | 15.2475 / 2.6586 / -0.0188 | 15.2854 / 2.3364 / -0.0239 |
| Humidity | 5.8575 / 4.1005 / 0.8545 | 7.0934 / 5.3458 / 0.7866 | 72.3590 / 70.7132 / -21.2101 | 60.2302 / 53.4978 / -14.3884 |
| UV index | 0.0160 / 0.0098 / 0.9999 | 0.0300 / 0.0165 / 0.9998 | 2.2998 / 1.5299 / -0.1694 | 0.0465 / 0.0249 / 0.9995 |
| Wind speed | 2.3012 / 1.8332 / -0.4723 | 2.0821 / 1.6944 / -0.2054 | 2.4369 / 1.9025 / -0.6512 | 3.7138 / 3.1688 / -2.8349 |
| Wind direction | 82.2824 / 64.9603 / -0.6322 | 80.3848 / 65.6899 / -1.1013 | 84.8287 / 72.4936 / -2.2569 | 111.6101 / 96.1892 / -0.6612 |

The committed winner is `24h Naive Baseline` for
`agentweather_best_model`, Hopsworks registry version 1, with recorded
`validation_rmse=19.1484`. Promotion compares the unscaled mean RMSE across
the eight output series; because the series have different units and ranges,
this aggregate is scale-dominated and should not be read as a unitless
quality score. Several negative R² values in the snapshot indicate that the
corresponding model did not beat a constant-mean reference on those validation
series. The displayed per-output values are more informative than the
cross-output mean.

The training step registers a newly winning family only when its average
validation RMSE improves on the current registered model. The registry
manifest is mirrored in `data/model_registry.json`; the model artifact itself
is generated under ignored `artifacts/` and stored in Hopsworks for shared
serving.

## LangGraph agents, alerts, and drift

The compiled graph runs four nodes in sequence:

1. **Forecast:** loads recent features and the selected local/registered model,
   predicts the next 24 hourly target times, writes the ledger to
   `data/forecast_ledger.json`, and upserts `forecast_ledger` in Hopsworks.
2. **Alert:** evaluates deterministic hazards and writes audience-specific
   alerts to `data/alerts.json`. Groq may phrase guidance for General Public,
   Sensitive Groups, and Outdoor Workers.
3. **Weather report:** runs at approximately 06:00 Asia/Karachi or when a new
   hazard is detected, then writes `data/news_report.json`.
4. **Drift:** compares the newest 24 hours with historical feature
   distributions and checks recent forecast errors. Events can request a
   daily retraining workflow dispatch.

Hazard boundaries are: AQI `>150`; temperature `>=40 °C` or `<=4 °C`;
precipitation `>10 mm`; rain probability `>70%`; humidity `>85%` or `<20%`;
UV index `>=8`; and wind speed `>40 km/h`. Wind direction has no independent
hazard threshold.

Data drift uses both the Kolmogorov–Smirnov statistic and population stability
index (PSI), each with threshold `0.20`; a score must be greater than the
threshold to trigger retraining. Model drift compares recent forecast-ledger
RMSE with `1.25 ×` that series' validation RMSE. The ledger only supports a
check when forecast target timestamps can be joined to actual observations.
Drift records are kept in `data/drift_logs.json` and the bounded
`data/drift_history.json` snapshot, and are written to the Hopsworks
`drift_logs` Feature Group.

When `GROQ_API_KEY` is configured, agents try `openai/gpt-oss-120b` and then
`openai/gpt-oss-20b`. If both calls fail, deterministic text is used. Without
a Groq key, deterministic text is used without making or logging an LLM call.
Attempted calls record timestamp, agent, prompt, response or error, latency,
model, and status in `data/llm_logs.json` and the Hopsworks
`agent_call_logs` Feature Group.

### Committed dashboard-cache snapshot

The `data/dashboard_cache.json` snapshot was updated at
`2026-12-13T12:00:53Z` and contains:

| Cache field | Snapshot |
| --- | ---: |
| Forecast records | 192 (24 target hours × 8 outputs) |
| Audience alert records | 3 |
| Drift-history records | 500 |
| LLM call records | 28 (26 successful, 2 failed) |
| Latest report | Groq, `2026-12-11T19:10:44Z` |

The cache and model results are committed data, so these figures describe the
repository snapshot at report generation and change as scheduled workflows
publish new artifacts.

## Operational notes

- Required shared persistence is configured with `HOPSWORKS_API_KEY` and
  `HOPSWORKS_PROJECT`; `HOPSWORKS_HOST` defaults to
  `eu-west.cloud.hopsworks.ai`.
- OpenWeatherMap and AQICN failures fall back to Open-Meteo. If all live
  providers fail or leave required fields missing, ingestion fails rather than
  silently publishing a successful-looking empty forecast.
- GitHub Actions use `contents: write` to commit artifacts. Drift dispatch
  uses `GH_PAT`; `GH_REPO` is derived from the workflow repository context.
- The Vercel frontend reads public repository artifacts directly and should
  not contain service credentials. Configure Vercel with `frontend` as the
  project root, `npm run build` as the build command, and `dist` as output.
- Keep generated CSV history, caches, virtual environments, and model files
  out of Git. The JSON files under `data/` are intentional tracked outputs.

For setup commands, workflow schedules, and the repository tree, see
[README.md](README.md).
