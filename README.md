# AgentWeather

AgentWeather is a Lahore-focused, 24-hour weather and air-quality forecasting
system created for the **10Pearls SHINE Internship, Cohort 10**. It combines
hourly weather and air-quality data, a Hopsworks feature store and model
registry, four LangGraph agents, scheduled GitHub Actions pipelines, and a
static React dashboard.

**Live dashboard:** [agent-weather.vercel.app](https://agent-weather.vercel.app/)

The dashboard is a Vercel static site. In production it reads public JSON
artifacts from this repository's `main` branch; there is no FastAPI service
deployed on Vercel. FastAPI is retained as a local development API for the
Vite dashboard.

## Forecast coverage

The system forecasts six user-facing metric groups for Lahore, Pakistan
(31.5204° N, 74.3587° E; `Asia/Karachi`) over the next 24 hours at hourly
resolution:

1. Air Quality Index (AQI)
2. Temperature (°C)
3. Precipitation (mm) and rain probability (%)
4. Humidity (%)
5. UV index
6. Wind speed (km/h) and direction (degrees)

The model and forecast ledger represent these groups as eight numeric series:
AQI, temperature, precipitation, rain probability, humidity, UV index, wind
speed, and wind direction. Wind targets are learned as `wind_u`/`wind_v` and
converted back to speed and compass direction for display.

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    OW[OpenWeatherMap current + forecast]
    AQ[AQICN current AQI]
    OM[Open-Meteo weather + air quality]
    OMA[Open-Meteo historical archive]
  end

  subgraph DataAndModels
    FE[Hourly alignment, imputation, feature engineering]
    FS[Hopsworks Feature Store<br/>weather_features v1]
    TRAIN[Daily chronological training<br/>Naive, SARIMAX, Random Forest, LSTM]
    MR[Hopsworks Model Registry<br/>agentweather_best_model]
  end

  subgraph Agents
    GRAPH[Compiled LangGraph]
    F[Forecast agent]
    A[Hazard alert agent]
    W[Weather report agent]
    D[Drift agent]
    GROQ[Groq GPT-OSS models<br/>120B then 20B fallback]
  end

  subgraph Delivery
    ACTIONS[GitHub Actions<br/>hourly + daily]
    JSON[Committed data/*.json artifacts]
    VERCEL[Vercel static hosting]
    UI[React + Vite + Tailwind dashboard]
  end

  OW --> FE
  AQ --> FE
  OM --> FE
  OMA --> FE
  FE --> FS
  FS --> TRAIN
  TRAIN --> MR
  FS --> GRAPH
  MR --> F
  GRAPH --> F --> A --> W --> D
  A --> GROQ
  W --> GROQ
  ACTIONS --> FE
  ACTIONS --> GRAPH
  ACTIONS --> TRAIN
  GRAPH --> JSON
  TRAIN --> JSON
  JSON --> VERCEL --> UI
```

The hourly workflow fetches live data and runs the graph; the daily workflow
ensures training data exists, benchmarks the models, and generates EDA/SHAP
summaries. The workflows serialize writes to `main` and stage all JSON files
under `data/`. Vercel serves the frontend, which fetches the published JSON
files directly from `raw.githubusercontent.com`. A successful artifact commit
also triggers Vercel's normal Git deployment; the dashboard does not require
an API server or expose API credentials.

## Repository layout

```text
.
├── .env.example
├── .github/
│   └── workflows/
│       ├── daily_training.yml
│       └── hourly_pipeline.yml
├── data/
│   ├── .gitkeep
│   ├── alerts.json
│   ├── dashboard_cache.json
│   ├── drift_history.json
│   ├── drift_logs.json
│   ├── eda_shap_summary.json
│   ├── forecast_ledger.json
│   ├── latest_features.json
│   ├── llm_failures.json
│   ├── llm_logs.json
│   ├── model_metrics.json
│   ├── model_registry.json
│   └── news_report.json
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── style.css
├── notebooks/
│   └── 01_eda_and_shap.ipynb
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   └── state.py
│   ├── api.py
│   ├── backfill.py
│   ├── config.py
│   ├── drift_utils.py
│   ├── eda_shap.py
│   ├── fetch_and_features.py
│   ├── hopsworks_utils.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── README.md
├── REPORT.md
└── requirements.txt
```

`data/*.json` files are intentional dashboard and operational artifacts and
are tracked. Generated CSV history, Python/Node/Vite caches, virtual
environments, Vercel local state, and serialized model files under `artifacts/`
are ignored.

## Local setup

Use Python 3.11 and Node.js 20 or newer. From the repository root, create a
virtual environment, install dependencies, and prepare local configuration:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
npm --prefix frontend ci
```

Fill in `.env` as needed. Do not commit it. Hopsworks credentials enable shared
feature-store and model-registry access. OpenWeatherMap and AQICN are optional
live providers because Open-Meteo is the fallback. Groq is optional; the
agents use deterministic text when no LLM response is available. Set
`AGENTWEATHER_DISABLE_WORKFLOW_DISPATCH=1` to prevent local drift checks from
dispatching GitHub Actions.

### Run the data and model pipeline

Run from the repository root after configuring credentials:

```shell
python -m src.backfill --if-needed
python -m src.train
python -m src.eda_shap
python -m src.agents.graph
```

`--if-needed` backfills when there are fewer than 72 labeled hourly rows
available. To force a fresh 90-day Open-Meteo historical backfill, run
`python -m src.backfill` without that flag. Training uses an 80/20 chronological
split and records RMSE, MAE, and R² by family and output series in
`data/model_metrics.json`. The graph writes forecasts, alerts, reports, drift,
and LLM telemetry into `data/`.

### Run the local dashboard

Use two terminals from the repository root:

```shell
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

```shell
npm --prefix frontend run dev
```

Open the Vite URL printed in the second terminal (normally
`http://localhost:5173`). Vite proxies local `/api/*` requests to FastAPI on
port 8000. On non-local hostnames, the frontend instead reads the public JSON
artifacts directly from GitHub.

Run validations with:

```shell
python -m unittest discover -s tests -v
python -m compileall -q src tests
npm --prefix frontend run build
```

## GitHub Actions and Vercel

The workflows are:

- [`hourly_pipeline.yml`](.github/workflows/hourly_pipeline.yml): runs hourly
  at minute 0 UTC and on manual dispatch. It fetches and engineers live
  features, runs the LangGraph agents, then stages all updated `data/*.json`
  files and pushes a commit only when artifacts changed.
- [`daily_training.yml`](.github/workflows/daily_training.yml): runs daily at
  02:00 UTC and on manual dispatch. It ensures sufficient history, trains and
  compares all model families, generates EDA/SHAP output, and commits changed
  JSON artifacts.

Both workflows use a shared non-canceling concurrency group, rebase generated
changes onto the latest `main`, and require `contents: write` permission for
artifact commits. The hourly graph can dispatch daily training on detected
drift.

Configure these **repository Actions secrets**:

| Secret | Purpose |
| --- | --- |
| `HOPSWORKS_API_KEY` | Hopsworks Feature Store and Model Registry access |
| `HOPSWORKS_PROJECT` | Hopsworks project |
| `HOPSWORKS_HOST` | Optional Hopsworks host; defaults to `eu-west.cloud.hopsworks.ai` |
| `OPENWEATHER_API_KEY` | Preferred live weather source; Open-Meteo is the fallback |
| `AQICN_API_KEY` | AQICN observation overlay; Open-Meteo is the fallback |
| `GROQ_API_KEY` | Optional Groq-powered alert/report text |
| `GH_PAT` | Optional token used by drift-triggered workflow dispatch |

Store secret values without surrounding quotation marks. `GH_REPO` is supplied
by the workflow from `github.repository`; set it in local `.env` only when
local GitHub dispatch is desired. GitHub Actions uses its built-in
`GITHUB_TOKEN` with `contents: write` to commit artifacts.

For Vercel, import this repository and set the project **Root Directory** to
`frontend`. Use the Vite build command `npm run build` and output directory
`dist`. No backend URL or API secret is required for the static dashboard; the
artifact repository must remain publicly readable so the browser can fetch
the raw JSON files.

See [REPORT.md](REPORT.md) for measured benchmark results, data handling,
drift behavior, and the current committed telemetry snapshot.
