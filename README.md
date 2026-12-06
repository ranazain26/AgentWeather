---
title: AgentWeather
emoji: 🌦️
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# AgentWeather

Lahore 24-hour forecasting dashboard powered by FastAPI, React, and an
optional LangGraph/Hopsworks agent pipeline. The container listens on port
7860 for Hugging Face Spaces and can also be deployed on Render.

See [REPORT.md](REPORT.md) for the architecture, data handling, model
evaluation, drift behavior, and production checklist. Copy `.env.example` to
`.env` for local secrets.
The training command checks for at least 72 labeled hourly rows and runs the
90-day backfill automatically when the Hopsworks feature group is missing or
does not contain enough training data. The daily workflow performs the same
check before training.

For GitHub Actions, add API credentials as repository secrets using their raw
values without surrounding quotes.

## Local setup

Use Python 3.11 and Node.js 20 or newer:

```shell
pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m src.backfill
python -m src.train
python -m src.eda_shap
python -m src.agents.graph
uvicorn src.api:app --host 0.0.0.0 --port 7860
```

Or build and run the single-container deployment:

```shell
docker build -t agentweather .
docker run --env-file .env -p 7860:7860 agentweather
```
