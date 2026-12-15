# AgentWeather: Karachi 24-hour weather & air-quality forecasting

An end-to-end, serverless ML system that forecasts **six metrics 24 hours ahead for Karachi**: AQI, temperature, precipitation (mm and rain probability), humidity, UV index and wind (speed and direction). A **LangGraph agent layer** turns the forecasts into alerts and a news-style report and watches for data/model drift. Every agent decision is logged.

> **Live dashboard:** `https://agentweather-abdulmoizmuhammadi.streamlit.app/`  
> **Report:** [`report/report.md`](report/report.md)

## Architecture

```
            GitHub Actions (hourly)                                   GitHub Actions (daily + on drift)
 ┌────────────────────────────────────────────┐                    ┌─────────────────────────────────┐
 │ 1. feature_pipeline.py                     │                    │ training.py                      │
 │    Open-Meteo (primary) + OpenWeather/AQICN│                    │  naive | Ridge | RandomForest |  │
 │    (fallback) -> impute -> features -> 24h │                    │  SARIMAX | LSTM  (time split)    │
 │    targets  ──────────────┐                │                    │  best per metric -> Model Registry│
 │ 2. run_agents.py (LangGraph)│               │                    │  SHAP, metrics, reports          │
 │    Forecast -> Alert -> Report -> Drift    │                    └───────────────▲─────────────────┘
 └───────────────────────────┼────────────────┘                                    │ drift-detected
                             ▼                                                     │ (repository_dispatch)
        ┌──────────── Hopsworks Feature Store / Model Registry ────────────┐       │
        │ weather_features | forecast_ledger | agent_call_log | failure_log │───────┘
        │ drift_log | alerts | weather_reports  |  models: weather_<metric>│
        └───────────────────────────────┬───────────────────────────────────┘
                                        ▼
                            Streamlit dashboard (Community Cloud)
```

| Agent | Job |
|---|---|
| **Forecast Agent** | Loads the latest features and the best registered model per metric, forecasts the next 24 h, writes every forecast to the **Forecast Ledger** |
| **Alert Agent** | Fixed threshold rules on all six metrics (`src/alert_rules.py`), then an LLM (Groq) writes messages for the public, sensitive groups and outdoor workers. Template fallback if the LLM fails |
| **Weather Report Agent** | Writes one news-style report from the forecasts and alerts. Runs daily and after a new alert. Template fallback |
| **Drift Agent** | *Data drift* (live vs training features, KS test) and *model drift* (recent forecast error vs validation error). On drift: logs it, opens a GitHub issue and triggers an extra training run (max once per 24 h) |

All logs live in the Feature Store: **Forecast Ledger**, **agent call log** (prompt, response, latency, status), **failure log**, **drift log**, plus alerts and reports.

## Repository layout

```
src/
  feature_pipeline.py   hourly ingestion (self-healing 72h window)       backfill.py   90-day history
  fetch_data.py         source fusion (Open-Meteo > OpenWeather/AQICN)   features.py   imputation + features + targets
  training.py           training pipeline        modeling.py   models, metrics, save/load
  agents.py             the 4 LangGraph agents   run_agents.py hourly agent run
  alert_rules.py        alert thresholds + fallback text    llm.py  Groq wrapper + call logging
  store.py              Hopsworks / local data access       report_stats.py  numbers for the report
  eda.py                exploratory data analysis
dashboard/app.py        Streamlit app
tests/test_agents.py    offline tests (fake LLM, no Hopsworks needed)
.github/workflows/      hourly_pipeline.yml, daily_training.yml
eda_output/, training_output/   plots and metrics used by the dashboard
```

## Setup

1. **Python 3.11** (TensorFlow does not support newer versions yet).
2. Accounts and keys: [OpenWeather](https://openweathermap.org/api), [AQICN](https://aqicn.org/data-platform/token/), [Hopsworks](https://run.hopsworks.ai), [Groq](https://console.groq.com).
3. Create `.env` in the repo root (never commit it):
   ```
   OPENWEATHER_KEY=...
   AQICN_TOKEN=...
   HOPSWORKS_API_KEY=...
   GROQ_API_KEY=...
   ```
4. Install: `pip install -r requirements-train.txt`
5. One-time history load, EDA and first training:
   ```
   python src/backfill.py
   python src/eda.py
   python src/training.py
   ```
6. Try the agents: `python src/run_agents.py` (add `--local --no-llm` to run without Hopsworks/Groq).
7. Dashboard locally: `streamlit run dashboard/app.py`

### GitHub Actions
Add these **repository secrets** (Settings → Secrets and variables → Actions): `OPENWEATHER_KEY`, `AQICN_TOKEN`, `HOPSWORKS_API_KEY`, `GROQ_API_KEY`.

* `hourly_pipeline.yml`: ingestion + agents at :17 and :47 every hour (GitHub's cron can be late or skip a run, so ingestion re-fetches the last 72 h and heals any gaps).
* `daily_training.yml`: daily at 02:40 Karachi time, on manual run, and when the Drift Agent fires a `drift-detected` event. It commits the metrics and SHAP plots back to the repo for the dashboard.

### Deploy the dashboard (Streamlit Community Cloud)
New app → this repo → main file `dashboard/app.py` → *Advanced settings*: Python 3.11, Secrets: `HOPSWORKS_API_KEY = "..."`.

## Tests
```
python tests/test_agents.py
```
Covers the alert rules, LLM success / timeout / invalid-JSON fallbacks, shared state between runs, failure logging, drift detection, the retraining cooldown and the naive-model fallback.
