# AgentWeather: Project Report

**Author:** Abdul Moiz Muhammadi &nbsp;|&nbsp; **City:** Karachi, Pakistan &nbsp;|&nbsp; **Repository:** `https://github.com/ABDULMOIZMUHAMMADI/AgentWeather` &nbsp;|&nbsp; **Dashboard:** `https://agentweather-abdulmoizmuhammadi.streamlit.app/`


## 1. Overview
AgentWeather forecasts six metrics for Karachi 24 hours ahead (AQI, temperature, precipitation as mm and rain probability, humidity, UV index, wind speed and direction). A GitHub Actions pipeline ingests data every hour into the Hopsworks Feature Store, models are retrained daily and registered in the Hopsworks Model Registry, and four LangGraph agents (Forecast, Alert, Weather Report, Drift) turn the forecasts into alerts, a news-style report and drift monitoring. A Streamlit dashboard shows everything.

## 2. Data sources
| Source | Used for | Role |
|---|---|---|
| Open-Meteo Forecast API (hourly) | temperature, humidity, pressure, precipitation, wind speed/direction, UV index | **Primary**, and the only source with hourly history for the backfill |
| Open-Meteo Air Quality API | US AQI, PM2.5, PM10, NO₂, O₃ | **Primary** |
| OpenWeather (current weather) | weather variables | **Fallback** if Open-Meteo has a gap; cross-check |
| AQICN (nearest station) | AQI | **Fallback** and cross-check against a real monitoring station |

**Fusion strategy: source priority.** The backfill (90 days, 12 Sep 2026 onward) can only come from Open-Meteo, so live data uses Open-Meteo first. Mixing station readings into live rows and model-based values into the training rows would create an artificial shift that the Drift Agent would flag. OpenWeather and AQICN only fill values that Open-Meteo did not return. AQICN pollutant values are sub-indices rather than µg/m³, so they are never mixed into the pollutant columns. Disagreements between sources are printed at each run.

## 3. Imputation (documented strategy)
Implemented in `src/features.py`:
1. The series is re-indexed to a complete hourly grid, so missing hours become explicit NaNs.
2. Missing precipitation is set to 0 (no report means no rain).
3. Other variables use time-based linear interpolation for gaps up to 6 hours, then forward-fill up to 6 hours.
4. Anything still missing gets the column median.
5. An `imputed_flag` column marks every row that contained a filled value, so models and analysis can account for it.

The 90-day Open-Meteo backfill had **no** gaps (0 imputed rows). Gaps come from live API downtime: the hourly job also re-fetches the last 72 hours from Open-Meteo, which fills hours missed because of API or scheduler problems.

## 4. Features and targets
* **Time:** hour, day, month, day of week, sin/cos of hour.
* **Derived:** 6 h and 24 h rolling means (AQI, temperature, humidity, wind), 24 h rain sum, 1 h and 3 h rates of change (AQI, temperature, pressure), 24 h lags, wind direction as sin/cos.
* **Targets:** each observation shifted 24 hours ahead. The newest 24 rows have no target and are used only for forecasting. Rain probability is the event "rain > 0.1 mm/h".

## 5. Exploratory analysis (`eda_output/`)
| Metric | Mean | Notes |
|---|---|---|
| AQI | 93 | 29% of hours above 100, 2.5% above 150; naive R² only 0.32, so the most room to improve |
| Temperature | 27.5 °C | Non-stationary (ADF p = 0.26): Sep to Dec cooling trend; clear daily cycle |
| Humidity | 62% | Strong daily cycle |
| UV index | 1.5 | Zero at night, peaks at midday; naive R² 0.98 |
| Wind | 2.5 m/s | Direction is circular and handled with sin/cos |
| Precipitation | 0.004 mm/h | **Rain in only 0.6% of hours** (dry season), a very imbalanced target |

## 6. Models
All models predict the 24-hour-ahead value. The **naive baseline** is the value observed 24 hours earlier (persistence).

| Family | Model | Notes |
|---|---|---|
| Baseline | Naive (value now = value in 24 h) | Required comparison |
| Statistical | **SARIMAX** (2,0,0)(1,1,0,24) | Seasonal differencing handles the daily cycle and the non-stationary trend. Rolling forecasts use `results.extend()` (no refit per hour). Only for AQI, temperature, humidity, UV, wind speed |
| Classical ML | **Ridge** (alpha by time-series CV) and **Random Forest** (300 trees) | Trained on the *change* from the current value, so the model starts from the naive forecast and learns corrections |
| Deep learning | **LSTM** (TensorFlow/Keras, 64 units, 24 h window) | One multi-output network, trained on the same change targets, early stopping |

**Evaluation:** time-based split, the last 14 days are validation and everything before is training, with a 24-hour gap so training targets do not overlap the validation period. Metrics: RMSE, MAE, R² (circular error for wind direction; ROC-AUC for rain probability when both classes occur).
**Selection:** per metric, the best non-naive model by validation RMSE, then refit on train + validation before registering.
**Registry rule:** a new model replaces the current one only if its **skill = RMSE / naive RMSE** is better. Raw RMSE is not comparable between days because the validation window moves every day, while skill normalises for how hard the window was.
**Explainability:** SHAP (TreeExplainer on the Random Forest) per metric, shown on the dashboard.

**Validation results** (validation window 30 Nov to 14 Dec 2026, 336 hourly rows; training 13 Sep to 29 Nov, 1857 rows; RMSE, lower is better; skill = best RMSE / naive RMSE)

| Metric | Naive RMSE | Ridge | RF | SARIMAX | LSTM | Best model | Skill |
|---|---|---|---|---|---|---|---|
| AQI | 29.74 | **23.06** | 25.16 | 30.65 | 28.04 | Ridge | 0.775 |
| Temperature (°C) | **1.587** | 1.615 | 2.013 | 1.683 | 1.657 | Ridge (naive is better) | 1.018 |
| Precipitation (mm) | 0.029 | **0.022** | 0.024 | n/a | 0.034 | Ridge | 0.749 |
| Rain probability | 0.109 | 0.104 | **0.082** | n/a | 0.107 | Random Forest | 0.753 |
| Humidity (%) | **12.04** | 12.30 | 14.15 | 12.68 | 16.89 | Ridge (naive is better) | 1.021 |
| UV index | 0.209 | 0.209 | 0.216 | **0.181** | 0.226 | SARIMAX | 0.866 |
| Wind speed (m/s) | 0.967 | 0.859 | **0.792** | 0.913 | 0.990 | Random Forest | 0.819 |
| Wind direction (deg, circular) | 66.64 | 65.06 | 66.50 | n/a | **61.52** | LSTM | 0.923 |

Six of eight metrics beat the naive baseline; AQI improves most (about 22%). For temperature and humidity the 24-hour persistence baseline is very hard to beat in this window (strong, regular daily cycle, and a cooling trend that no model had seen in training), and the best model is within about 2% of it. These two models are registered anyway so that every metric has a model, and the Forecast Agent is the place to switch to the naive forecast if their live skill stays above 1. LSTM did not win on most metrics: with about 1,800 training rows, the simpler models generalise better. All eight best models were registered in the Hopsworks Model Registry as `weather_<metric>` (version 1).

## 7. Agents
* **Forecast Agent** forecasts the newest 24 feature rows (24-hour curve) with the best registered model per metric. If a model cannot be loaded it falls back to the naive forecast and logs why. Every forecast goes to the Forecast Ledger (`forecast_ledger`).
* **Alert Agent** applies fixed rules (US EPA AQI, WHO UV, Beaufort wind, heat/cold, rain and humidity thresholds, three severities) to all six metrics. The LLM only writes the wording for three audiences, and the numbers come from the rules. Output is validated (JSON schema, all alerts present, minimum length), otherwise a template message is used.
* **Weather Report Agent** writes one news-style report, daily and after any new alert, with a template fallback.
* **Drift Agent** runs a **KS test** per feature (live 48 h vs training period; threshold 0.5) and compares **recent forecast RMSE with validation RMSE** (threshold 1.5×; 5× for the rain metrics). On drift it logs the event, opens a GitHub issue and triggers `daily_training.yml` through `repository_dispatch`, at most once per 24 hours.
* **State between runs:** each run starts by loading the shared state from the logs (alerts already issued, last report time, last training trigger), so agents do not repeat themselves.

## 8. Issues and fixes
| Issue | Fix |
|---|---|
| Live APIs (OpenWeather/AQICN) and the historical backfill (Open-Meteo) disagreed (AQI 86 vs 162 in one reading; temperature +0.4 °C), which would look like drift | Open-Meteo became the primary source everywhere, with the other two as fallback and cross-check |
| Hopsworks rejected inserts: `humidity`, `wind_deg`, `aqi` were created as `bigint` but later arrived as `double` | Explicit dtype enforcement for every column, and a new feature group version (v3). Log tables use strict schemas as well |
| Writing a feature group from outside Hopsworks failed (`RPC listener disconnected`, HDFS) | Feature groups use `stream=True`, so data goes through Kafka |
| GitHub's cron skipped or delayed runs (only 1 scheduled run in 16 h; after the fix, gaps of several hours still occur on the free plan, so the dashboard's "Last update" can be a few hours old) | Self-healing ingestion (re-fetch the last 72 h each run), so no data is lost; off-peak minutes (:17, :47); two cron entries; `concurrency` guard. Residual limitation: GitHub does not guarantee scheduled runs, so "hourly" is best effort. An external trigger (cron-job.org calling `workflow_dispatch`) would make it reliable |
| TensorFlow does not support the newest Python (3.14) | Project standardised on Python 3.11 |
| Rain in 0.6% of hours, so classification metrics are unstable | Rain probability is evaluated with Brier/RMSE and ROC-AUC only when both classes occur; drift thresholds for rain metrics are wider |
| Temperature and UV are very predictable, so the naive baseline is hard to beat | Models predict the *change* from the current value (starts at naive, improves on it) |
| Normal seasonal change looked like drift (temperature KS about 0.41 against the first threshold of 0.45) | Data-drift threshold set to 0.5, and a 24 h cooldown on retraining triggers |
| LLM output not guaranteed to be valid | JSON mode, schema validation, retries, then template fallback. Every attempt is logged |

## 9. Agent performance
Source: `report/agent_performance.md`, generated by `python src/report_stats.py` from the logs in the Hopsworks Feature Store (snapshot taken on 16 Dec 2026, early in the monitoring period; to be refreshed before submission).

**LLM calls (Groq, `openai/gpt-oss-120b`).** 5 calls were logged: 2 successful (mean latency 1.99 s, p95 2.04 s) and 3 failed, all with HTTP 404 `model_not_found`. Two of these came from the original model `llama-3.3-70b-versatile`, which Groq retired on 16 Aug 2026 (fixed by switching model). The third was a deliberate test with a non-existent model name to prove the failure path. In every failed case the agent retried 3 times, wrote the failure to the failure log and used the template fallback, so a weather report and an alert were still produced and no run crashed.

**Alert quality.** 1 alert was raised (AQI advisory, "Unhealthy for sensitive groups", written by the template fallback). It cannot be verified yet because its predicted peak time had not arrived when the statistics were taken, so precision is still to be reported. One LLM-written report contained a wrong day label ("early Tuesday"); the numbers were correct and a later report was right, which is why the template fallback and schema validation are kept.

**Drift detection.** 97 checks over 4 runs; 28 drift events, all of them data drift (aqi 7, temp 7, wind_speed 7, wind_deg 6, humidity 1) and none model drift. Mean KS scores for aqi, temp and wind were about 0.5 to 0.65 against the 0.5 threshold. Since the training window covers Sep to Dec and the live window is the last 48 h, this mostly reflects the normal day-night and seasonal cycle, so these events are weak evidence of real change. Actions: the first event triggered retraining (`triggered_training`, 4); later events were suppressed by the 24 h cooldown (`alert_only_cooldown`, 12); runs on the laptop without a GitHub token only logged them (`logged_only`, 12). Model drift scores were empty at this time because no forecast had yet reached its target time.

**Forecast accuracy in production.** Not available yet: live RMSE needs forecasts whose target hour has passed. To be added after a few more days of runs.

**Observations.** (1) The fallback path worked in every failure and produced correct text. (2) The data-drift threshold of 0.5 is sensitive for temperature and AQI on a short live window; a longer live window or a per-hour comparison would reduce false drift events. (3) GitHub's scheduled runs are best effort (see section 8), so runs are not always hourly.

## 10. Limitations and future work
* Only about three months of history (Sep to Dec), so seasonal effects (monsoon rain, summer heat) are not learned; AQI is model-based (Open-Meteo) and under-estimated pollution peaks compared with an AQICN station.
* One 24-hour horizon per run (a 24-hour curve is formed from the newest 24 origins).
* More data (a year of backfill), station-based AQI as an extra feature, and probabilistic forecasts would improve rain and AQI.

## How to fill the numbers
1. `python src/training.py` → `training_output/results.csv`, `best_models.csv`, SHAP plots.
2. After a few days of hourly runs: `python src/report_stats.py`.
3. Take dashboard screenshots (Forecast, Agent activity, Drift) for the report.
