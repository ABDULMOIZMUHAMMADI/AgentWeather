# Agent performance (auto-generated, source: hopsworks)

## LLM calls

- Total calls: **5**, successful: **2** (40.0%), fallback used: **3**
- Latency of successful calls: mean 1.99s, p95 2.04s

| agent | failed | success |
|---|---|---|
| alert_agent | 1 | 0 |
| report_agent | 2 | 2 |

Failure reasons:

| status | error | count |
|---|---|---|
| failed | NotFoundError: Error code: 404 - {'error': {'message': 'The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.', 'type': 'invalid_request_error', 'code': 'model_not_found'}} | 2 |
| failed | NotFoundError: Error code: 404 - {'error': {'message': 'The model `model-jo-exist-nahi-karta` does not exist or you do not have access to it. Please pass the full model_id including any prefixes.', 'type': 'invalid_request_error', 'code': 'model_not_found'}} | 1 |


## Alert quality

- Alerts raised: **1** (LLM-written: 0, template fallback: 1)

| metric | severity | alerts |
|---|---|---|
| aqi | advisory | 1 |

_(alerts abhi tak verify nahi ho sakte: unka peak time abhi aaya nahi)_


## Drift detection

- Checks logged: **97** over **4** runs; drift events: **28** (data: 28, model: 0)

| drift_type | metric | mean_score | max_score | events |
|---|---|---|---|---|
| data | aqi | 0.622 | 0.624 | 7 |
| data | humidity | 0.487 | 0.572 | 1 |
| data | precip | 0.020 | 0.021 | 0 |
| data | temp | 0.646 | 0.654 | 7 |
| data | uv | 0.119 | 0.119 | 0 |
| data | wind_deg | 0.542 | 0.549 | 6 |
| data | wind_speed | 0.507 | 0.541 | 7 |
| model | aqi | nan | nan | 0 |
| model | humidity | nan | nan | 0 |
| model | precip | nan | nan | 0 |
| model | rain | nan | nan | 0 |
| model | temp | nan | nan | 0 |
| model | uv | nan | nan | 0 |
| model | wind_deg | nan | nan | 0 |
| model | wind_speed | nan | nan | 0 |

Actions taken on events:

| action_taken | count |
|---|---|
| alert_only_cooldown | 12 |
| logged_only (no github token) | 12 |
| triggered_training | 4 |


## Forecast accuracy (live, from the Forecast Ledger)

_(no data yet)_
