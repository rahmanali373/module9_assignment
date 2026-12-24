# Support Ticket Classifier (MLOps & LLMOps, Module 9)
**Author:** Rahman Ali · **Trainee ID:** TRN-2026-000293 · **Batch:** PSEB-FSB-01

A FastAPI service that labels a support message as `billing`, `technical`, `account` or `general`.
All models are local; no API keys are needed. All data is synthetic.

## Setup (Python 3.15)

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS
    pip install -r requirements.txt

## Run everything

    python -m scripts.run_demo

This runs tests, three MLflow runs, the gate, deploy, failed release, rollback, recovery check and
monitoring. Output is saved in `reports/`.

## Run the service

    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs. Endpoints: `GET /health`, `POST /predict` with `{"text": "..."}`.
Invalid input (empty, under 3 or over 1000 characters, missing field) returns 422.

## MLflow

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Each run logs parameters (model type and settings, code commit, data hashes), metrics
(accuracy, macro F1, P95 latency) and artifacts (evaluation report, golden dataset).
The model version stands in for the prompt version, as no LLM is used.

## Versions

| Version | Model | Gate |
|---|---|---|
| 1.0.0 | keyword rules (baseline) | blocked |
| 1.1.0 | TF-IDF + logistic regression (candidate) | passes |
| 2.0.0 | intentionally faulty | blocked |

## Release gate (`gate_config.json`)
Golden set: 24 fixed cases, 6 per class (`data/golden.csv`), separate from the training data.
A candidate needs accuracy >= 0.80, macro F1 >= 0.80 and model P95 latency <= 100 ms.

## Monitoring
Each request is logged to `logs/requests.jsonl` with request ID, version, status and latency.
`scripts/monitor.py` sends 45 requests (24 normal, 16 Roman Urdu, 5 invalid).

| Alert | Condition |
|---|---|
| Error rate | share of 4xx/5xx responses > 5% |
| Latency | P95 > 200 ms |
| Input drift | unknown-word rate > 50% or mean length change > 50% |

Alerts are printed and written to `reports/alerts.log`.

## Rollback
`deploy/current.json` holds the live version and history. The drill forces 2.0.0 past the gate
(simulating a bad manual release), shows the recovery check failing, rolls back to 1.1.0 and
shows the check passing. `MODEL_VERSION` overrides this file if set.

## Layout
`app/` service and models, `scripts/` evaluation, release and monitoring, `tests/` pytest,
`data/` datasets, `reports/` evidence, `screenshots/` screenshots, `.github/workflows/ci.yml` CI.

## Limitations
The datasets are small and synthetic, so scores do not predict real-world performance.
Drift detection is a simple word and length comparison. Rollback assumes a single local instance.
