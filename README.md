# Telco Churn Intelligence — end-to-end ML engineering

A reproducible, local-first portfolio project: train a churn classifier, version it in MLflow, serve predictions through a typed API, persist inference events and delayed labels, and monitor model behavior in a web dashboard.

This is an **independent portfolio implementation using public sample data**, not a Ribbon Communications or Fraunhofer project. Do not describe it as an externally deployed production system.

## Quick start (Python 3.12)

The ZIP contains a trained model and its measured evaluation, so you can run inference immediately. Use only artifacts you trust; the bundled model uses joblib and MLflow uses cloudpickle.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m uvicorn churn.api:app --host 127.0.0.1 --port 8000
```

**Linux/macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m uvicorn churn.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for interactive API documentation.

## Retrain and register

```bash
python -m churn.data
python -m churn.train --trials 12 --tracking-uri sqlite:///mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. The training command compares candidate models, logs metrics/parameters/artifacts and creates a version of the registered model named `telco-churn`. To register the already-trained bundled model without retraining:

```bash
python -m churn.registry --tracking-uri sqlite:///mlflow.db
```

To simulate 100 requests and delayed feedback, run in a second terminal while the API is up:

```bash
python -m scripts.replay_demo --n 100
```

This replays public data and is **not real user traffic**. The resulting feedback metrics may include training examples and are not a second held-out evaluation. Refresh the dashboard's Monitoring tab.

## Docker Compose (optional)

Docker Desktop or Docker Engine with Compose is needed.

```bash
docker compose up --build -d
docker compose ps
```

- Dashboard/API: http://127.0.0.1:8000
- MLflow tracking UI: http://127.0.0.1:5000
- PostgreSQL persists inference events; MLflow uses a separate persistent tracking volume.

From a host virtual environment, register the included artifact into that tracking server:

```bash
python -m churn.registry --tracking-uri http://127.0.0.1:5000
```

Stop with `docker compose down` (data volumes remain). After retraining, restart the API to load the new artifacts. Use `docker compose up --build` after code changes. Set a unique PostgreSQL password and API key in a local .env file if sharing the demo; use a URL-safe password or URL-encode it in the connection string.

**Verification caveat:** the local Python stack, registry, API and replay were executed here. Docker is not installed in the build environment, so Compose/PostgreSQL and the CI workflow have not been executed. They are provided as implementation/configuration, not claimed as independently verified deployment.

## Architecture

```mermaid
flowchart LR
   A[IBM sample CSV] --> B[Validation and stratified split]
   B --> C[Train: preprocessing + five-fold CV]
   C --> D[Logistic regression / RF / HistGB / XGBoost + Optuna]
   D --> E[Select via mean CV PR-AUC]
   E --> F[Validation: choose F2 threshold]
   F --> G[Untouched test evaluation]
   G --> H[Versioned local artifact bundle]
   G --> I[MLflow tracking + registry]
   H --> J[FastAPI prediction service]
   K[Web dashboard] --> J
   J --> L[SQLite or PostgreSQL event store]
   L --> M[Latency, drift and observed-label monitoring]
   M --> K
```

## Actual experiment

Data: IBM's public sample of 7,043 fictional telecom customers. Data access is pinned by SHA-256; the raw CSV is fetched from the original IBM repository and is not redistributed with this ZIP. See `data/README.md`.

- Random seed 42; stratified 60/20/20 train/validation/test.
- Split sizes: 4,225 / 1,409 / 1,409.
- Median numerical imputation, scaling, one-hot categorical encoding fitted within each training fold.
- No customer ID in the features.
- Mean five-fold average precision (PR-AUC summary) selects the model. Optuna uses 12 XGBoost trials.
- Threshold selected from a grid on validation data using F2, emphasizing recall.
- Final untouched test results:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8464 |
| Average precision | 0.6665 |
| Precision | 0.4488 |
| Recall | 0.8904 |
| F1 | 0.5968 |
| F2 | 0.7440 |
| Accuracy | 0.6806 |
| Brier score | 0.1349 |
| Threshold | 0.15 |

The low threshold is deliberate: it catches 333 of 374 observed churn cases, but flags 409 of 1,035 non-churn cases. This is a trade-off, not an unconditional improvement. A real team would choose the operating point using retention costs, expected customer value and campaign capacity. No outcome improvement or savings is claimed. Compare the default 0.5 threshold in `artifacts/metrics.json`.

Mean CV average precision: logistic regression 0.6665, random forest 0.6686, histogram gradient boosting 0.6394, XGBoost 0.6788. Model selection and threshold tuning do not touch the test split.

The cohort diagnostic reveals a notable failure: the model misses all nine test churn cases on two-year contracts; the count is small. This is a useful candidate for error analysis, not a basis for a statistical fairness conclusion. The sample contains age-band and gender features, so any real adoption would require a review of whether they are appropriate and necessary, and an evaluation of subgroup outcomes. The probabilities are not separately calibrated.

## Runtime monitoring

- Stores anonymous prediction IDs, feature values, model version, model output and inference latency.
- Computes latency p95, prediction rate and mean probability within the latest 1,000 predictions for the current model.
- Calculates feature population stability index (PSI) relative to training distributions. Uses fixed numerical bins, explicit missing/unknown categories, smoothing and a minimum of 50 requests. PSI is a heuristic signal rather than proof of concept drift.
- Outcome labels are optional and can be added later. When both classes occur among labeled events, observed performance appears separately.
- A 100-request simulated replay was executed against Uvicorn; results are in `artifacts/simulated_replay.json`. These latency measurements are specific to the test environment.
- No external cloud deployment, sustained load testing, user authentication beyond an optional shared API key, automatic retraining, or production rollback workflow is claimed. No real personal information should be entered. Any external deployment needs secrets management, TLS, stronger auth, rate limits, privacy review, and retention policies.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Model version and database connectivity |
| GET | /api/schema | JSON schema and fictional example |
| GET | /api/model | Evaluation and model metadata |
| POST | /api/predict | Validated customer attributes to probability, class and prediction ID |
| PUT | /api/feedback/{prediction_id} | Record the actual binary churn outcome |
| GET | /api/monitor | Current-model monitoring |
| GET | /docs | OpenAPI interactive docs |

The API binds to loopback in the quick start. Set `CHURN_API_KEY` to require the X-API-Key header on prediction, feedback and evaluation/monitoring endpoints.

## Testing

```bash
python -m pytest -q
```

Tests cover model loading, API schema, end-to-end prediction/feedback, missing data, invalid fields, unknown IDs, API-key authorization, drift and holdout metric consistency. The GitHub Actions workflow runs tests, builds the Docker image and exercises its health check when pushed to a GitHub repository.

## Repository

```
churn/
  schema.py      # typed shared feature contract
  data.py        # download, integrity and data validation
  train.py       # preprocessing, CV, tuning, evaluation, threshold
  registry.py    # experiment tracking and model registration
  drift.py       # distribution baselines and PSI
  store.py       # SQLite and PostgreSQL event stores
  api.py         # FastAPI serving and monitoring
web/index.html   # responsive dashboard
scripts/replay_demo.py
tests/
artifacts/       # trusted model, metrics, reference distributions and replay report
Dockerfile
compose.yaml
.github/workflows/ci.yml
```

## What to improve next

- Calibrate probability on a separate validation partition and evaluate calibration error.
- Compare a cost-based decision threshold against F2.
- Add feature attribution and tests for temporal or external data shift.
- Add safe input-consistency checks for incompatible telecom services.
- Run the PostgreSQL/Compose stack and actual CI on the target machine.
- Deploy to a suitable cloud environment with proper security and monitor representative load.

## Cloud deployment on Render (free-tier portfolio)

The `render.yaml` Blueprint and `Dockerfile.render` define a single-worker, inference-only web service in Frankfurt. Training/MLflow dependencies are excluded from the runtime image. The original Dockerfile and Compose stack remain for local development.

1. Push the repository to GitHub. Do not commit `.env`, credentials, raw CSV or local databases.
2. In Neon, create a free PostgreSQL project in a nearby European region. Copy its pooled connection URI with TLS (`sslmode=require`). Keep it private.
3. In Render, create a Blueprint from the GitHub repository. Set the required `DATABASE_URL` secret to the Neon connection URI; leave plan Free. No paid resources are declared. The service listens on the platform's PORT. Platform health check `/live` verifies app readiness without polling the database; `/health` checks the database on demand.
4. Open the public HTTPS URL and verify predictions, feedback, and monitoring. The public demo requires PostgreSQL, limits concurrent connections and allows 30 write requests per minute per process (best-effort, not distributed abuse protection). Do not provide personal data. Feedback is user-entered and unverified. Keep the demo private or disable it if abuse occurs.
5. Create/connect a DagsHub repository. Set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in your local terminal as environment variables (use a DagsHub token as password); never commit the token. Run `python -m churn.registry --tracking-uri https://dagshub.com/<owner>/<repo>.mlflow`. Verify the run and registry in DagsHub. If the hosted registry rejects the installed MLflow client, check its supported version before changing dependencies.
6. Render is configured to auto-deploy after CI checks pass. Confirm the settings and actual GitHub check results; the first deployment may require a manual deploy. Check the service's `/health` endpoint and logs after deployment.

Free hosting sleeps after inactivity; no guaranteed availability. This cloud configuration is provided for deployment and does not mean an external deployment has already been completed. Do not publish real customer data or secrets. For commercial production, add authenticated users, distributed rate limiting, data retention and stronger validation.
