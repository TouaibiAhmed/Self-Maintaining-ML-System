# Self-Maintaining ML System

A local-development MLOps example for serving a customer-churn classifier,
monitoring it, collecting delayed labels, and evaluating retraining candidates
without promoting a model unless every configured quality gate passes.

**Target definition:** `Churn=1` is the positive class.

## Architecture

```mermaid
flowchart LR
    S[Traffic simulator] --> API[FastAPI]
    API --> DB[(PostgreSQL)]
    API -->|predictions + model version| DB
    S -->|delayed labels keyed by prediction_id| L[Label delivery]
    L --> DB
    DB --> M[Monitoring job]
    M -->|metrics and alerts| P[Prometheus / Alertmanager]
    P --> G[Grafana]
    P --> R[Alert receiver]
    R --> AF[Prefect retraining flow]
    DB --> T[Train, evaluate, quality gates]
    T -->|register candidate| ML[MLflow]
    T -->|promote only after all gates| ML
    ML -->|approved alias| API
```

The `core` profile runs PostgreSQL, migrations, MLflow, baseline initialization,
and the API. The `full` profile adds monitoring, Prometheus, Grafana,
Alertmanager, the alert receiver, and Prefect. Compose healthchecks gate startup;
the API and monitor run as containers, not host processes.

## Prerequisites and fresh clone

- Windows 10/11 with Docker Desktop using the Linux container engine and Docker
  Compose v2.
- Git and Python 3.11 for local scripts and tests.
- The Telco churn CSV described below for baseline initialization.

Clone and enter the repository in PowerShell:

```powershell
git clone https://github.com/TouaibiAhmed/Self-Maintaining-ML-System.git
Set-Location Self-Maintaining-ML-System
```

Create a local Python environment if you will run host-side scripts or tests:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python --version
```

The displayed Python version should be 3.11.x. The pinned dependencies are in
`requirements.txt`.

### Dataset source and license

The baseline expects the IBM Telco Customer Churn CSV at
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The repository does not include
the dataset. Its exact upstream source and redistribution license are not
verified here; obtain it only from a source whose terms you have checked, and
do not commit or redistribute it without permission. `data/raw/` is ignored by
Git and excluded from the Docker build.

The CI job uses a deterministic synthetic Telco-shaped dataset instead. To
create the same kind of **test-only** data in a fresh local checkout, run:

```powershell
python tests\fixtures\create_synthetic_raw.py
```

The script refuses to overwrite an existing dataset. Synthetic data is not
evidence of real-world model performance.

## Configure `.env` and start Core

Copy the placeholder template and edit it locally. Replace the development
passwords and keys with values appropriate for your machine; never commit
`.env`.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `POSTGRES_PASSWORD` and `GRAFANA_ADMIN_PASSWORD` before starting the full
profile. The Prefect server keeps its history in a `prefect` database on the
same PostgreSQL server and needs no extra secrets. These are
runtime settings, not image build arguments. `MLFLOW_SERVER_ALLOWED_HOSTS`
defaults to the exact local Compose and browser hostnames needed by MLflow.

Start the core services:

```powershell
.\scripts\dev.ps1 up-core
docker compose --profile core ps
```

Baseline initialization requires the CSV at the path above. PostgreSQL must
become healthy, migrations must complete, and MLflow must be healthy before the
one-shot initializer trains/registers the baseline and sets the initial
champion if none exists. The API starts only after initialization completes.
For Compose configuration inspection, select a profile explicitly:

```powershell
docker compose --profile core config
```

With no profile selected, Compose intentionally shows no active services.

Check the API from PowerShell:

```powershell
curl.exe -i http://127.0.0.1:8000/health
curl.exe -i http://127.0.0.1:8000/ready
curl.exe -i http://127.0.0.1:8000/model-info
curl.exe -i http://127.0.0.1:8000/metrics
```

`/health` is a liveness check; `/ready` also requires a loaded model and a
reachable database. `/model-info` reports the active version and source.
`/metrics` exposes the API's Prometheus metrics.

## First prediction and API endpoints

Send a complete feature row to `/predict`:

```powershell
$prediction = @'
{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":55.5,"TotalCharges":666.0}
'@
$prediction | curl.exe -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  --data-binary '@-'
```

The response contains `prediction_id`, `predicted_class` (`0` or `1`),
`probability`, and `model_version`. The prediction event is stored with the
version that served the request when database logging succeeds.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Process liveness |
| `GET /ready` | Model and database readiness |
| `GET /model-info` | Active version, source, schema hash, and threshold |
| `POST /predict` | Validate features and return a churn prediction |
| `GET /metrics` | API Prometheus metrics |

## Simulator, monitoring, and retraining

With Core running, replay traffic through the API and deliver the simulator's
delayed labels:

```powershell
python simulator\replay.py --scenario baseline --n-rows 1500 --rate 40 --seed 42
python simulator\replay.py --scenario concept_drift --n-rows 1500 --rate 40 --seed 43
python simulator\deliver_labels.py --min-age-minutes 0
```

The simulator stores pending labels keyed by prediction ID; delivery joins
them to persisted prediction events. These labels are simulated, not verified
business outcomes.

Start the full profile to run continuous monitoring and the dashboards:

```powershell
.\scripts\dev.ps1 up-full
docker compose --profile full logs -f monitor
```

Monitoring evaluates labeled rows only and reports their sample count. Drift
alone starts an investigation and evidence collection; it does not start
training or deploy a model. A firing measured-degradation alert needs at least
`MIN_LABELS` labeled rows and sufficient new labels. Scheduled/manual runs
also require the configured new-label minimum. Cooldown and all quality gates
still apply.

Run manual retraining from the API container after enough new labels have been
delivered:

```powershell
docker compose --profile core exec api python -m app.training.run_retraining --trigger manual
```

The candidate and champion are evaluated on the same time-aware holdout.
Promotion requires all gates, including the F1/recall policy, the bootstrap
interval, Contract-segment safety, artifact smoke test, and reproducibility
metadata. Rejected candidates do not change the champion. The `full` profile
also serves the Prefect retraining flow for scheduled and eligible alert-triggered runs.

## Experimental evaluation

Run experiments from the repository root with the Python 3.11 environment
active, the `.env` host database/MLflow URLs configured, and the Core profile
healthy (`.\scripts\dev.ps1 up-core`). The runner uses the existing API,
simulator, label delivery, monitor, and retraining workflow. It replays 1,500
synthetic rows at 40 requests/second per repetition and saves each measured
result as `docs/results/<unique-run-id>.json`. The exact sampled feature/label
snapshot is also retained under `data/processed/experiments/` and identified
by its SHA-256 in the result.

```powershell
python scripts\run_experiment.py --experiment A --seed 42 --repetitions 3
python scripts\run_experiment.py --experiment B --seed 42 --repetitions 1
python scripts\run_experiment.py --experiment C --seed 42 --repetitions 1
python scripts\run_experiment.py --experiment D --seed 42 --repetitions 1
python scripts\run_experiment.py --experiment E --seed 42 --repetitions 1
python scripts\run_experiment.py --experiment F --seed 42 --repetitions 1
python scripts\run_experiment.py --experiment G --seed 42 --repetitions 1
```

`--experiment all` runs A to G in order. Every result is also logged as a run in
the MLflow experiment `churn-system-experiments` (metrics, thresholds as
parameters, and the result JSON as an artifact) and is listed on the demo UI's
**Experiment results** page. The JSON file stays the source of truth: if MLflow
is unavailable the result is still saved, and
`python scripts\experiment_tracking.py` copies any saved results that MLflow is
missing. Inside the full stack, the same command can run in the demo UI
container:

```powershell
docker compose exec -e COOLDOWN_HOURS=0 -e EXPERIMENT_API_URL=http://api:8000 demo-ui python scripts/docker_entrypoint.py scripts/run_experiment.py --experiment all --seed 42 --repetitions 3
```

After running experiments, generate the report and figures with:

```powershell
python scripts\make_report.py
```

The generator reads only `docs/results/*.json`, writes
`docs/experiment-results.md` and figures under `docs/figures/`. Missing result
files or measurements are reported as `not measured`; it does not fill gaps
with estimates.

Experiment A measures baseline drift alerts; B applies feature drift without
changing labels; C applies synthetic concept drift and only attempts
retraining if labeled performance actually declines; D exercises ordinary
gated retraining; E evaluates a constant-negative candidate against the real
holdout; F injects training, registry, artifact, and schema failures in
process without stopping services; and optional G sends invalid requests to
measure API error responses. Drift alone never starts training. The runner uses
the configured cooldown, so with the default 24 hours retraining attempts after
a recent non-failed run are recorded as skipped. To measure D, E and F back to
back, set `COOLDOWN_HOURS=0` on the experiment process only (the running stack
keeps its own value); every result and MLflow run records the cooldown used.

Results include seeds, Git revision, data hashes, configured thresholds,
champion versions, monitoring/retraining IDs, event and label counts,
label coverage, gate outcomes, and measured time intervals. Unavailable
measurements are `null`; the runner does not infer a result from drift or
training accuracy. Labels are delivered immediately by the simulator, so
label timing is not a real-world delay estimate. All scenarios use synthetic
traffic derived from a public dataset and are not evidence of business
improvement.

## Observability and service URLs

All published ports bind to localhost:

| Service | URL |
| --- | --- |
| API | <http://127.0.0.1:8000> |
| Monitor metrics | <http://127.0.0.1:8001/metrics> |
| Grafana | <http://127.0.0.1:3000> |
| Prometheus | <http://127.0.0.1:9090> |
| Alertmanager | <http://127.0.0.1:9093> |
| MLflow | <http://127.0.0.1:5000> |
| Alert receiver health | <http://127.0.0.1:9000/health> |
| Prefect (retraining flow runs) | <http://127.0.0.1:4200> |
| Demo UI (Streamlit) | <http://127.0.0.1:8501> |

Grafana credentials come from `.env`. The receiver stores an alert
before delivery; if Prefect is unavailable, it retains the event and retries
with bounded backoff. The Grafana dashboard displays labeled F1 as `Unknown`
when evidence is unavailable, distinct from a measured low F1.

To stop services while retaining named volumes, run
`.\scripts\dev.ps1 down`. `.\scripts\dev.ps1 reset` runs `docker compose down
-v` and removes persisted databases, registry data, dashboards, and model
artifacts; use it only when that data can be discarded.

## Configuration

Defaults below are from `.env.example`; use the file as the source for the
complete runtime configuration.

| Variable | Default | Purpose |
| --- | --- | --- |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `mlops` / `change-me` / `mlops` | PostgreSQL credentials and database |
| `DATABASE_URL` | `postgresql+psycopg://mlops:change-me@localhost:5434/mlops` | Host-side scripts and tests |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` / `DB_CONNECT_TIMEOUT` | `5` / `10` / `5` | Database connection behavior |
| `MODEL_DIR` | `artifacts/<version>` | Host-side model path; Compose uses `/app/artifacts` |
| `LOG_LEVEL` / `MAX_BODY_BYTES` | `INFO` / `1048576` | API logging and request-size limit |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Host-side MLflow URI |
| `MLFLOW_DOCKER_TRACKING_URI` | `http://mlflow:5000` | Compose-internal MLflow URI |
| `MLFLOW_SERVER_ALLOWED_HOSTS` | `mlflow:5000,localhost:5000,127.0.0.1:5000` | Narrow MLflow host-header allowlist |
| `MODEL_NAME` / `MODEL_ALIAS` | `churn-model` / `champion` | Registry model and approved alias |
| `MODEL_POLL_SECONDS` | `30` | API registry refresh interval |
| `LAST_KNOWN_GOOD_DIR` | `artifacts/last_known_good` | Host-side fallback model directory |
| `PROMOTION_SMOKE_TEST_SECONDS` | `60` | Post-promotion serving check window |
| `MIN_LABELS` | `100` | Minimum labeled sample for measured performance alerts |
| `MIN_NEW_LABELS` / `MIN_PER_CLASS` | `200` / `30` | Retraining data thresholds |
| `GATE_F1_MARGIN` / `GATE_NONINFERIORITY_TOL` | `0.01` / `0.005` | Primary-metric acceptance policy |
| `GATE_RECALL_FLOOR` / `GATE_SEGMENT_MAX_DROP` | `0.60` / `0.05` | Recall and Contract-segment gates |
| `BOOTSTRAP_N` | `1000` | Bootstrap resamples for the F1-difference interval |
| `COOLDOWN_HOURS` | `24` | Minimum interval between eligible retraining runs |
| `MONITOR_WINDOW_SIZE` / `MONITOR_MIN_ROWS` | `1000` / `800` | Monitoring window size and minimum |
| `DRIFT_SHARE_THRESHOLD` | `0.05` | Drift-share alert threshold |
| `MONITOR_INTERVAL_SECONDS` | `300` | Monitor loop interval |
| `RETRAIN_SEED` / `TRAINING_TIMEOUT_SECONDS` | `42` / `900` | Reproducible, bounded training |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | `admin` / `change-me-local-only` | Local Grafana login |
| `DELIVERY_MAX_ATTEMPTS` / `DELIVERY_BASE_DELAY_SECONDS` | `8` / `5` | Alert-to-Prefect delivery retry limit and base delay |
| `RETRAIN_SCHEDULE_CRON` | `0 2 * * *` | Prefect scheduled fallback (UTC) |

Compose's model and database paths are container-specific and are set in
`docker-compose.yml`; the host-side values above are used by local scripts.

## DVC pipeline, notebooks, and environments

- **Reproducible DVC pipeline (`dvc.yaml`, `params.yaml`):** defines
  `prepare` → `train` (including 5-fold `StratifiedKFold` cross-validation) →
  `evaluate` with a local DVC remote configured in `.dvc/config` (`../.dvc_remote`).
  Install training/DVC dependencies with `pip install -r requirements-training.txt`
  and reproduce via `dvc repro` (or run `python scripts/dvc_pipeline.py {prepare,train,evaluate}`).
- **Exploration & CV notebooks (`notebooks/`):**
  - `notebooks/01_eda_churn.ipynb`: dataset audit, missingness, churn rates by
    Contract/InternetService/PaymentMethod, and split rationale.
  - `notebooks/02_baseline_experiments.ipynb`: 5-fold `StratifiedKFold` comparison
    between `LogisticRegression` and `RandomForestClassifier` with optional MLflow logging.
- **Multi-stage Docker targets (`Dockerfile`):** `training` target includes
  `requirements-training.txt` (DVC, pytest, matplotlib), while the default
  `inference` target installs slim `requirements-inference.txt` for serving/monitoring.
- **Environments & CD (`configs/`, `.github/workflows/cd.yml`):**
  `configs/dev.env.example`, `configs/staging.env.example`, and
  `configs/prod.env.example` pair with `docker-compose.staging.yml` and
  `docker-compose.prod.yml`. After CI passes, CD builds and pushes `training`
  and `inference` images to GHCR, smoke-tests `staging`, and gates `prod`
  promotion on the GitHub `production` environment.

## Run tests locally

The integration tests need PostgreSQL, but do not need the API or baseline
initializer. On a fresh checkout, the test-only data generator is used only if
the raw CSV is absent:

```powershell
if (-not (Test-Path data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv)) {
  python tests\fixtures\create_synthetic_raw.py
}
docker compose --profile core up -d postgres
docker compose --profile core run --build --rm migrate
python -m pytest tests/unit tests/integration tests/end_to_end
```

The Python 3.11 verification run for this revision reported `199 passed,
2 skipped`; the MLflow-service integration tests are skipped unless
`MLFLOW_INTEGRATION_URI` is explicitly configured. CI creates a fresh
PostgreSQL 16 service and synthetic CSV for each run.

## Troubleshooting

- **Compose shows no services:** select a profile, for example
  `docker compose --profile core config` or
  `docker compose --profile full config`.
- **Port already in use:** stop the conflicting local service or change the
  corresponding localhost mapping in `docker-compose.yml`. PostgreSQL is
  published on `127.0.0.1:5434`; the API uses `8000`.
- **Core initialization fails:** inspect
  `docker compose --profile core logs migrate mlflow init-model`. Check that
  the raw CSV exists and that the MLflow allowlist includes the internal
  `mlflow:5000` host. A successful first initialization trains/registers the
  baseline if there is no champion.
- **Full profile containers restart or become unhealthy:** the Prefect
  server and worker have explicit memory limits. Increase Docker
  Desktop's available memory or use the smaller `core` profile.
- **WSL/Docker networking or bind mounts fail:** confirm Docker Desktop is
  running Linux containers and WSL 2 integration is enabled for your distro.
  Restart Docker Desktop after changing that setting.
- **Python dependency or interpreter errors:** activate the project `.venv`,
  confirm `python --version` is 3.11.x, then install from
  `requirements.txt`. Do not rely on a separately selected system interpreter.
- **Integration tests cannot connect to PostgreSQL:** start PostgreSQL and
  migrations with `docker compose --profile core up -d postgres migrate`;
  host-side tests use the `DATABASE_URL` port `5434`.

## Limitations

- The initial classifier uses a public Telco churn dataset whose exact
  upstream license and provenance still need verification before
  redistribution.
- Simulator labels are generated ground truth for exercising the workflow;
  they do not represent a real labeling process or production outcomes.
- Synthetic drift tests demonstrate detection behavior, not real-world drift
  or improved business results. No real-business improvement claim is made.
- The project is configured for local Windows/Docker Desktop development; it
  is not a production deployment architecture.
- Real customer data and secrets must not be committed.
