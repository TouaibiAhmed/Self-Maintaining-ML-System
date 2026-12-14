# Self-Maintaining ML System

## Problem statement

Build an MLOps system that serves a customer-churn classifier and safely manages
the model after deployment. The system will record predictions, monitor service
health and input distributions, evaluate performance when delayed labels arrive,
and retrain and promote models only when explicit quality gates pass.

## Target definition

`Churn=1` is the positive class.

## Dataset source and license

The initial dataset is the IBM Telco Customer Churn dataset, commonly available
from public data repositories. The exact source, provenance, and license must be
confirmed before redistribution. **TODO:** document the verified source and
license.

## Success metrics

The primary model metric is F1 for the churn class, evaluated only on rows with
ground-truth labels. Candidate and champion models must be evaluated on the same
holdout sample. The current acceptance policy requires:

- candidate F1 to beat the champion by at least 0.01, or be within 0.005 while
  improving recall;
- candidate recall of at least 0.60;
- at least 200 new labeled rows, with at least 30 from each class;
- a 95% bootstrap interval for the F1 difference that is not entirely below 0;
- no monitored contract-type segment losing more than 0.05 F1.

**TODO:** document baseline target values beyond these acceptance gates.

## Architecture

The planned system separates:

- a FastAPI prediction service;
- request, prediction, label, and event persistence;
- monitoring and drift detection;
- retraining, evaluation, and champion/challenger promotion;
- traffic and delayed-label simulation;
- Prometheus, Grafana, Alertmanager, MLflow, and Docker Compose integration.

The API publishes Prometheus metrics at `http://127.0.0.1:8000/metrics`. The
`full` Compose profile runs the monitoring job and publishes its
drift/performance metrics at `http://127.0.0.1:8001/metrics`; Prometheus
scrapes both services over the Compose network. The Prometheus client
dependency is pinned in `requirements.txt`.

**TODO:** add the finalized component diagram and service configuration.

## How to run

Copy the safe template, replace local-only passwords and keys, and ensure the
ignored source dataset exists at
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\scripts\dev.ps1 up-core
docker compose ps
```

The `core` profile starts PostgreSQL, applies migrations, waits for MLflow,
initializes the baseline only if no champion alias exists, and starts the API
after its dependencies are healthy. Raw data is mounted read-only for that
one-shot initialization; the model artifacts are kept in a named volume.
`.env` is used at runtime and is excluded from the Docker build context.

Verify the API from PowerShell with `curl.exe`:

```powershell
curl.exe -i http://127.0.0.1:8000/health
curl.exe -i http://127.0.0.1:8000/ready
curl.exe -i http://127.0.0.1:8000/model-info
curl.exe -i http://127.0.0.1:8000/metrics
```

Expect HTTP 200 from `/health` (`{"status":"ok"}`), `/ready`
(`{"status":"ready"}`), and `/model-info` (the active model version and
source). `/metrics` should include API request, latency, prediction, and
`model_info` metrics. When running the full profile, monitoring metrics are
available at `http://127.0.0.1:8001/metrics`.

Use the full profile for Prometheus, Grafana, Alertmanager, the monitoring
job, the alert receiver, and Airflow:

```powershell
.\scripts\dev.ps1 up-full
docker compose ps
```

All published service ports bind to localhost. Open Grafana at
`http://127.0.0.1:3000`, Prometheus at `http://127.0.0.1:9090`, Alertmanager
at `http://127.0.0.1:9093`, MLflow at `http://127.0.0.1:5000`, and Airflow at
`http://127.0.0.1:8080`. Use `.\scripts\dev.ps1 down` to stop services while
retaining data. `.\scripts\dev.ps1 reset` removes Compose volumes, including
the database, registry, and model artifacts; use it only when you intend to
delete that persisted state.

The script also provides `test`, `lint`, and `demo` commands. `demo` sends a
small baseline traffic sample to the running API. The baseline uses median
imputation for numeric features, most-frequent imputation and one-hot encoding
for categorical features, and balanced logistic regression. Its validation
split selects the fixed probability threshold; the test split is evaluated
once.

Prometheus scrapes the `api` and `monitor` Compose service names every 15
seconds. The alert rules use `MIN_LABELS=100` and an F1 alert floor of `0.60`;
this is an operational alert threshold, not a promotion decision.
`DriftDetected` starts an investigation and does not deploy a model.

The `.env.example` contains safe local placeholders. Set unique values for
`POSTGRES_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`, `AIRFLOW_ADMIN_PASSWORD`,
`AIRFLOW_FERNET_KEY`, and `AIRFLOW_WEBSERVER_SECRET_KEY` before starting the
full profile. These settings are passed at runtime; they are not copied into
the application image.

### Manual retraining and promotion

The `.env.example` gate values mirror `docs/acceptance_policy.md`. After new
prediction events have received ground-truth labels, run:

```powershell
python simulator\replay.py --scenario baseline --n-rows 1500 --rate 40 --seed 20261213
python simulator\replay.py --scenario concept_drift --n-rows 1500 --rate 40 --seed 20261214
python simulator\deliver_labels.py --min-age-minutes 0
docker compose exec api python -m app.training.run_retraining --trigger manual
```

The replay commands above demonstrate initial data generation; do not replay
the same predictions for subsequent retraining attempts. Future runs require
new labeled predictions from the traffic simulator or production.

The retraining command uses labeled events for candidate training and the
shared evaluation holdout, but it requires the configured minimum number of
newly labeled rows (and per-class minimums) since the last non-failed run. It
checks cooldown before training, validates and snapshots labeled data under
`data/processed/snapshots/<dataset_version>/`, trains a candidate using the
baseline pipeline and a fixed 0.5 threshold, then evaluates the candidate and
current champion on the same untouched holdout. The oldest 70% of labeled
events form the new training part; the newest 30% are reserved as its
time-aware evaluation holdout. Each snapshot's manifest records the Parquet
SHA-256, class counts, row count, and event-time range.
Promotion requires every policy gate to pass, including the paired 95%
bootstrap interval and Contract-segment F1 checks. Every trained candidate is
registered in MLflow and tagged with its final decision; rejected candidates
remain in the registry without changing the `champion` alias. Successful
promotion updates that alias after the quality gates pass. The API then
validates the new artifact before swapping it in and monitors it during the
`PROMOTION_SMOKE_TEST_SECONDS` probation window; failed checks restore the
previous alias and artifact. The run,
evaluations, and decision are also recorded in PostgreSQL, and every
retraining state transition is appended to the run's audit details. This
manual workflow does not use Airflow.

On promotion, the shared model-artifacts volume's champion pointer is atomically
updated and the previous champion is preserved in its last-known-good artifact.
The API polls the MLflow `MODEL_ALIAS` every
`MODEL_POLL_SECONDS` and swaps a new model only after schema and prediction
smoke tests pass. If MLflow is unavailable at startup, the API loads the
persisted last-known-good artifact and reports `source="local_fallback"` from
`/model-info`. To manually restore the previous champion, run:

```powershell
docker compose exec api python scripts/rollback.py --reason "Describe why the current champion is being rolled back"
```

The API automatically rolls back a promoted model if readiness or prediction
smoke checks fail during `PROMOTION_SMOKE_TEST_SECONDS`.

Open these local-only URLs:

- Grafana: <http://127.0.0.1:3000> (credentials from `.env`)
- Prometheus: <http://127.0.0.1:9090>
- Alertmanager: <http://127.0.0.1:9093>
- MLflow: <http://127.0.0.1:5000>
- Alert receiver health: <http://127.0.0.1:9000/health>
- API metrics: <http://127.0.0.1:8000/metrics>
- Monitoring metrics: <http://127.0.0.1:8001/metrics>

The MLflow service stores its SQLite backend and artifacts in separate named
Docker volumes. Set `MLFLOW_INTEGRATION_URI=http://127.0.0.1:5000` before
running `pytest tests\integration\test_mlflow_service.py` to exercise registry
registration and alias behavior against the running service.

### Airflow retraining orchestration

Airflow uses the pinned official `apache/airflow:2.10.5-python3.11` base image,
`LocalExecutor`, and a separate `airflow` database in the existing PostgreSQL
container. The `airflow-database-init` service creates that database even when
the PostgreSQL volume already exists. The webserver, scheduler, and one-time
database initializer share a pinned project image; the application package,
DAGs, data, and artifacts are mounted into the worker environment. The
webserver and scheduler have container memory limits.

Set `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_FERNET_KEY`, and
`AIRFLOW_WEBSERVER_SECRET_KEY` to local-only values in `.env` before startup.
The Airflow UI is <http://127.0.0.1:8080>; login uses the configured admin
username and password. The receiver triggers the internal Airflow REST API,
using each persisted alert event UUID as the DAG run ID. If Airflow is down,
the event remains in `pending_delivery` and the receiver retries with
exponential backoff up to `AIRFLOW_DELIVERY_MAX_ATTEMPTS`.

The DAG is scheduled by `RETRAIN_SCHEDULE_CRON` with catchup disabled and
`max_active_runs=1`. `DriftDetected` records warning/evidence only; it never
starts training. Only a firing `PerformanceDegradation` alert with at least
`MIN_LABELS` labeled rows and `MIN_NEW_LABELS` new rows, or a scheduled run
with enough new labels, may start retraining. Cooldown and all model-quality
gates still apply. Validation failures do not retry, while transient network
and database connection failures do. Candidate registration and promotion
are idempotent by the persisted run ID.

To start just the orchestration services after PostgreSQL and migrations are
ready:

```powershell
docker compose up --build -d airflow-webserver airflow-scheduler alert-receiver
```

In Airflow, open the `retraining_dag` DAG to inspect scheduled and
alert-triggered runs. A completed or skipped trigger decision is recorded in
`retraining_runs`; the Airflow XCom values are limited to small paths,
identifiers, and reports.

The provisioned Grafana dashboard is named **Self-Maintaining ML System**.
The F1 panel displays `Unknown` in neutral gray when labeled performance is
unavailable; measured F1 below the alert floor is colored red. Alertmanager
webhooks are deduplicated and stored in `alert_events`, then delivered to
Airflow using the alert event UUID as the DAG run ID. If Airflow is unavailable,
delivery remains pending and is retried with bounded exponential backoff.

Stop the Compose services with `docker compose down`; named volumes retain
PostgreSQL, Prometheus, Grafana, and Alertmanager data. To remove the persisted
metrics and dashboards, remove those specific named volumes only after deciding
the saved data is no longer needed.

## Limitations

- The initial system is intended for local development on Windows with Docker
  Desktop, VS Code, Git, and Python 3.11.
- Synthetic traffic and injected drift demonstrate behavior but do not prove
  performance on a real production service.
- Kubernetes, GPU workloads, cloud infrastructure, canary rollout, and an
  LLM-based incident agent are outside the first release.
- Real customer PII must not be used.
