# Architecture

## Components, topology, and data flow

The `core` Docker Compose profile contains PostgreSQL 16, the one-shot Alembic
migration service, MLflow, one-shot baseline initialization, and the FastAPI
service. The `full` profile adds the monitor, Prometheus, Grafana, Alertmanager,
the alert receiver, and Prefect. Published ports are bound to `127.0.0.1`;
PostgreSQL and MLflow use named volumes, as do the monitoring services and
model artifacts.

Startup dependencies are health-gated: PostgreSQL must be healthy before
migrations; migrations must complete before MLflow and initialization; MLflow
must be healthy before baseline initialization; and initialization must
complete before the API starts. The full-profile services depend on the API and
their required observability or database services being healthy. Prometheus
scrapes the API and monitoring job by their Compose service names.

The simulator sends validated feature rows to `POST /predict`. The API returns
the prediction and attempts to persist the features, prediction, model version,
request ID, and latency in PostgreSQL. The simulator separately records
delayed labels keyed by `prediction_id`; the delivery script joins those labels
to prediction events and stores them in `outcome_labels`. Monitoring reads the
recent prediction window and computes drift and labeled performance, while
retraining uses eligible labeled events and a time-aware holdout.

## Retraining state machine and failure handling

Every transition is persisted in the corresponding `retraining_runs` row. The
state names are `IDLE`, `DATA_CHECK`, `REJECTED_DATA`, `TRAINING`,
`FAILED_TRAINING`, `EVALUATION`, `REJECTED_QUALITY`,
`REGISTERED_CANDIDATE`, `REJECTED_ARTIFACT`, `PROMOTION`,
`SERVING_SMOKE_TEST`, `ROLLBACK`, and `SUCCEEDED`.

The normal path is data check, training, paired evaluation, artifact and
quality checks, candidate registration, promotion, and the serving smoke test.
Invalid data terminates as `REJECTED_DATA`; training exceptions terminate as
`FAILED_TRAINING`; failed quality or artifact evidence rejects the candidate.
An exception or rejection before promotion leaves the champion unchanged. If
the post-promotion smoke test fails, the previous alias and last-known-good
artifact are restored and the run is recorded as `ROLLBACK`.

Candidates are compared with the champion on the same holdout rows. Promotion
requires every configured gate, including sufficient labeled data, primary
metric evidence, recall, Contract-segment safety, artifact loading, and
reproducibility metadata. Missing or inconclusive evidence is a rejection.
Registration alone does not change the MLflow champion alias or the model
served by the API.

## Prediction event persistence

After FastAPI validates a `CustomerFeatures` request and the loaded `ModelStore`
produces a prediction, the API attempts one transaction that inserts a
`prediction_events` row. The row contains the full validated feature payload,
prediction UUID, predicted class and probability, model version from
`ModelStore`, request ID, event time, and inference latency.

The insert uses a dedicated SQLAlchemy session. It commits only after the row is
added successfully; any SQLAlchemy failure rolls the session back and closes it,
so a failed insert cannot leave partial data.

Database logging is deliberately non-blocking for prediction traffic. If the
insert fails, the API still returns the prediction with HTTP 200, logs the
failure with the request ID, and increments the Prometheus
`prediction_log_failures_total` counter.

`/ready` returns HTTP 503 unless both the model is loaded and `SELECT 1` succeeds
against the configured database engine. `/health` remains a process liveness
check and does not depend on either dependency.

## Registry refresh, fallback, and rollback

The MLflow `MODEL_ALIAS` identifies the approved serving version. Registry
registration by itself never changes the alias or the API's active model.
Promotion updates the alias only after every quality gate passes and copies the
previous model artifact to `LAST_KNOWN_GOOD_DIR`.

At startup the API tries the aliased registry version. If MLflow is unavailable
or the version fails validation, it loads the persisted last-known-good local
artifact and reports `source="local_fallback"` from `/model-info`. The API
checks the alias every `MODEL_POLL_SECONDS`; a changed version is downloaded
to a temporary location, checked against the exact feature schema, and smoke
tested before a single locked reference swap. Refresh failures leave the
currently serving model untouched and increment
`model_refresh_failures_total`.

After observing a new promotion, the API checks database readiness and model
predictions during `PROMOTION_SMOKE_TEST_SECONDS`. A failure in that probation
window restores the previous alias and artifact and marks the promotion event
as `ROLLBACK`. Operators can trigger the same rollback with
`python scripts/rollback.py --reason "..."`. MLflow model aliases are supported
by the pinned MLflow version, so a separate database pointer table is not
needed.

## Prefect orchestration and trigger policy

Prefect 3.6 runs the retraining workflow. The `prefect-server` service (API and
UI on port 4200) stores flow-run history in the PostgreSQL database `prefect`.
The `prefect-worker` service is built from the project's training image, so the
flow calls the application code directly in the same Python environment. It
serves one deployment, `retraining-flow/retraining`, with a nightly cron
schedule (`RETRAIN_SCHEDULE_CRON`, UTC) whose runs carry
`trigger_source=scheduled`, and it executes at most one run at a time.

`workflows/retraining_flow.py` runs eleven ordered Prefect tasks: trigger and
cooldown check, labeled-data fetch and validation, snapshot creation, candidate
training and paired evaluation, quality gates, registration, promotion, serving
smoke test, and final result recording. Each task has a time limit. The stage
logic lives in `app/training/retraining_workflow.py` and does not import
Prefect.

An alert-triggered run uses the alert event UUID as its retraining run ID;
other runs use a stable UUID derived from the Prefect flow-run ID. Stage outputs
and decisions are persisted under `retraining_runs.details.workflow`, so a
retried stage returns its saved result. Candidate directory names are
deterministic per run, MLflow registration is reused on retry, evaluation rows
are replaced idempotently, and promotion remains idempotent by `run_id`.

Only network and database-connection failures are retried (three times, with
30, 60 and 120 second delays); a timed-out stage is not retried. Invalid data
and quality-gate rejection are recorded as terminal decisions, and the flow run
completes with that decision; neither path promotes the candidate. Any other
failure is recorded, rolled back only if a promotion had already completed, and
the flow run is marked failed.

Trigger policy is intentionally conservative:

- `DriftDetected` records the alert and labeled-data evidence in
  `retraining_runs`, logs an investigation warning, and does not start training.
- A firing `PerformanceDegradation` alert can start retraining only when at
  least `MIN_LABELS` total labeled rows and `MIN_NEW_LABELS` new labeled rows
  are available.
- A scheduled fallback run (configured with `RETRAIN_SCHEDULE_CRON`) may start
  only when at least `MIN_NEW_LABELS` new labels are available.
- Cooldown applies to all training-capable triggers. Passing a trigger policy
  only permits evaluation; every promotion quality gate must still pass.

The alert receiver commits the event before contacting Prefect. It looks up
the deployment and creates a flow run with the event UUID as the idempotency
key, so a repeated delivery returns the same flow run; the Prefect flow-run ID
is stored in `alert_events.flow_run_id`. Failed deliveries remain
`pending_delivery` and are retried with exponential backoff; after
`DELIVERY_MAX_ATTEMPTS` they become `delivery_failed` for operator review.

## Delayed labels

### Matching contract

Predictions are matched to true outcomes by `prediction_id`, never by row order.
The label is never sent to the API. The traffic simulator (Part 4) sends a
customer to `POST /predict`, reads `prediction_id` from the response, and
appends one row to `data/processed/pending_labels.csv`:

| column | required | meaning |
| --- | --- | --- |
| `prediction_id` | yes | UUID returned by `/predict` |
| `true_label` | yes | 0 or 1 (1 = churner) |
| `scenario` | no | simulator scenario that produced the row |
| `recorded_at` | no | UTC time the row was written |

`simulator/pending_labels.py` owns this format (`append_pending_label`,
`load_pending_labels`). Rows with an invalid UUID or a label outside {0, 1} are
skipped and counted. If one `prediction_id` appears with two different labels,
it is ambiguous and is not delivered at all.

### Delivery

`simulator/deliver_labels.py --min-age-minutes N [--max M]` selects
`prediction_events` that are at least N minutes old and have no
`outcome_labels` row, keeps those that have a pending label, and inserts them
oldest first (at most M) with `label_source = "simulator"` and
`label_time = now`. The insert uses `INSERT ... ON CONFLICT (prediction_id)
DO NOTHING`, so running the script twice, or two copies at once, never creates
a duplicate and never changes an existing label. The whole run is one
transaction: if it fails, no label from that run is stored.

### Corrections

Each prediction has exactly one final label in `outcome_labels`, and delivery
never overwrites it. If a real outcome is later found to be wrong, a future
version adds a separate `label_corrections` table (prediction_id, corrected
label, reason, corrected_at, source) with one new row per correction. The
original label row stays untouched, so every past metric can still be
reproduced, and readers decide explicitly whether to apply corrections.

### Window queries and labeled metrics

`app/db/queries.py` reads a window of recent predictions
(`get_recent_window`), attaches labels with a SQL join on `prediction_id`
(`get_labeled_events`), and reports label coverage (labeled / total), median
label delay and the age of the latest label (`get_label_stats`). Coverage is
`None`, not 0, for an empty window.

`app/monitoring/labeled_metrics.compute_labeled_metrics` scores the stored
`predicted_class` against `observed_label` on labeled rows only, and always
reports `sample_count`. Below `MIN_LABELS` (default 100) the status is
`"unknown"` and precision, recall and F1 are `None`, never 0.

## Continuous integration

The GitHub Actions workflow runs on pushes and pull requests using Python 3.11
and pinned dependencies. It starts PostgreSQL 16, applies migrations, runs
Ruff lint and format checks, and executes unit and integration tests against
deterministic synthetic test data. It builds the application Docker image but
does not publish images, deploy services, or run model initialization.
