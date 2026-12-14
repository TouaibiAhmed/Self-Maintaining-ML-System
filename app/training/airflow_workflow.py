"""Idempotent, persisted stages used by the Airflow retraining DAG."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID, uuid5

import pandas as pd
import requests
from sqlalchemy import URL, Engine, create_engine, func, select
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from app.core.config import Settings
from app.core.model_loader import ModelStore
from app.db.models import (
    AlertEvent,
    OutcomeLabel,
    PredictionEvent,
    PromotionEvent,
    RetrainingRun,
)
from app.training.data_validation import TrainingFrameReport, validate_training_frame
from app.training.dataset import (
    DatasetSnapshot,
    create_snapshot,
    fetch_eligible_labeled_data,
    split_time_aware,
)
from app.training.evaluate import evaluate_models
from app.training.mlflow_tracking import (
    MlflowTrackingSettings,
    ModelRegistration,
    log_and_register_model,
    log_evaluation_metrics,
    set_decision_tag,
)
from app.training.promote import (
    GateResult,
    active_champion_version,
    apply_gates,
    promote,
    rollback_promotion,
    smoke_test_candidate,
)
from app.training.state import RetrainingState, transition_retraining_run
from app.training.train import train_candidate

logger = logging.getLogger(__name__)
_AIRFLOW_RUN_NAMESPACE = UUID("a0798e51-bb4d-45a9-a06d-6d63c102dd6f")
_FAILED_STATES = (RetrainingState.FAILED_TRAINING.value, "failed", "cooldown_blocked")


class NonRetryableOutcome(RuntimeError):
    """A valid terminal decision that must never consume task retries."""


@dataclass(frozen=True)
class AirflowWorkflowConfig:
    """Runtime paths and gate settings shared by one DAG task."""

    settings: Settings
    artifacts_dir: Path
    snapshot_root: Path
    base_train_path: Path
    seed: int
    training_timeout_seconds: int
    mlflow_settings: MlflowTrackingSettings


def build_runtime(
    *,
    settings: Settings | None = None,
    artifacts_dir: Path | None = None,
    snapshot_root: Path | None = None,
    base_train_path: Path | None = None,
    engine: Engine | None = None,
) -> tuple[AirflowWorkflowConfig, Engine, bool]:
    """Build runtime configuration without reading a host-only .env file."""
    root = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))
    fallback_model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    try:
        champion = active_champion_version(root, fallback_version=fallback_model_dir.name)
    except (FileNotFoundError, ValueError):
        if not fallback_model_dir.is_dir():
            raise
        champion = fallback_model_dir.name

    database_url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "mlops"),
    ).render_as_string(hide_password=False)
    runtime_settings = settings or Settings(
        _env_file=None,
        model_dir=root / champion,
        last_known_good_dir=Path(os.getenv("LAST_KNOWN_GOOD_DIR", str(root / "last_known_good"))),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        max_body_bytes=int(os.getenv("MAX_BODY_BYTES", "1048576")),
        database_url=database_url,
    )
    workflow_config = AirflowWorkflowConfig(
        settings=runtime_settings,
        artifacts_dir=root,
        snapshot_root=Path(snapshot_root or os.getenv("SNAPSHOT_ROOT", "data/processed/snapshots")),
        base_train_path=Path(
            base_train_path or os.getenv("BASE_TRAIN_PATH", "data/reference/reference.parquet")
        ),
        seed=int(os.getenv("RETRAIN_SEED", "42")),
        training_timeout_seconds=int(os.getenv("TRAINING_TIMEOUT_SECONDS", "900")),
        mlflow_settings=MlflowTrackingSettings(
            _env_file=None,
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
            mlflow_experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "customer-churn"),
            model_name=os.getenv("MODEL_NAME", "churn-model"),
            model_alias=os.getenv("MODEL_ALIAS", "champion"),
        ),
    )
    if engine is not None:
        return workflow_config, engine, False
    db_engine = create_engine(
        runtime_settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": runtime_settings.db_connect_timeout},
    )
    return workflow_config, db_engine, True


def airflow_uuid(dag_run_id: str, alert_id: str | None = None) -> UUID:
    """Map an alert UUID directly; otherwise derive a stable ID from Airflow's run ID."""
    if alert_id:
        try:
            return UUID(alert_id)
        except ValueError:
            return uuid5(_AIRFLOW_RUN_NAMESPACE, f"alert:{alert_id}")
    return uuid5(_AIRFLOW_RUN_NAMESPACE, f"dag-run:{dag_run_id}")


def evaluate_trigger_policy(
    *,
    trigger_source: str,
    alertname: str | None,
    alert_status: str | None,
    total_labeled: int,
    new_labeled: int,
    cooldown_active: bool,
    min_labels: int,
    min_new_labels: int,
) -> tuple[bool, str]:
    """Allow measured degradation or sufficiently large scheduled data only."""
    if trigger_source == "alert" and alertname == "DriftDetected":
        return False, "drift_only_collect_evidence"
    if cooldown_active:
        return False, "cooldown_active"
    if trigger_source == "alert":
        if alertname != "PerformanceDegradation" or alert_status != "firing":
            return False, "alert_does_not_authorize_retraining"
        if total_labeled < min_labels:
            return False, "insufficient_labeled_evidence"
        if new_labeled < min_new_labels:
            return False, "insufficient_new_labels"
        return True, "measured_degradation_with_sufficient_labels"
    if trigger_source in {"scheduled", "manual"}:
        if new_labeled < min_new_labels:
            return False, "insufficient_new_labels"
        return True, "scheduled_data_threshold_met"
    return False, "unsupported_trigger_source"


def is_transient_error(error: BaseException) -> bool:
    """Recognize only network and invalidated database connections as retryable."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(
            current,
            (ConnectionError, TimeoutError, requests.ConnectionError, requests.Timeout),
        ):
            return True
        if isinstance(current, DBAPIError) and current.connection_invalidated:
            return True
        if isinstance(current, (OperationalError, InterfaceError)):
            original = current.orig
            sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
            if isinstance(sqlstate, str) and sqlstate.startswith("08"):
                return True
            message = str(original).lower()
            connection_failures = (
                "connection refused",
                "could not connect",
                "connection timed out",
                "connection reset",
                "server closed the connection",
                "network is unreachable",
                "could not translate host name",
                "name or service not known",
            )
            if any(marker in message for marker in connection_failures):
                return True
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return False


def _xcom(context: Mapping[str, Any], task_id: str, key: str = "return_value") -> Any:
    task_instance = context.get("ti") or context.get("task_instance")
    if task_instance is None:
        return None
    return task_instance.xcom_pull(task_ids=task_id, key=key)


def _context_data(context: Mapping[str, Any]) -> dict[str, Any]:
    value = _xcom(context, "check_trigger_and_cooldown", "run_context")
    if not isinstance(value, dict):
        raise RuntimeError("The trigger and cooldown task did not persist its run context.")
    return value


def _details(engine: Engine, run_id: UUID) -> dict[str, Any]:
    with engine.connect() as connection:
        row = connection.execute(
            select(RetrainingRun.details).where(RetrainingRun.run_id == run_id)
        ).first()
    if row is None:
        raise LookupError(f"Retraining run does not exist: {run_id}")
    return dict(row.details or {})


def _saved_step(engine: Engine, run_id: UUID, step: str) -> Any:
    try:
        details = _details(engine, run_id)
    except LookupError:
        return None
    return details.get("airflow", {}).get(step)


def _validate_frame(
    frame: pd.DataFrame,
    settings: Settings,
    previous_run_time: datetime | None,
) -> TrainingFrameReport:
    all_report = validate_training_frame(
        frame,
        settings,
        minimum_rows=1,
        minimum_per_class=1,
        check_class_counts=False,
    )
    new_frame = frame
    if previous_run_time is not None and "label_time" in frame.columns:
        label_times = pd.to_datetime(frame["label_time"], utc=True, errors="coerce")
        new_frame = frame.loc[label_times > previous_run_time].copy()
    new_report = validate_training_frame(new_frame, settings)
    combined_errors = tuple(dict.fromkeys(all_report.data_errors + new_report.data_errors))
    return replace(
        new_report,
        is_valid=not combined_errors and not new_report.minimum_errors,
        data_errors=combined_errors,
        errors=tuple(dict.fromkeys(combined_errors + new_report.minimum_errors)),
    )


def _persist_step(
    engine: Engine,
    run_id: UUID,
    step: str,
    value: Mapping[str, Any],
    *,
    state: RetrainingState | None = None,
    candidate_version: str | None = None,
    dataset_version: str | None = None,
    ended_at: datetime | None = None,
) -> None:
    with engine.begin() as connection:
        row = (
            connection.execute(
                select(RetrainingRun.__table__)
                .where(RetrainingRun.run_id == run_id)
                .with_for_update()
            )
            .mappings()
            .one()
        )
        current_details = dict(row["details"] or {})
        airflow_details = dict(current_details.get("airflow", {}))
        airflow_details[step] = dict(value)
        current_details["airflow"] = airflow_details
        if state is not None and row["state"] != state.value:
            transition_retraining_run(
                connection,
                run_id,
                state,
                details={"airflow": airflow_details},
            )
        values: dict[str, Any] = {"details": current_details}
        if candidate_version is not None:
            values["candidate_version"] = candidate_version
        if dataset_version is not None:
            values["dataset_version"] = dataset_version
        if ended_at is not None:
            values["ended_at"] = ended_at
        connection.execute(
            RetrainingRun.__table__.update().where(RetrainingRun.run_id == run_id).values(**values)
        )


def _transition(
    engine: Engine,
    run_id: UUID,
    state: RetrainingState,
    *,
    details: dict[str, Any] | None = None,
) -> None:
    with engine.begin() as connection:
        row = connection.execute(
            select(RetrainingRun.state).where(RetrainingRun.run_id == run_id)
        ).one()
        if row.state != state.value:
            transition_retraining_run(connection, run_id, state, details=details)


def _previous_run_time(engine: Engine, run_id: UUID) -> datetime | None:
    with engine.connect() as connection:
        value = connection.execute(
            select(RetrainingRun.started_at)
            .where(
                RetrainingRun.run_id != run_id,
                RetrainingRun.state.not_in(_FAILED_STATES),
            )
            .order_by(RetrainingRun.started_at.desc())
            .limit(1)
        ).scalar_one_or_none()
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _labeled_counts(engine: Engine, previous_run_time: datetime | None) -> tuple[int, int]:
    statement = select(func.count(OutcomeLabel.prediction_id)).join(
        PredictionEvent, PredictionEvent.prediction_id == OutcomeLabel.prediction_id
    )
    with engine.connect() as connection:
        total = connection.execute(statement).scalar_one()
        if previous_run_time is None:
            new = total
        else:
            new = connection.execute(
                statement.where(OutcomeLabel.label_time > previous_run_time)
            ).scalar_one()
    return int(total or 0), int(new or 0)


def check_trigger_and_cooldown(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> bool:
    """Persist trigger evidence and return whether downstream tasks should execute."""
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    try:
        dag_run = context.get("dag_run")
        dag_run_id = str(getattr(dag_run, "run_id", context.get("run_id", "")))
        conf = dict(getattr(dag_run, "conf", None) or context.get("conf") or {})
        alert_id = conf.get("alert_id")
        run_type = str(getattr(getattr(dag_run, "run_type", None), "value", ""))
        if alert_id:
            trigger_source = "alert"
        elif run_type == "scheduled" or dag_run_id.startswith("scheduled__"):
            trigger_source = "scheduled"
        else:
            trigger_source = str(conf.get("trigger_source", "manual"))
        run_id = airflow_uuid(dag_run_id, str(alert_id) if alert_id else None)
        existing = _saved_step(db_engine, run_id, "check")
        if existing is not None:
            output = dict(existing)
            if output["allowed"]:
                _transition(db_engine, run_id, RetrainingState.DATA_CHECK)
        else:
            previous_run_time = _previous_run_time(db_engine, run_id)
            total_labeled, new_labeled = _labeled_counts(db_engine, previous_run_time)
            now = datetime.now(timezone.utc)
            cooldown_active = previous_run_time is not None and now - previous_run_time < timedelta(
                hours=runtime.settings.cooldown_hours
            )
            alertname = conf.get("alertname")
            alert_status = conf.get("alert_status")
            if alert_id:
                with db_engine.connect() as connection:
                    alert_row = connection.execute(
                        select(AlertEvent.alertname, AlertEvent.status).where(
                            AlertEvent.id == UUID(str(alert_id))
                        )
                    ).first()
                if alert_row is not None:
                    alertname = alert_row.alertname
                    alert_status = alert_row.status
            allowed, reason = evaluate_trigger_policy(
                trigger_source=trigger_source,
                alertname=alertname,
                alert_status=alert_status,
                total_labeled=total_labeled,
                new_labeled=new_labeled,
                cooldown_active=cooldown_active,
                min_labels=runtime.settings.min_labels,
                min_new_labels=runtime.settings.min_new_labels,
            )
            champion = active_champion_version(
                runtime.artifacts_dir,
                fallback_version=Path(runtime.settings.model_dir).name,
            )
            output = {
                "run_id": str(run_id),
                "trigger_source": trigger_source,
                "alert_id": str(alert_id) if alert_id else None,
                "alertname": alertname,
                "alert_status": alert_status,
                "allowed": allowed,
                "reason": reason,
                "total_labeled": total_labeled,
                "new_labeled": new_labeled,
                "previous_run_time": previous_run_time.isoformat() if previous_run_time else None,
                "champion_version": champion,
            }
            with db_engine.begin() as connection:
                connection.execute(
                    RetrainingRun.__table__.insert().values(
                        run_id=run_id,
                        trigger_source=trigger_source,
                        alert_id=str(alert_id) if alert_id else None,
                        state=RetrainingState.IDLE.value,
                        dataset_version="pending",
                        started_at=now,
                        ended_at=None if allowed else now,
                        details={
                            "state_history": [
                                {"state": RetrainingState.IDLE.value, "at": now.isoformat()}
                            ],
                            "airflow": {"check": output},
                            "trigger_evidence": {
                                "alertname": alertname,
                                "total_labeled": total_labeled,
                                "new_labeled": new_labeled,
                                "decision": reason,
                            },
                        },
                    )
                )
            skipped_state = not allowed
            if skipped_state:
                with db_engine.begin() as connection:
                    connection.execute(
                        RetrainingRun.__table__.update()
                        .where(RetrainingRun.run_id == run_id)
                        .values(state="cooldown_blocked")
                    )
            if allowed:
                _transition(db_engine, run_id, RetrainingState.DATA_CHECK)
            else:
                logger.warning(
                    "airflow_retraining_not_started",
                    extra={
                        "run_id": str(run_id),
                        "trigger_source": trigger_source,
                        "reason": reason,
                        "total_labeled": total_labeled,
                        "new_labeled": new_labeled,
                    },
                )
        task_instance = context.get("ti") or context.get("task_instance")
        if task_instance is not None:
            task_instance.xcom_push(key="run_context", value=output)
        return bool(output["allowed"])
    finally:
        if owns_engine:
            db_engine.dispose()


def fetch_eligible_labeled_data_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Persist labeled input to a shared Parquet file and return only its path."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "fetch")
        if cached is not None and Path(cached["data_path"]).is_file():
            return dict(cached)
        frame = fetch_eligible_labeled_data(engine=db_engine, settings=runtime.settings)
        directory = runtime.snapshot_root / "airflow_runs" / str(run_id)
        directory.mkdir(parents=True, exist_ok=True)
        data_path = directory / "labeled.parquet"
        temporary_path = directory / ".labeled.parquet.tmp"
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, data_path)
        output = {"data_path": str(data_path), "row_count": len(frame)}
        _persist_step(db_engine, run_id, "fetch", output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def validate_data_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Validate labels, persist the report, and fail without retry on rejection."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "validation")
        if cached is not None:
            if not cached["is_valid"]:
                raise NonRetryableOutcome("Labeled training data was rejected.")
            return dict(cached)
        fetch_result = _xcom(context, "fetch_eligible_labeled_data")
        if not isinstance(fetch_result, dict):
            raise RuntimeError("Labeled data path is missing from XCom.")
        frame = pd.read_parquet(fetch_result["data_path"])
        previous_time = (
            datetime.fromisoformat(run_context["previous_run_time"])
            if run_context.get("previous_run_time")
            else None
        )
        report = _validate_frame(frame, runtime.settings, previous_time)
        output = report.to_dict()
        _persist_step(db_engine, run_id, "validation", output)
        if not report.is_valid:
            champion_version = run_context["champion_version"]
            rejected_gates = [
                GateResult(
                    name="data_validity",
                    passed=False,
                    value=report.to_dict(),
                    threshold="valid labeled training frame",
                    reason="; ".join(report.errors),
                ),
                GateResult(
                    name="minimum_data",
                    passed=False,
                    value=report.row_count,
                    threshold=runtime.settings.min_new_labels,
                    reason="Data validation did not pass.",
                ),
            ]
            promote(
                run_id,
                "not-created",
                champion_version,
                rejected_gates,
                artifacts_dir=runtime.artifacts_dir,
                engine=db_engine,
            )
            _transition(
                db_engine,
                run_id,
                RetrainingState.REJECTED_DATA,
                details={"failure_reason": "; ".join(report.errors)},
            )
            _persist_step(
                db_engine,
                run_id,
                "final",
                {"decision": RetrainingState.REJECTED_DATA.value},
                ended_at=datetime.now(timezone.utc),
            )
            raise NonRetryableOutcome("; ".join(report.errors))
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def create_dataset_snapshot_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Create or reuse an immutable content-addressed labeled-data snapshot."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "snapshot")
        if cached is not None:
            return dict(cached)
        validation = _xcom(context, "validate_data")
        if not isinstance(validation, dict) or not validation.get("is_valid"):
            raise NonRetryableOutcome("Snapshot creation requires valid labeled data.")
        fetch_result = _xcom(context, "fetch_eligible_labeled_data")
        frame = pd.read_parquet(fetch_result["data_path"])
        snapshot: DatasetSnapshot = create_snapshot(frame, runtime.snapshot_root)
        output = {
            "dataset_version": snapshot.dataset_version,
            "sha256": snapshot.sha256,
            "row_count": snapshot.row_count,
            "data_path": str(snapshot.data_path),
            "manifest_path": str(snapshot.manifest_path),
        }
        _persist_step(
            db_engine,
            run_id,
            "snapshot",
            output,
            dataset_version=snapshot.dataset_version,
        )
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def train_candidate_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Train once per run using a deterministic candidate version."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "training")
        if cached is not None and Path(cached["artifact_path"]).is_dir():
            return dict(cached)
        snapshot = _xcom(context, "create_dataset_snapshot")
        if not isinstance(snapshot, dict):
            raise RuntimeError("Dataset snapshot output is missing from XCom.")
        frame = pd.read_parquet(snapshot["data_path"])
        train_part, _ = split_time_aware(frame)
        if not runtime.base_train_path.is_file():
            raise FileNotFoundError(f"Base training data is missing: {runtime.base_train_path}")
        base_train = pd.read_parquet(runtime.base_train_path)
        _transition(db_engine, run_id, RetrainingState.TRAINING)
        version = f"airflow-{run_id}"
        candidate = train_candidate(
            train_part,
            base_train,
            seed=runtime.seed,
            artifacts_dir=runtime.artifacts_dir,
            dataset_hash=snapshot["sha256"],
            timeout_seconds=runtime.training_timeout_seconds,
            candidate_version=version,
        )
        output = {
            "candidate_version": candidate["candidate_version"],
            "artifact_path": str(candidate["artifact_path"]),
            "metrics": candidate.get("metrics", {}),
            "metadata": candidate.get("metadata", {}),
        }
        _persist_step(
            db_engine,
            run_id,
            "training",
            output,
            candidate_version=output["candidate_version"],
        )
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def evaluate_candidate_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Evaluate the champion and candidate on the same newest 30% holdout."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "evaluation")
        if cached is not None:
            return dict(cached)
        snapshot = _xcom(context, "create_dataset_snapshot")
        candidate_info = _xcom(context, "train_candidate")
        frame = pd.read_parquet(snapshot["data_path"])
        _, holdout = split_time_aware(frame)
        champion_version = run_context["champion_version"]
        champion = ModelStore(runtime.artifacts_dir / champion_version)
        candidate = ModelStore(candidate_info["artifact_path"])
        result = evaluate_models(
            champion,
            candidate,
            holdout,
            run_id=run_id,
            engine=db_engine,
            bootstrap_n=runtime.settings.bootstrap_n,
            seed=runtime.seed,
        )
        _transition(db_engine, run_id, RetrainingState.EVALUATION)
        _persist_step(db_engine, run_id, "evaluation", result)
        return result
    finally:
        if owns_engine:
            db_engine.dispose()


def apply_quality_gates_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Apply every quality gate and persist an explicit approval decision."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "gates")
        if cached is not None:
            return dict(cached)
        fetch_result = _xcom(context, "fetch_eligible_labeled_data")
        validation_frame = pd.read_parquet(fetch_result["data_path"])
        previous_time = (
            datetime.fromisoformat(run_context["previous_run_time"])
            if run_context.get("previous_run_time")
            else None
        )
        report = _validate_frame(
            validation_frame,
            runtime.settings,
            previous_time,
        )
        snapshot = _xcom(context, "create_dataset_snapshot")
        candidate_info = _xcom(context, "train_candidate")
        evaluation = _xcom(context, "evaluate_candidate_vs_champion")
        gates = apply_gates(
            report,
            evaluation,
            Path(candidate_info["artifact_path"]),
            settings=runtime.settings,
            expected_seed=runtime.seed,
            dataset_hash=snapshot["sha256"],
        )
        output = {
            "approved": all(gate.passed for gate in gates),
            "gate_results": [asdict(gate) for gate in gates],
        }
        _persist_step(db_engine, run_id, "gates", output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def register_candidate_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Register a candidate once, recording rejected candidates without promotion."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "registration")
        if cached is not None:
            return dict(cached)
        candidate_info = _xcom(context, "train_candidate")
        snapshot = _xcom(context, "create_dataset_snapshot")
        validation = _xcom(context, "validate_data")
        evaluation = _xcom(context, "evaluate_candidate_vs_champion")
        gates = _xcom(context, "apply_quality_gates")
        candidate_path = Path(candidate_info["artifact_path"])
        model = ModelStore(candidate_path)
        approved = bool(gates["approved"])
        failed_artifact_gate = any(
            not gate["passed"]
            and gate["name"] in {"artifact_smoke_test", "reproducibility_metadata"}
            for gate in gates["gate_results"]
        )
        decision = (
            "PENDING"
            if approved
            else (
                RetrainingState.REJECTED_ARTIFACT.value
                if failed_artifact_gate
                else RetrainingState.REJECTED_QUALITY.value
            )
        )
        registration = log_and_register_model(
            model=model.active_model,
            feature_schema_path=candidate_path / "feature_schema.json",
            params={
                "seed": runtime.seed,
                "threshold": model.threshold,
                "dataset_version": snapshot["dataset_version"],
            },
            metrics=candidate_info.get("metrics", {}),
            dataset_version=snapshot["dataset_version"],
            git_commit=candidate_info.get("metadata", {}).get("git_commit"),
            validation_report=validation,
            run_id=str(run_id),
            trigger_source=run_context["trigger_source"],
            decision=decision,
            run_name=f"airflow-retraining-{run_id}",
            candidate_version=candidate_info["candidate_version"],
            settings=runtime.mlflow_settings,
        )
        log_evaluation_metrics(
            registration,
            {
                "candidate_metrics": evaluation["candidate"],
                "champion_metrics": evaluation["champion"],
                "paired_f1_difference_ci": evaluation["bootstrap_ci"],
                "candidate_contract_f1": evaluation["segment_f1"]["candidate"],
                "champion_contract_f1": evaluation["segment_f1"]["champion"],
            },
        )
        if approved:
            _transition(db_engine, run_id, RetrainingState.REGISTERED_CANDIDATE)
        else:
            rejected_state = (
                RetrainingState.REJECTED_ARTIFACT
                if failed_artifact_gate
                else RetrainingState.REJECTED_QUALITY
            )
            _transition(db_engine, run_id, rejected_state)
            set_decision_tag(registration, rejected_state.value)
            promote(
                run_id,
                candidate_info["candidate_version"],
                run_context["champion_version"],
                [GateResult(**gate) for gate in gates["gate_results"]],
                artifacts_dir=runtime.artifacts_dir,
                engine=db_engine,
            )
        output = {
            "run_id": registration.run_id,
            "model_name": registration.model_name,
            "model_version": registration.model_version,
            "tracking_uri": registration.tracking_uri,
            "model_alias": registration.model_alias,
            "approved": approved,
            "decision": decision,
        }
        _persist_step(db_engine, run_id, "registration", output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def _registration_from_payload(payload: Mapping[str, Any]) -> ModelRegistration:
    return ModelRegistration(
        run_id=str(payload["run_id"]),
        model_name=str(payload["model_name"]),
        model_version=str(payload["model_version"]),
        tracking_uri=str(payload["tracking_uri"]),
        model_alias=str(payload["model_alias"]),
    )


def promote_if_approved_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Promote an approved candidate once; rejected candidates leave the pointer alone."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "promotion")
        if cached is not None:
            return dict(cached)
        registration_payload = _xcom(context, "register_candidate")
        if not registration_payload["approved"]:
            output = {"promoted": False, "active_champion": run_context["champion_version"]}
            _persist_step(db_engine, run_id, "promotion", output)
            return output
        candidate = _xcom(context, "train_candidate")
        gate_payload = _xcom(context, "apply_quality_gates")
        registration = _registration_from_payload(registration_payload)
        _transition(db_engine, run_id, RetrainingState.PROMOTION)
        result = promote(
            run_id=run_id,
            candidate_version=candidate["candidate_version"],
            champion_version=run_context["champion_version"],
            gates=[GateResult(**gate) for gate in gate_payload["gate_results"]],
            artifacts_dir=runtime.artifacts_dir,
            last_known_good_dir=runtime.settings.last_known_good_dir,
            registration=registration,
            engine=db_engine,
        )
        if result["promoted"]:
            _transition(db_engine, run_id, RetrainingState.SERVING_SMOKE_TEST)
        output = {
            "promoted": bool(result["promoted"]),
            "active_champion": result["active_champion"],
        }
        _persist_step(db_engine, run_id, "promotion", output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def smoke_test_serving_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Smoke-test a promoted artifact and roll back if it cannot serve safely."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "smoke_test")
        if cached is not None:
            return dict(cached)
        promotion_result = _xcom(context, "promote_if_approved")
        if not promotion_result["promoted"]:
            output = {"passed": None, "reason": "candidate_not_promoted"}
            _persist_step(db_engine, run_id, "smoke_test", output)
            return output
        candidate = _xcom(context, "train_candidate")
        registration = _registration_from_payload(_xcom(context, "register_candidate"))
        passed, reason = smoke_test_candidate(Path(candidate["artifact_path"]))
        if not passed:
            rollback_promotion(
                run_id,
                candidate["candidate_version"],
                artifacts_dir=runtime.artifacts_dir,
                last_known_good_dir=runtime.settings.last_known_good_dir,
                registration=registration,
                engine=db_engine,
                reason=reason,
            )
            _transition(
                db_engine,
                run_id,
                RetrainingState.ROLLBACK,
                details={"failure_reason": reason},
            )
            set_decision_tag(registration, RetrainingState.ROLLBACK.value)
        output = {"passed": passed, "reason": reason}
        _persist_step(db_engine, run_id, "smoke_test", output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def record_result_and_notify_task(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Persist the terminal outcome and emit a concise structured notification."""
    run_context = _context_data(context)
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    run_id = UUID(run_context["run_id"])
    try:
        cached = _saved_step(db_engine, run_id, "final")
        if cached is not None:
            return dict(cached)
        with db_engine.connect() as connection:
            row = connection.execute(
                select(RetrainingRun.state, RetrainingRun.candidate_version).where(
                    RetrainingRun.run_id == run_id
                )
            ).one()
        state = RetrainingState(row.state)
        promotion_result = _xcom(context, "promote_if_approved") or {}
        smoke_result = _xcom(context, "smoke_test_serving") or {}
        if state == RetrainingState.SERVING_SMOKE_TEST:
            if not smoke_result.get("passed"):
                raise RuntimeError("A promoted model did not pass its serving smoke test.")
            _transition(db_engine, run_id, RetrainingState.SUCCEEDED)
            state = RetrainingState.SUCCEEDED
        active = active_champion_version(
            runtime.artifacts_dir,
            fallback_version=Path(runtime.settings.model_dir).name,
        )
        output = {
            "run_id": str(run_id),
            "final_state": state.value,
            "active_champion": active,
            "candidate_version": row.candidate_version,
            "promoted": bool(promotion_result.get("promoted")),
        }
        _persist_step(
            db_engine,
            run_id,
            "final",
            output,
            ended_at=datetime.now(timezone.utc),
        )
        logger.info("airflow_retraining_completed", extra=output)
        return output
    finally:
        if owns_engine:
            db_engine.dispose()


def record_failure(
    context: Mapping[str, Any],
    *,
    engine: Engine | None = None,
    config: AirflowWorkflowConfig | None = None,
) -> None:
    """Failure callback records the error and rolls back only completed promotions."""
    runtime, db_engine, owns_engine = (
        build_runtime(engine=engine)
        if config is None
        else (
            config,
            engine,
            False,
        )
    )
    if db_engine is None:
        raise ValueError("An engine is required with an injected workflow configuration.")
    try:
        try:
            run_context = _context_data(context)
        except RuntimeError:
            dag_run = context.get("dag_run")
            dag_run_id = str(getattr(dag_run, "run_id", context.get("run_id", "")))
            conf = dict(getattr(dag_run, "conf", None) or context.get("conf") or {})
            alert_id = conf.get("alert_id")
            run_id = airflow_uuid(
                dag_run_id,
                str(alert_id) if alert_id is not None else None,
            )
            with db_engine.begin() as connection:
                exists = connection.execute(
                    select(RetrainingRun.run_id).where(RetrainingRun.run_id == run_id)
                ).scalar_one_or_none()
                if exists is None:
                    now = datetime.now(timezone.utc)
                    connection.execute(
                        RetrainingRun.__table__.insert().values(
                            run_id=run_id,
                            trigger_source="alert" if alert_id else "scheduled",
                            alert_id=str(alert_id) if alert_id else None,
                            state=RetrainingState.IDLE.value,
                            dataset_version="pending",
                            started_at=now,
                            details={
                                "state_history": [
                                    {
                                        "state": RetrainingState.IDLE.value,
                                        "at": now.isoformat(),
                                    }
                                ],
                                "airflow": {},
                            },
                        )
                    )
            run_context = {"run_id": str(run_id)}
        run_id = UUID(run_context["run_id"])
        exception = context.get("exception")
        reason = (
            f"{type(exception).__name__}: {exception}" if exception is not None else "Task failed."
        )[:1000]
        with db_engine.connect() as connection:
            run = connection.execute(
                select(RetrainingRun.state, RetrainingRun.candidate_version).where(
                    RetrainingRun.run_id == run_id
                )
            ).first()
            promotion_event = connection.execute(
                select(PromotionEvent.decision, PromotionEvent.candidate_version).where(
                    PromotionEvent.run_id == run_id
                )
            ).first()
        if run is None:
            logger.error("airflow_failure_without_retraining_row", extra={"run_id": str(run_id)})
            return
        state = RetrainingState(run.state)
        if promotion_event is not None and promotion_event.decision == "promoted":
            registration_payload = _saved_step(db_engine, run_id, "registration")
            if registration_payload is not None:
                rollback_promotion(
                    run_id,
                    promotion_event.candidate_version,
                    artifacts_dir=runtime.artifacts_dir,
                    last_known_good_dir=runtime.settings.last_known_good_dir,
                    registration=_registration_from_payload(registration_payload),
                    engine=db_engine,
                    reason=f"Airflow task failed: {reason}",
                )
                _transition(
                    db_engine,
                    run_id,
                    RetrainingState.ROLLBACK,
                    details={"failure_reason": reason},
                )
                state = RetrainingState.ROLLBACK
        if state not in {
            RetrainingState.REJECTED_DATA,
            RetrainingState.REJECTED_QUALITY,
            RetrainingState.REJECTED_ARTIFACT,
            RetrainingState.ROLLBACK,
            RetrainingState.SUCCEEDED,
            RetrainingState.FAILED_TRAINING,
        }:
            _transition(
                db_engine,
                run_id,
                RetrainingState.FAILED_TRAINING,
                details={"failure_reason": reason},
            )
        with db_engine.begin() as connection:
            connection.execute(
                RetrainingRun.__table__.update()
                .where(RetrainingRun.run_id == run_id)
                .values(ended_at=datetime.now(timezone.utc), failure_reason=reason)
            )
        logger.error(
            "airflow_retraining_task_failed",
            extra={"run_id": str(run_id), "failure_reason": reason},
        )
    finally:
        if owns_engine:
            db_engine.dispose()
