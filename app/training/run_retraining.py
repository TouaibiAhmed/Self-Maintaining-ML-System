"""End-to-end, manually triggered candidate retraining workflow."""

from __future__ import annotations

import argparse
import logging
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from sqlalchemy import Engine, or_, select, text

from app.core.config import Settings
from app.core.model_loader import ModelStore
from app.db.models import RetrainingRun
from app.db.session import create_db_engine

from .data_validation import TrainingFrameReport, validate_training_frame
from .dataset import create_snapshot, fetch_eligible_labeled_data, split_time_aware
from .evaluate import evaluate_models
from .mlflow_tracking import (
    MlflowTrackingSettings,
    ModelRegistration,
    get_champion_alias_version,
    log_and_register_model,
    log_evaluation_metrics,
    restore_champion_alias,
    set_champion_alias,
    set_decision_tag,
)
from .promote import (
    GateResult,
    active_champion_version,
    apply_gates,
    promote,
    rollback_promotion,
)
from .state import RetrainingState, transition_retraining_run
from .train import train_candidate

logger = logging.getLogger(__name__)
_RETRAINING_LOCK_ID = 739104227
_FAILED_STATES = (RetrainingState.FAILED_TRAINING.value, "failed", "cooldown_blocked")


@dataclass(frozen=True)
class RunRetrainingConfig:
    artifacts_dir: Path = Path("artifacts")
    snapshot_root: Path = Path("data/processed/snapshots")
    base_train_path: Path = Path("data/reference/reference.parquet")
    training_timeout_seconds: int = 900
    seed: int = 42


@dataclass(frozen=True)
class RetrainingResult:
    run_id: str
    final_state: str
    gates: tuple[dict[str, Any], ...]
    active_champion: str
    skipped: bool = False


def run_retraining(
    trigger_source: str,
    alert_id: str | None = None,
    *,
    settings: Settings | None = None,
    engine: Engine | None = None,
    config: RunRetrainingConfig | None = None,
    data_loader: Callable[[Engine], pd.DataFrame] | None = None,
    trainer: Callable[..., dict[str, Any]] | None = None,
    evaluator: Callable[..., dict[str, Any]] | None = None,
) -> RetrainingResult:
    """Run data checks, candidate training, paired evaluation, gates, and promotion."""
    if not trigger_source.strip():
        raise ValueError("trigger_source must not be empty.")

    runtime_settings = settings or Settings()
    runtime_config = config or RunRetrainingConfig()
    db_engine = engine or create_db_engine(runtime_settings)
    owns_engine = engine is None
    load_data = data_loader or _load_data
    train = trainer or train_candidate
    evaluate = evaluator or evaluate_models
    run_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    state = RetrainingState.IDLE
    gates: list[GateResult] = []
    report: TrainingFrameReport | None = None
    candidate_version: str | None = None
    dataset_version: str | None = None
    champion_version: str | None = None
    registration: ModelRegistration | None = None
    previous_alias_version: str | None = None
    alias_update_attempted = False
    promoted = False
    result: RetrainingResult | None = None

    try:
        skipped, previous_run_time = _create_run(
            db_engine,
            run_id=run_id,
            trigger_source=trigger_source,
            alert_id=alert_id,
            now=now,
            cooldown_hours=runtime_settings.cooldown_hours,
        )
        if skipped:
            champion_version = active_champion_version(
                runtime_config.artifacts_dir,
                fallback_version=Path(runtime_settings.model_dir).name,
            )
            result = _build_result(
                run_id,
                state,
                gates,
                champion_version,
                skipped=True,
            )
            _finish_run(
                db_engine,
                run_id,
                details={"skip_reason": "cooldown_active"},
                ended_at=datetime.now(timezone.utc),
            )
            return result

        champion_version = active_champion_version(
            runtime_config.artifacts_dir,
            fallback_version=Path(runtime_settings.model_dir).name,
        )
        _transition(db_engine, run_id, RetrainingState.DATA_CHECK)
        state = RetrainingState.DATA_CHECK
        frame = load_data(db_engine)
        report = _validate_training_data(frame, runtime_settings, previous_run_time)
        gates = apply_gates(
            data_report=report,
            evaluation=None,
            candidate_artifact=None,
            expected_seed=runtime_config.seed,
            dataset_hash=None,
            settings=runtime_settings,
        )

        if report.data_errors:
            _transition(db_engine, run_id, RetrainingState.REJECTED_DATA)
            state = RetrainingState.REJECTED_DATA
            _record_decision(
                db_engine,
                run_id,
                champion_version,
                gates,
                candidate_version=None,
                artifacts_dir=runtime_config.artifacts_dir,
            )
            _finish_run(
                db_engine,
                run_id,
                details={"validation_report": report.to_dict()},
                ended_at=datetime.now(timezone.utc),
            )
            return _build_result(run_id, state, gates, champion_version)

        minimum_gate = next(gate for gate in gates if gate.name == "minimum_data")
        if not minimum_gate.passed:
            _transition(db_engine, run_id, RetrainingState.REJECTED_DATA)
            state = RetrainingState.REJECTED_DATA
            _record_decision(
                db_engine,
                run_id,
                champion_version,
                gates,
                candidate_version=None,
                artifacts_dir=runtime_config.artifacts_dir,
            )
            _finish_run(
                db_engine,
                run_id,
                details={"validation_report": report.to_dict()},
                ended_at=datetime.now(timezone.utc),
            )
            return _build_result(run_id, state, gates, champion_version)

        snapshot = create_snapshot(frame, runtime_config.snapshot_root)
        dataset_version = snapshot.dataset_version
        train_part, holdout = split_time_aware(frame)
        base_train = pd.read_parquet(runtime_config.base_train_path)

        _transition(db_engine, run_id, RetrainingState.TRAINING)
        state = RetrainingState.TRAINING
        candidate = train(
            train_part,
            base_train,
            seed=runtime_config.seed,
            artifacts_dir=runtime_config.artifacts_dir,
            dataset_hash=snapshot.sha256,
            timeout_seconds=runtime_config.training_timeout_seconds,
        )
        candidate_version = str(candidate["candidate_version"])
        candidate_path = Path(candidate["artifact_path"])
        candidate_store = ModelStore(candidate_path)
        candidate_metadata = candidate.get("metadata") or {}
        registration = log_and_register_model(
            model=candidate_store.active_model,
            feature_schema_path=candidate_path / "feature_schema.json",
            params={
                "seed": runtime_config.seed,
                "classifier": "LogisticRegression",
                "class_weight": "balanced",
                "max_iter": 1000,
                "base_training_rows": len(base_train),
                "new_training_rows": len(train_part),
                "training_artifact_metrics": candidate.get("metrics", {}),
            },
            metrics=candidate.get("metrics", {}),
            dataset_version=dataset_version,
            git_commit=candidate_metadata.get("git_commit"),
            validation_report=report.to_dict(),
            run_id=str(run_id),
            trigger_source=trigger_source,
            decision="PENDING",
            run_name=f"retraining-{run_id}",
            settings=MlflowTrackingSettings(),
        )

        _transition(db_engine, run_id, RetrainingState.EVALUATION)
        state = RetrainingState.EVALUATION
        champion = ModelStore(runtime_config.artifacts_dir / champion_version)
        evaluation = evaluate(
            champion,
            candidate_store,
            holdout,
            run_id=run_id,
            engine=db_engine,
            bootstrap_n=runtime_settings.bootstrap_n,
            seed=runtime_config.seed,
        )
        log_evaluation_metrics(
            registration,
            {
                "holdout_sample_count": evaluation["sample_count"],
                "candidate_metrics": evaluation["candidate"],
                "champion_metrics": evaluation["champion"],
                "paired_f1_difference_ci": evaluation["bootstrap_ci"],
                "candidate_contract_f1": evaluation["segment_f1"]["candidate"],
                "champion_contract_f1": evaluation["segment_f1"]["champion"],
            },
        )
        gates = apply_gates(
            data_report=report,
            evaluation=evaluation,
            candidate_artifact=candidate_path,
            expected_seed=runtime_config.seed,
            dataset_hash=snapshot.sha256,
            settings=runtime_settings,
        )
        failed_gates = [gate for gate in gates if not gate.passed]
        if failed_gates:
            final_state = (
                RetrainingState.REJECTED_ARTIFACT
                if any(
                    gate.name in {"artifact_smoke_test", "reproducibility_metadata"}
                    for gate in failed_gates
                )
                else RetrainingState.REJECTED_QUALITY
            )
            _transition(db_engine, run_id, final_state)
            state = final_state
            _record_decision(
                db_engine,
                run_id,
                champion_version,
                gates,
                candidate_version=candidate_version,
                artifacts_dir=runtime_config.artifacts_dir,
            )
            details = {"validation_report": report.to_dict()}
            tag_error = _try_set_decision_tag(registration, state, run_id)
            if tag_error:
                details["mlflow_decision_tag_error"] = tag_error
            _finish_run(
                db_engine,
                run_id,
                candidate_version=candidate_version,
                dataset_version=dataset_version,
                failure_reason="One or more quality gates rejected the candidate.",
                details=details,
                ended_at=datetime.now(timezone.utc),
            )
            return _build_result(run_id, state, gates, champion_version)

        _transition(db_engine, run_id, RetrainingState.REGISTERED_CANDIDATE)
        state = RetrainingState.REGISTERED_CANDIDATE
        _transition(db_engine, run_id, RetrainingState.PROMOTION)
        state = RetrainingState.PROMOTION
        promotion = promote(
            run_id=run_id,
            candidate_version=candidate_version,
            champion_version=champion_version,
            gates=gates,
            artifacts_dir=runtime_config.artifacts_dir,
            engine=db_engine,
        )
        if not promotion["promoted"]:
            _transition(db_engine, run_id, RetrainingState.ROLLBACK)
            state = RetrainingState.ROLLBACK
            details = {}
            tag_error = _try_set_decision_tag(registration, state, run_id)
            if tag_error:
                details["mlflow_decision_tag_error"] = tag_error
            _finish_run(
                db_engine,
                run_id,
                candidate_version=candidate_version,
                dataset_version=dataset_version,
                failure_reason=promotion.reason,
                details=details,
                ended_at=datetime.now(timezone.utc),
            )
            return _build_result(run_id, state, gates, champion_version)
        promoted = True
        _transition(db_engine, run_id, RetrainingState.SERVING_SMOKE_TEST)
        state = RetrainingState.SERVING_SMOKE_TEST
        serving_ok, serving_reason = _serving_smoke_test(candidate_path)
        if not serving_ok:
            restored_version = rollback_promotion(
                run_id,
                candidate_version,
                artifacts_dir=runtime_config.artifacts_dir,
                engine=db_engine,
                reason=serving_reason,
            )
            promoted = False
            _transition(db_engine, run_id, RetrainingState.ROLLBACK)
            state = RetrainingState.ROLLBACK
            champion_version = restored_version
            details = {}
            tag_error = _try_set_decision_tag(registration, state, run_id)
            if tag_error:
                details["mlflow_decision_tag_error"] = tag_error
            _finish_run(
                db_engine,
                run_id,
                candidate_version=candidate_version,
                dataset_version=dataset_version,
                failure_reason=serving_reason,
                details=details,
                ended_at=datetime.now(timezone.utc),
            )
            return _build_result(run_id, state, gates, champion_version)

        tracking_settings = MlflowTrackingSettings()
        previous_alias_version = get_champion_alias_version(tracking_settings)
        alias_update_attempted = True
        set_champion_alias(registration)
        set_decision_tag(registration, RetrainingState.SUCCEEDED.value)
        _complete_success(
            db_engine,
            run_id,
            candidate_version=candidate_version,
            dataset_version=dataset_version,
            ended_at=datetime.now(timezone.utc),
        )
        state = RetrainingState.SUCCEEDED
        champion_version = candidate_version
        promoted = False
        alias_update_attempted = False
        return _build_result(run_id, state, gates, champion_version)
    except Exception as exc:
        failure_reason = f"{type(exc).__name__} during retraining; candidate was not accepted."
        if promoted and candidate_version is not None:
            try:
                champion_version = rollback_promotion(
                    run_id,
                    candidate_version,
                    artifacts_dir=runtime_config.artifacts_dir,
                    engine=db_engine,
                    reason=failure_reason,
                )
                promoted = False
            except Exception:
                logger.exception("Could not roll back promoted candidate run_id=%s", run_id)
        if alias_update_attempted and registration is not None:
            try:
                restore_champion_alias(registration, previous_alias_version)
                alias_update_attempted = False
            except Exception:
                logger.exception("Could not restore MLflow alias run_id=%s", run_id)
        if report is not None:
            gates = apply_gates(
                data_report=report,
                evaluation=None,
                candidate_artifact=None,
                expected_seed=runtime_config.seed,
                dataset_hash=None,
                settings=runtime_settings,
            )
        logger.exception("Retraining failed run_id=%s", run_id)
        try:
            if state not in (
                RetrainingState.FAILED_TRAINING,
                RetrainingState.REJECTED_DATA,
                RetrainingState.REJECTED_QUALITY,
                RetrainingState.REJECTED_ARTIFACT,
                RetrainingState.ROLLBACK,
                RetrainingState.SUCCEEDED,
            ):
                target_state = (
                    RetrainingState.ROLLBACK
                    if state == RetrainingState.SERVING_SMOKE_TEST
                    else RetrainingState.FAILED_TRAINING
                )
                _transition(db_engine, run_id, target_state)
                state = target_state
            details = {"exception_type": type(exc).__name__}
            tag_error = _try_set_decision_tag(registration, state, run_id)
            if tag_error:
                details["mlflow_decision_tag_error"] = tag_error
            _finish_run(
                db_engine,
                run_id,
                candidate_version=candidate_version,
                dataset_version=dataset_version,
                failure_reason=failure_reason,
                details=details,
                ended_at=datetime.now(timezone.utc),
            )
        except Exception:
            logger.exception("Could not persist failed retraining state run_id=%s", run_id)
        if champion_version is None:
            champion_version = Path(runtime_settings.model_dir).name
        return _build_result(run_id, state, gates, champion_version)
    finally:
        if owns_engine:
            db_engine.dispose()


def _create_run(
    engine: Engine,
    *,
    run_id: uuid.UUID,
    trigger_source: str,
    alert_id: str | None,
    now: datetime,
    cooldown_hours: int,
) -> tuple[bool, datetime | None]:
    with engine.begin() as connection:
        connection.execute(
            text("SELECT pg_advisory_xact_lock(:lock_id)"),
            {"lock_id": _RETRAINING_LOCK_ID},
        )
        previous = connection.execute(
            select(RetrainingRun.started_at, RetrainingRun.run_id)
            .where(
                RetrainingRun.state.not_in(_FAILED_STATES),
                or_(
                    RetrainingRun.state != RetrainingState.IDLE.value,
                    RetrainingRun.ended_at.is_(None),
                ),
            )
            .order_by(RetrainingRun.started_at.desc())
            .limit(1)
        ).first()
        previous_time = previous.started_at if previous else None
        is_cooldown = previous_time is not None and (
            now - _as_utc(previous_time) < timedelta(hours=cooldown_hours)
        )
        connection.execute(
            RetrainingRun.__table__.insert().values(
                run_id=run_id,
                trigger_source=trigger_source,
                alert_id=alert_id,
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
                    "cooldown_skipped": is_cooldown,
                },
            )
        )
        return is_cooldown, previous_time


def _load_data(engine: Engine) -> pd.DataFrame:
    with engine.connect() as connection:
        return fetch_eligible_labeled_data(connection=connection)


def _validate_training_data(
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
        new_frame = frame.loc[label_times > _as_utc(previous_run_time)].copy()
    new_report = validate_training_frame(df=new_frame, cfg=settings)
    combined_errors = tuple(dict.fromkeys(all_report.data_errors + new_report.data_errors))
    return replace(
        new_report,
        is_valid=not combined_errors and not new_report.minimum_errors,
        data_errors=combined_errors,
        errors=tuple(dict.fromkeys(combined_errors + new_report.minimum_errors)),
    )


def _transition(
    engine: Engine,
    run_id: uuid.UUID,
    target: RetrainingState,
) -> None:
    with engine.begin() as connection:
        transition_retraining_run(connection, run_id, target)


def _record_decision(
    engine: Engine,
    run_id: uuid.UUID,
    champion_version: str,
    gates: list[GateResult],
    *,
    candidate_version: str | None,
    artifacts_dir: Path,
) -> None:
    promote(
        run_id=run_id,
        candidate_version=candidate_version or "not-created",
        champion_version=champion_version,
        gates=gates,
        artifacts_dir=artifacts_dir,
        engine=engine,
    )


def _try_set_decision_tag(
    registration: ModelRegistration | None,
    state: RetrainingState,
    run_id: uuid.UUID,
) -> str | None:
    if registration is None:
        return None
    try:
        set_decision_tag(registration, state.value)
    except Exception as exc:
        logger.exception("Could not tag MLflow model decision run_id=%s", run_id)
        return type(exc).__name__
    return None


def _finish_run(
    engine: Engine,
    run_id: uuid.UUID,
    *,
    candidate_version: str | None = None,
    dataset_version: str | None = None,
    failure_reason: str | None = None,
    details: dict[str, Any] | None = None,
    ended_at: datetime,
) -> None:
    with engine.begin() as connection:
        row = connection.execute(
            select(RetrainingRun.details).where(RetrainingRun.run_id == run_id).with_for_update()
        ).one()
        updated_details = dict(row.details or {})
        updated_details.update(details or {})
        values: dict[str, Any] = {
            "ended_at": ended_at,
            "details": updated_details,
        }
        if candidate_version is not None:
            values["candidate_version"] = candidate_version
        if dataset_version is not None:
            values["dataset_version"] = dataset_version
        if failure_reason is not None:
            values["failure_reason"] = failure_reason
        connection.execute(
            RetrainingRun.__table__.update()
            .where(RetrainingRun.run_id == run_id)
            .values(**values)
        )


def _complete_success(
    engine: Engine,
    run_id: uuid.UUID,
    *,
    candidate_version: str,
    dataset_version: str,
    ended_at: datetime,
) -> None:
    with engine.begin() as connection:
        transition_retraining_run(connection, run_id, RetrainingState.SUCCEEDED)
        row = connection.execute(
            select(RetrainingRun.details).where(RetrainingRun.run_id == run_id).with_for_update()
        ).one()
        updated_details = dict(row.details or {})
        connection.execute(
            RetrainingRun.__table__.update()
            .where(RetrainingRun.run_id == run_id)
            .values(
                candidate_version=candidate_version,
                dataset_version=dataset_version,
                ended_at=ended_at,
                details=updated_details,
            )
        )


def _serving_smoke_test(candidate_path: Path) -> tuple[bool, str]:
    from .promote import smoke_test_candidate

    return smoke_test_candidate(candidate_path)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _build_result(
    run_id: uuid.UUID,
    state: RetrainingState,
    gates: list[GateResult],
    champion_version: str,
    *,
    skipped: bool = False,
) -> RetrainingResult:
    return RetrainingResult(
        run_id=str(run_id),
        final_state=state.value,
        gates=tuple(asdict(gate) for gate in gates),
        active_champion=champion_version,
        skipped=skipped,
    )


def _print_result(result: RetrainingResult) -> None:
    print(f"run_id: {result.run_id}")
    print(f"final_state: {result.final_state}")
    for gate in result.gates:
        print(
            f"gate {gate['name']}: {'PASS' if gate['passed'] else 'FAIL'} "
            f"(value={gate['value']!r}, threshold={gate['threshold']!r}) "
            f"{gate['reason']}"
        )
    print(f"active_champion: {result.active_champion}")
    if result.skipped:
        print("retraining skipped: cooldown is active")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the manual model retraining workflow.")
    parser.add_argument("--trigger", required=True, help="Run trigger, for example: manual")
    parser.add_argument("--alert-id", default=None, help="Optional source alert identifier.")
    arguments = parser.parse_args(argv)
    result = run_retraining(arguments.trigger, alert_id=arguments.alert_id)
    _print_result(result)
    return 1 if result.final_state == RetrainingState.FAILED_TRAINING.value else 0


if __name__ == "__main__":
    raise SystemExit(main())
