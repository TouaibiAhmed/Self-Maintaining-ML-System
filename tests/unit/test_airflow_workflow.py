from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import delete, select

from app.core.config import Settings
from app.db.models import PromotionEvent, RetrainingRun
from app.db.session import engine
from app.training import airflow_task_runner
from app.training import airflow_workflow as workflow
from app.training.airflow_workflow import (
    AirflowWorkflowConfig,
    NonRetryableOutcome,
    airflow_uuid,
    evaluate_trigger_policy,
    is_transient_error,
)
from app.training.mlflow_tracking import MlflowTrackingSettings
from app.training.state import RetrainingState


class FakeTaskInstance:
    def __init__(self, values: dict[tuple[str, str], object] | None = None) -> None:
        self.values = values or {}

    def xcom_pull(self, *, task_ids: str, key: str = "return_value"):
        return self.values.get((task_ids, key))

    def xcom_push(self, *, key: str, value: object) -> None:
        self.values[("check_trigger_and_cooldown", key)] = value


def _config(tmp_path: Path) -> AirflowWorkflowConfig:
    artifacts = tmp_path / "artifacts"
    champion = artifacts / "champion-v1"
    champion.mkdir(parents=True)
    (artifacts / "champion.json").write_text(
        json.dumps({"version": champion.name}),
        encoding="utf-8",
    )
    settings = Settings(
        model_dir=champion,
        last_known_good_dir=tmp_path / "last-known-good",
        log_level="INFO",
        max_body_bytes=1024,
        database_url=str(engine.url),
        min_labels=100,
        min_new_labels=200,
        min_per_class=30,
        cooldown_hours=24,
    )
    return AirflowWorkflowConfig(
        settings=settings,
        artifacts_dir=artifacts,
        snapshot_root=tmp_path / "snapshots",
        base_train_path=tmp_path / "base.parquet",
        seed=7,
        training_timeout_seconds=10,
        mlflow_settings=MlflowTrackingSettings(
            _env_file=None,
            mlflow_tracking_uri="http://127.0.0.1:5000",
            model_name="airflow-unit-test",
        ),
    )


def _insert_run(run_id: uuid.UUID, state: RetrainingState) -> None:
    now = datetime.now(timezone.utc)
    with engine.begin() as connection:
        connection.execute(
            RetrainingRun.__table__.insert().values(
                run_id=run_id,
                trigger_source="test",
                state=state.value,
                dataset_version="pending",
                started_at=now,
                details={
                    "state_history": [{"state": state.value, "at": now.isoformat()}],
                    "airflow": {
                        "check": {
                            "run_id": str(run_id),
                            "allowed": True,
                            "trigger_source": "scheduled",
                            "champion_version": "champion-v1",
                        }
                    },
                },
            )
        )


def _cleanup(run_id: uuid.UUID) -> None:
    with engine.begin() as connection:
        connection.execute(delete(PromotionEvent.__table__).where(PromotionEvent.run_id == run_id))
        connection.execute(delete(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id))


def _feature_frame(rows: int = 12) -> pd.DataFrame:
    from app.core.model_loader import EXPECTED_FEATURE_COLUMNS

    values: dict[str, object] = {
        column: (
            ["Female" if column == "gender" else "Yes"] * rows
            if column not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
            else [0] * rows
            if column == "SeniorCitizen"
            else list(range(rows))
            if column == "tenure"
            else [40.0] * rows
        )
        for column in EXPECTED_FEATURE_COLUMNS
    }
    values["prediction_id"] = [str(uuid.uuid4()) for _ in range(rows)]
    values["event_time"] = pd.date_range("2026-01-01", periods=rows, tz="UTC")
    values["label_time"] = pd.date_range("2026-01-02", periods=rows, tz="UTC")
    values["Churn"] = [index % 2 for index in range(rows)]
    return pd.DataFrame(values)


def test_trigger_policy_ignores_drift_and_requires_measured_labels() -> None:
    assert evaluate_trigger_policy(
        trigger_source="alert",
        alertname="DriftDetected",
        alert_status="firing",
        total_labeled=500,
        new_labeled=300,
        cooldown_active=False,
        min_labels=100,
        min_new_labels=200,
    ) == (False, "drift_only_collect_evidence")
    assert evaluate_trigger_policy(
        trigger_source="alert",
        alertname="PerformanceDegradation",
        alert_status="firing",
        total_labeled=99,
        new_labeled=300,
        cooldown_active=False,
        min_labels=100,
        min_new_labels=200,
    ) == (False, "insufficient_labeled_evidence")
    assert evaluate_trigger_policy(
        trigger_source="scheduled",
        alertname=None,
        alert_status=None,
        total_labeled=300,
        new_labeled=200,
        cooldown_active=False,
        min_labels=100,
        min_new_labels=200,
    )[0]


def test_repeated_alert_run_id_creates_one_persisted_policy_decision(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    alert_id = str(uuid.uuid4())
    context = {
        "dag_run": SimpleNamespace(
            run_id=alert_id,
            conf={
                "alert_id": alert_id,
                "alertname": "DriftDetected",
                "alert_status": "firing",
            },
            run_type="manual",
        ),
        "ti": FakeTaskInstance(),
    }
    run_id = uuid.UUID(alert_id)

    try:
        assert (
            workflow.check_trigger_and_cooldown(
                context,
                engine=engine,
                config=config,
            )
            is False
        )
        assert (
            workflow.check_trigger_and_cooldown(
                context,
                engine=engine,
                config=config,
            )
            is False
        )
        with engine.connect() as connection:
            row = connection.execute(
                select(RetrainingRun.state, RetrainingRun.details).where(
                    RetrainingRun.run_id == run_id
                )
            ).one()
        assert row.state == "cooldown_blocked"
        assert row.details["airflow"]["check"]["reason"] == "drift_only_collect_evidence"
        assert (
            context["ti"].values[("check_trigger_and_cooldown", "run_context")]["run_id"]
            == alert_id
        )
    finally:
        _cleanup(run_id)


def test_validation_rejection_is_terminal_and_non_retryable(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    run_id = uuid.uuid4()
    empty_path = tmp_path / "invalid.parquet"
    pd.DataFrame().to_parquet(empty_path)
    check_context = {
        "run_id": str(run_id),
        "allowed": True,
        "previous_run_time": None,
        "champion_version": "champion-v1",
    }
    context = {
        "ti": FakeTaskInstance(
            {
                ("check_trigger_and_cooldown", "run_context"): check_context,
                ("fetch_eligible_labeled_data", "return_value"): {"data_path": str(empty_path)},
            }
        )
    }
    _insert_run(run_id, RetrainingState.DATA_CHECK)

    try:
        with pytest.raises(NonRetryableOutcome):
            workflow.validate_data_task(context, engine=engine, config=config)
        assert not is_transient_error(NonRetryableOutcome("invalid data"))
        with engine.connect() as connection:
            row = connection.execute(
                select(RetrainingRun.state).where(RetrainingRun.run_id == run_id)
            ).scalar_one()
        assert row == RetrainingState.REJECTED_DATA.value
    finally:
        _cleanup(run_id)


def test_interrupted_training_does_not_change_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    run_id = uuid.uuid4()
    snapshot_path = tmp_path / "training.parquet"
    _feature_frame().to_parquet(snapshot_path, index=False)
    base = _feature_frame()
    base.to_parquet(config.base_train_path, index=False)
    pointer_path = config.artifacts_dir / "champion.json"
    original_pointer = pointer_path.read_bytes()
    context = {
        "ti": FakeTaskInstance(
            {
                ("check_trigger_and_cooldown", "run_context"): {
                    "run_id": str(run_id),
                    "allowed": True,
                    "champion_version": "champion-v1",
                },
                ("create_dataset_snapshot", "return_value"): {
                    "data_path": str(snapshot_path),
                    "sha256": "dataset-hash",
                },
            }
        )
    }
    _insert_run(run_id, RetrainingState.DATA_CHECK)

    def terminate_training(*_args, **_kwargs):
        raise RuntimeError("simulated task termination")

    monkeypatch.setattr(workflow, "train_candidate", terminate_training)
    try:
        with pytest.raises(RuntimeError, match="termination"):
            workflow.train_candidate_task(context, engine=engine, config=config)
        assert pointer_path.read_bytes() == original_pointer
        with engine.connect() as connection:
            events = connection.execute(
                select(PromotionEvent.id).where(PromotionEvent.run_id == run_id)
            ).all()
        assert events == []
        workflow.record_failure(
            {**context, "exception": RuntimeError("simulated task termination")},
            engine=engine,
            config=config,
        )
        with engine.connect() as connection:
            state = connection.execute(
                select(RetrainingRun.state).where(RetrainingRun.run_id == run_id)
            ).scalar_one()
        assert state == RetrainingState.FAILED_TRAINING.value
        assert pointer_path.read_bytes() == original_pointer
    finally:
        _cleanup(run_id)


def test_airflow_run_identity_is_stable() -> None:
    alert_id = str(uuid.uuid4())
    assert airflow_uuid(alert_id, alert_id) == uuid.UUID(alert_id)
    assert airflow_uuid("scheduled__2026-12-14T02:00:00+00:00") == airflow_uuid(
        "scheduled__2026-12-14T02:00:00+00:00"
    )
    assert is_transient_error(ConnectionError("network down"))
    assert not is_transient_error(ValueError("invalid input"))


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (ConnectionError("network down"), True),
        (NonRetryableOutcome("invalid data"), False),
        (ValueError("invalid input"), False),
    ],
)
def test_task_runner_maps_only_transient_errors_to_retries(
    error: Exception,
    retryable: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_context: dict[str, object]) -> None:
        raise error

    monkeypatch.setattr(
        airflow_task_runner,
        "_stage_function",
        lambda _stage: (workflow, fail),
    )

    result = airflow_task_runner.run({"stage": "validate_data"})

    assert result["ok"] is False
    assert result["retryable"] is retryable
