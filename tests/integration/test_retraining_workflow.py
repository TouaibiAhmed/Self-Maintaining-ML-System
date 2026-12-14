from __future__ import annotations

import importlib
import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, func, select

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES
from app.db.models import PromotionEvent, RetrainingRun
from app.db.session import engine
from app.training.mlflow_tracking import MlflowTrackingSettings, ModelRegistration
from app.training.promote import GateResult, promote, rollback
from app.training.run_retraining import RunRetrainingConfig, run_retraining
from app.training.state import RetrainingState
from app.training.train import _make_pipeline

workflow_module = importlib.import_module("app.training.run_retraining")
promotion_module = importlib.import_module("app.training.promote")


def _labeled_frame(rows: int = 240) -> pd.DataFrame:
    columns: dict[str, object] = {
        column: ["Female" if column == "gender" else "Yes"] * rows
        for column in EXPECTED_FEATURE_COLUMNS
        if column not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    }
    columns.update(
        {
            "SeniorCitizen": [0] * rows,
            "tenure": [index % 73 for index in range(rows)],
            "MonthlyCharges": [45.5] * rows,
            "TotalCharges": [100.0] * rows,
            "prediction_id": [str(uuid.uuid4()) for _ in range(rows)],
            "event_time": pd.date_range("2025-01-01", periods=rows, tz="UTC"),
            "label_time": pd.date_range("2025-01-02", periods=rows, tz="UTC"),
            "Churn": [index % 2 for index in range(rows)],
        }
    )
    return pd.DataFrame(columns)


def _write_baseline(path: Path, training_data: pd.DataFrame) -> None:
    path.mkdir(parents=True)
    numeric = [name for name, dtype in EXPECTED_FEATURE_DTYPES.items() if dtype != "object"]
    categorical = [name for name in EXPECTED_FEATURE_COLUMNS if name not in numeric]
    pipeline = _make_pipeline(numeric, categorical, seed=3)
    pipeline.fit(training_data[EXPECTED_FEATURE_COLUMNS], training_data["Churn"])
    joblib.dump(pipeline, path / "model.joblib")
    (path / "metrics.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    (path / "feature_schema.json").write_text(
        json.dumps(
            {
                "columns": EXPECTED_FEATURE_COLUMNS,
                "dtypes": EXPECTED_FEATURE_DTYPES,
            }
        ),
        encoding="utf-8",
    )
    (path / "run_metadata.json").write_text(
        json.dumps(
            {
                "python_version": "3.11.0",
                "library_versions": {
                    "numpy": "1.26.0",
                    "pandas": "2.2.0",
                    "scikit-learn": "1.5.0",
                    "joblib": "1.4.0",
                },
            }
        ),
        encoding="utf-8",
    )


def _configure_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int = 240,
) -> tuple[Settings, RunRetrainingConfig, pd.DataFrame, Path]:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    frame = _labeled_frame(rows)
    base_train = frame[[*EXPECTED_FEATURE_COLUMNS, "Churn"]].copy()
    champion_path = artifacts / "champion-v1"
    _write_baseline(champion_path, base_train)
    base_path = tmp_path / "base.parquet"
    base_train.to_parquet(base_path, index=False)
    settings = Settings(
        model_dir=champion_path,
        log_level="INFO",
        max_body_bytes=1_000_000,
        database_url="postgresql://test:test@localhost/test",
        min_new_labels=200,
        min_per_class=30,
        cooldown_hours=24,
        bootstrap_n=10,
        last_known_good_dir=tmp_path / "last-known-good",
    )
    config = RunRetrainingConfig(
        artifacts_dir=artifacts,
        snapshot_root=tmp_path / "snapshots",
        base_train_path=base_path,
        seed=3,
    )

    def create_run(
        db_engine: Any,
        *,
        run_id: uuid.UUID,
        trigger_source: str,
        alert_id: str | None,
        now: datetime,
        cooldown_hours: int,
    ) -> tuple[bool, None]:
        del trigger_source, alert_id, cooldown_hours
        with db_engine.begin() as connection:
            connection.execute(
                RetrainingRun.__table__.insert().values(
                    run_id=run_id,
                    trigger_source="test",
                    state=RetrainingState.IDLE.value,
                    dataset_version="pending",
                    started_at=now,
                    details={
                        "state_history": [
                            {"state": RetrainingState.IDLE.value, "at": now.isoformat()}
                        ]
                    },
                )
            )
        return False, None

    monkeypatch.setattr(workflow_module, "_create_run", create_run)
    registration = ModelRegistration(
        run_id="mlflow-test-run",
        model_name="churn-model-test",
        model_version="1",
        tracking_uri="http://127.0.0.1:5000",
        model_alias="champion",
    )
    monkeypatch.setattr(
        workflow_module,
        "log_and_register_model",
        lambda **_: registration,
    )
    monkeypatch.setattr(workflow_module, "log_evaluation_metrics", lambda *_: None)
    monkeypatch.setattr(workflow_module, "set_decision_tag", lambda *_: None)
    monkeypatch.setattr(promotion_module, "get_champion_alias_version", lambda *_: "1")
    monkeypatch.setattr(promotion_module, "set_champion_alias", lambda *_: None)
    monkeypatch.setattr(promotion_module, "set_decision_tag", lambda *_: None)
    monkeypatch.setattr(promotion_module, "restore_champion_alias", lambda *_: None)
    return settings, config, frame, champion_path


def _cleanup(run_ids: list[uuid.UUID]) -> None:
    if not run_ids:
        return
    with engine.begin() as connection:
        connection.execute(
            delete(PromotionEvent.__table__).where(PromotionEvent.run_id.in_(run_ids))
        )
        connection.execute(delete(RetrainingRun.__table__).where(RetrainingRun.run_id.in_(run_ids)))


def _candidate_trainer(artifacts_dir: Path):
    def train(
        snapshot_train_df: pd.DataFrame,
        base_train_df: pd.DataFrame,
        *,
        seed: int,
        dataset_hash: str,
        **_: Any,
    ) -> dict[str, Any]:
        del snapshot_train_df, base_train_df
        version = f"candidate-{uuid.uuid4().hex[:8]}"
        path = artifacts_dir / version
        shutil.copytree(artifacts_dir / "champion-v1", path)
        metadata = {
            "seed": seed,
            "dataset_sha256": dataset_hash,
            "git_commit": "test-commit",
            "python_version": "3.11.0",
            "library_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": "1.5.0",
                "joblib": joblib.__version__,
            },
        }
        (path / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return {
            "candidate_version": version,
            "artifact_path": path,
            "metadata": metadata,
        }

    return train


def _evaluation(candidate: Any, *, worse: bool = False) -> dict[str, Any]:
    candidate_f1 = 0.50 if worse else 0.75
    candidate_recall = 0.40 if worse else 0.80
    return {
        "sample_count": 72,
        "champion": {"precision": 0.7, "recall": 0.7, "f1": 0.70, "roc_auc": 0.7},
        "candidate": {
            "precision": candidate_f1,
            "recall": candidate_recall,
            "f1": candidate_f1,
            "roc_auc": candidate_f1,
        },
        "segment_f1": {
            "champion": {"Month-to-month": 0.70},
            "candidate": {"Month-to-month": candidate_f1},
        },
        "bootstrap_ci": {"low": 0.01, "high": 0.10},
        "candidate_version": candidate.model_version,
    }


def _fake_evaluator(*, worse: bool = False):
    def evaluate(
        champion: Any,
        candidate: Any,
        holdout_df: pd.DataFrame,
        **_: Any,
    ) -> dict[str, Any]:
        del champion
        assert len(holdout_df) > 0
        return _evaluation(candidate, worse=worse)

    return evaluate


def test_training_crash_preserves_champion_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, config, frame, champion_path = _configure_run(tmp_path, monkeypatch)
    pointer = config.artifacts_dir / "champion.json"
    pointer.write_text(json.dumps({"version": champion_path.name}), encoding="utf-8")
    initial_pointer = pointer.read_bytes()
    run_ids: list[uuid.UUID] = []

    def crash(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        raise RuntimeError("simulated training failure")

    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: frame,
            trainer=crash,
        )
        run_ids.append(uuid.UUID(result.run_id))

        assert result.final_state == RetrainingState.FAILED_TRAINING.value
        assert pointer.read_bytes() == initial_pointer
        assert result.active_champion == champion_path.name
    finally:
        _cleanup(run_ids)


@pytest.mark.parametrize("bad_data", ["too_few", "bad_schema"])
def test_invalid_training_data_is_rejected_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_data: str,
) -> None:
    settings, config, frame, champion_path = _configure_run(
        tmp_path, monkeypatch, rows=100 if bad_data == "too_few" else 240
    )
    if bad_data == "bad_schema":
        frame = frame.drop(columns=["tenure"])
    pointer = config.artifacts_dir / "champion.json"
    pointer.write_text(json.dumps({"version": champion_path.name}), encoding="utf-8")
    called = False
    run_ids: list[uuid.UUID] = []

    def forbidden_training(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal called
        del args, kwargs
        called = True
        raise AssertionError("candidate training must not run for invalid data")

    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: frame,
            trainer=forbidden_training,
        )
        run_ids.append(uuid.UUID(result.run_id))

        assert result.final_state == RetrainingState.REJECTED_DATA.value
        assert called is False
        assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == champion_path.name
    finally:
        _cleanup(run_ids)


@pytest.mark.parametrize(
    "failed_gate",
    [
        "data_validity",
        "minimum_data",
        "primary_metric",
        "safety_recall",
        "segment_check",
        "artifact_smoke_test",
        "reproducibility_metadata",
    ],
)
def test_any_single_failed_gate_blocks_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_gate: str,
) -> None:
    settings, config, frame, champion_path = _configure_run(tmp_path, monkeypatch)
    pointer = config.artifacts_dir / "champion.json"
    pointer.write_text(json.dumps({"version": champion_path.name}), encoding="utf-8")
    gate_names = (
        "data_validity",
        "minimum_data",
        "primary_metric",
        "safety_recall",
        "segment_check",
        "artifact_smoke_test",
        "reproducibility_metadata",
    )
    calls = 0

    def gate_results(*args: Any, **kwargs: Any) -> list[GateResult]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [GateResult(name, True, 1, 1, "passed") for name in gate_names]
        return [
            GateResult(
                name,
                name != failed_gate,
                1,
                1,
                "forced failure" if name == failed_gate else "passed",
            )
            for name in gate_names
        ]

    monkeypatch.setattr(workflow_module, "apply_gates", gate_results)
    run_ids: list[uuid.UUID] = []
    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: frame,
            trainer=_candidate_trainer(config.artifacts_dir),
            evaluator=_fake_evaluator(),
        )
        run_ids.append(uuid.UUID(result.run_id))

        assert result.final_state != RetrainingState.SUCCEEDED.value
        assert result.active_champion == champion_path.name
        assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == champion_path.name
        assert {gate["name"] for gate in result.gates if not gate["passed"]} == {failed_gate}
    finally:
        _cleanup(run_ids)


@pytest.mark.parametrize("worse", [True, False])
def test_retraining_rejects_worse_and_promotes_qualified_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worse: bool,
) -> None:
    settings, config, frame, champion_path = _configure_run(tmp_path, monkeypatch)
    pointer = config.artifacts_dir / "champion.json"
    pointer.write_text(json.dumps({"version": champion_path.name}), encoding="utf-8")
    run_ids: list[uuid.UUID] = []
    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: frame,
            trainer=_candidate_trainer(config.artifacts_dir),
            evaluator=_fake_evaluator(worse=worse),
        )
        run_ids.append(uuid.UUID(result.run_id))

        if worse:
            assert result.final_state == RetrainingState.REJECTED_QUALITY.value
            assert result.active_champion == champion_path.name
            assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == champion_path.name
        else:
            assert result.final_state == RetrainingState.SUCCEEDED.value
            assert result.active_champion != champion_path.name
            active_version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
            assert active_version == result.active_champion
            assert all(gate["passed"] for gate in result.gates)
    finally:
        _cleanup(run_ids)


def test_mlflow_tag_failure_still_finishes_rejected_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, config, frame, champion_path = _configure_run(tmp_path, monkeypatch)
    pointer = config.artifacts_dir / "champion.json"
    pointer.write_text(json.dumps({"version": champion_path.name}), encoding="utf-8")

    def fail_decision_tag(*_: Any) -> None:
        raise ConnectionError("MLflow unavailable")

    monkeypatch.setattr(workflow_module, "set_decision_tag", fail_decision_tag)
    run_ids: list[uuid.UUID] = []
    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: frame,
            trainer=_candidate_trainer(config.artifacts_dir),
            evaluator=_fake_evaluator(worse=True),
        )
        run_id = uuid.UUID(result.run_id)
        run_ids.append(run_id)
        with engine.connect() as connection:
            row = connection.execute(
                select(RetrainingRun.ended_at, RetrainingRun.details).where(
                    RetrainingRun.run_id == run_id
                )
            ).one()

        assert result.final_state == RetrainingState.REJECTED_QUALITY.value
        assert row.ended_at is not None
        assert row.details["mlflow_decision_tag_error"] == "ConnectionError"
        assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == champion_path.name
    finally:
        _cleanup(run_ids)


def test_cooldown_creates_a_skip_run() -> None:
    previous_id, run_id = uuid.uuid4(), uuid.uuid4()
    now = datetime.now(timezone.utc)
    with engine.begin() as connection:
        connection.execute(
            RetrainingRun.__table__.insert().values(
                run_id=previous_id,
                trigger_source="test",
                state=RetrainingState.IDLE.value,
                dataset_version="previous",
                started_at=now - timedelta(hours=1),
                details={"state_history": []},
            )
        )
    try:
        skipped, _ = workflow_module._create_run(
            engine,
            run_id=run_id,
            trigger_source="manual",
            alert_id=None,
            now=now,
            cooldown_hours=24,
        )
        assert skipped is True
        with engine.connect() as connection:
            run = (
                connection.execute(
                    select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id)
                )
                .mappings()
                .one()
            )
        assert run["state"] == RetrainingState.IDLE.value
        assert run["details"]["cooldown_skipped"] is True
    finally:
        _cleanup([previous_id, run_id])


def test_second_retraining_call_inside_cooldown_is_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, config, _, champion_path = _configure_run(tmp_path, monkeypatch)
    monkeypatch.undo()
    previous_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    with engine.begin() as connection:
        connection.execute(
            RetrainingRun.__table__.insert().values(
                run_id=previous_id,
                trigger_source="manual",
                state=RetrainingState.REJECTED_QUALITY.value,
                dataset_version="previous",
                started_at=now - timedelta(minutes=5),
                details={"state_history": []},
            )
        )
    run_ids = [previous_id]
    try:
        result = run_retraining(
            "manual",
            settings=settings,
            engine=engine,
            config=config,
            data_loader=lambda _: pytest.fail("cooldown must be checked before data loading"),
            trainer=lambda *args, **kwargs: pytest.fail("cooldown must be checked before training"),
        )
        run_ids.append(uuid.UUID(result.run_id))
        assert result.skipped is True
        assert result.final_state == RetrainingState.IDLE.value
        assert result.active_champion == champion_path.name
    finally:
        _cleanup(run_ids)


def test_promote_is_idempotent_for_a_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = tmp_path / "artifacts"
    champion, candidate = artifacts / "champion-v1", artifacts / "candidate-v2"
    champion.mkdir(parents=True)
    candidate.mkdir()
    pointer = artifacts / "champion.json"
    pointer.write_text(json.dumps({"version": champion.name}), encoding="utf-8")
    run_id = uuid.uuid4()
    gates = [GateResult(f"gate-{index}", True, 1, 1, "passed") for index in range(7)]
    registration = ModelRegistration(
        run_id="mlflow-run",
        model_name="churn-model-test",
        model_version="2",
        tracking_uri="http://127.0.0.1:5000",
        model_alias="champion",
    )
    monkeypatch.setattr(promotion_module, "get_champion_alias_version", lambda *_: "1")
    monkeypatch.setattr(promotion_module, "set_champion_alias", lambda *_: None)
    monkeypatch.setattr(promotion_module, "set_decision_tag", lambda *_: None)
    monkeypatch.setattr(promotion_module, "restore_champion_alias", lambda *_: None)

    try:
        first = promote(
            run_id,
            candidate.name,
            champion.name,
            gates,
            artifacts_dir=artifacts,
            last_known_good_dir=tmp_path / "last-known-good",
            registration=registration,
            engine=engine,
        )
        second = promote(
            run_id,
            candidate.name,
            champion.name,
            gates,
            artifacts_dir=artifacts,
            last_known_good_dir=tmp_path / "last-known-good",
            registration=registration,
            engine=engine,
        )

        assert first["promoted"] is True
        assert second["promoted"] is True
        assert second["idempotent"] is True
        assert json.loads(pointer.read_text(encoding="utf-8"))["version"] == candidate.name
        with engine.connect() as connection:
            count = connection.scalar(
                select(func.count())
                .select_from(PromotionEvent.__table__)
                .where(PromotionEvent.run_id == run_id)
            )
        assert count == 1
    finally:
        _cleanup([run_id])


def test_rollback_restores_last_known_good_artifact_and_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, config, _, champion_path = _configure_run(tmp_path, monkeypatch)
    candidate_version = "candidate-rollback"
    candidate_path = config.artifacts_dir / candidate_version
    shutil.copytree(champion_path, candidate_path)
    (config.artifacts_dir / "champion.json").write_text(
        json.dumps({"version": champion_path.name}),
        encoding="utf-8",
    )
    run_id = uuid.uuid4()
    registration = ModelRegistration(
        run_id="mlflow-run-id",
        model_name="churn-model-test",
        model_version="2",
        tracking_uri="http://127.0.0.1:5000",
        model_alias="champion",
    )
    active_alias = {"version": "1"}
    monkeypatch.setattr(
        promotion_module,
        "get_champion_alias_version",
        lambda *_: active_alias["version"],
    )
    monkeypatch.setattr(
        promotion_module,
        "set_champion_alias",
        lambda _: active_alias.update(version=registration.model_version),
    )
    monkeypatch.setattr(
        promotion_module,
        "set_champion_alias_version",
        lambda version, *_: active_alias.update(version=version),
    )
    monkeypatch.setattr(
        promotion_module,
        "set_decision_tag",
        lambda *_: None,
    )
    monkeypatch.setattr(
        promotion_module,
        "restore_champion_alias",
        lambda _, version: active_alias.update(version=version),
    )
    gates = [GateResult(f"gate-{index}", True, 1, 1, "passed") for index in range(7)]

    try:
        promotion = promote(
            run_id,
            candidate_version,
            champion_path.name,
            gates,
            artifacts_dir=config.artifacts_dir,
            last_known_good_dir=settings.last_known_good_dir,
            registration=registration,
            engine=engine,
        )
        assert promotion["promoted"] is True
        assert active_alias["version"] == "2"
        assert (settings.last_known_good_dir / "model.joblib").is_file()

        restored = rollback(
            "integration rollback",
            artifacts_dir=config.artifacts_dir,
            last_known_good_dir=settings.last_known_good_dir,
            engine=engine,
            tracking_settings=MlflowTrackingSettings(
                mlflow_tracking_uri=registration.tracking_uri,
                model_name=registration.model_name,
                model_alias=registration.model_alias,
            ),
        )

        assert restored == champion_path.name
        assert active_alias["version"] == "1"
        assert (
            json.loads((config.artifacts_dir / "champion.json").read_text(encoding="utf-8"))[
                "version"
            ]
            == champion_path.name
        )
        assert (config.artifacts_dir / champion_path.name / "model.joblib").is_file()
        with engine.connect() as connection:
            decision = connection.execute(
                select(PromotionEvent.decision).where(PromotionEvent.run_id == run_id)
            ).scalar_one()
        assert decision == "ROLLBACK"
    finally:
        _cleanup([run_id])
