"""Manual candidate training, paired evaluation, quality gates, and promotion."""

from __future__ import annotations

import json
import os
import platform
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
from pandera.errors import SchemaError, SchemaErrors
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sqlalchemy import Connection, Engine, select, text, update

from app.core.config import Settings
from app.core.model_loader import (
    EXPECTED_FEATURE_COLUMNS,
    EXPECTED_FEATURE_DTYPES,
    ModelStore,
)
from app.db.models import (
    ModelEvaluation,
    OutcomeLabel,
    PredictionEvent,
    PromotionEvent,
    RetrainingRun,
)
from app.db.session import create_db_engine
from app.training.data_prep import clean, load_raw
from app.training.data_validation import (
    REQUIRED_COLUMNS,
    validate_cleaned,
    validate_training_frame,
)
from app.training.dataset import create_snapshot, split_time_aware
from app.training.state import (
    RetrainingState,
    persist_state_transition,
    transition_retraining_run,
)
from app.training.train import (
    DEFAULT_RAW_PATH,
    THRESHOLD_GRID,
    _git_commit,
    _make_pipeline,
    _metrics,
)

_RETRAINING_LOCK_ID = 739104225
_ADVISORY_LOCK_ERROR = "Another retraining process is already running."


@dataclass(frozen=True)
class RetrainingConfig:
    """Local paths and reproducibility settings for a manual retraining run."""

    artifacts_dir: Path = Path("artifacts")
    raw_path: Path = DEFAULT_RAW_PATH
    snapshot_dir: Path = Path("data/processed/snapshots")
    env_path: Path = Path(".env")
    seed: int = 42

    def __post_init__(self) -> None:
        for field in ("artifacts_dir", "raw_path", "snapshot_dir", "env_path"):
            object.__setattr__(self, field, Path(getattr(self, field)))


def _acquire_lock(engine: Engine) -> Connection:
    connection = engine.connect()
    try:
        acquired = connection.execute(
            text("SELECT pg_try_advisory_lock(:lock_id)"),
            {"lock_id": _RETRAINING_LOCK_ID},
        ).scalar_one()
        connection.commit()
        if not acquired:
            raise RuntimeError(_ADVISORY_LOCK_ERROR)
        return connection
    except Exception:
        connection.close()
        raise


def _release_lock(connection: Connection) -> None:
    try:
        connection.execute(
            text("SELECT pg_advisory_unlock(:lock_id)"),
            {"lock_id": _RETRAINING_LOCK_ID},
        )
        connection.commit()
    finally:
        connection.close()


def _latest_run(connection: Connection) -> Mapping[str, Any] | None:
    return connection.execute(
        select(RetrainingRun.__table__)
        .where(RetrainingRun.state != RetrainingState.IDLE.value)
        .order_by(RetrainingRun.started_at.desc())
        .limit(1)
    ).mappings().first()


def cooldown_active(previous_start: datetime, now: datetime, hours: int) -> bool:
    """Return whether the configured interval since the last run has not elapsed."""
    if previous_start.tzinfo is None or now.tzinfo is None:
        raise ValueError("Cooldown timestamps must be timezone-aware.")
    return now < previous_start + timedelta(hours=hours)


def _new_labels_after(
    connection: Connection, previous_run: Mapping[str, Any] | None
) -> pd.DataFrame:
    query = (
        select(
            PredictionEvent.prediction_id,
            PredictionEvent.event_time,
            PredictionEvent.feature_payload,
            OutcomeLabel.observed_label,
            OutcomeLabel.label_time,
        )
        .join(OutcomeLabel, OutcomeLabel.prediction_id == PredictionEvent.prediction_id)
        .order_by(PredictionEvent.event_time, PredictionEvent.prediction_id)
    )
    if previous_run is not None:
        query = query.where(OutcomeLabel.label_time > previous_run["started_at"])

    rows = connection.execute(query).mappings().all()
    records = []
    expected_features = set(EXPECTED_FEATURE_COLUMNS)
    for row in rows:
        feature_payload = row["feature_payload"]
        if set(feature_payload) != expected_features:
            missing = sorted(expected_features - set(feature_payload))
            extra = sorted(set(feature_payload) - expected_features)
            raise ValueError(f"Labeled event schema mismatch; missing={missing}, extra={extra}")
        records.append(
            {
                "prediction_id": str(row["prediction_id"]),
                "event_time": row["event_time"],
                "observed_label": int(row["observed_label"]),
                "label_time": row["label_time"],
                **feature_payload,
            }
        )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "prediction_id",
            "event_time",
            "observed_label",
            "label_time",
            *EXPECTED_FEATURE_COLUMNS,
        ],
    )


def _labeled_frame(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=["customerID", *REQUIRED_COLUMNS[1:]])

    feature_columns = set(EXPECTED_FEATURE_COLUMNS)
    for row in events.to_dict(orient="records"):
        received = set(row) - {"prediction_id", "event_time", "observed_label", "label_time"}
        if received != feature_columns:
            missing = sorted(feature_columns - received)
            extra = sorted(received - feature_columns)
            raise ValueError(f"Labeled event schema mismatch; missing={missing}, extra={extra}")

    frame = pd.DataFrame(
        {
            "customerID": events["prediction_id"].astype(str),
            **{column: events[column] for column in EXPECTED_FEATURE_COLUMNS},
            "Churn": events["observed_label"].astype("int64"),
        }
    )
    for column, dtype in EXPECTED_FEATURE_DTYPES.items():
        frame[column] = frame[column].astype(dtype)
    return frame[REQUIRED_COLUMNS]


def _minimum_data_gates(
    total_new: int, class_counts: dict[int, int], settings: Settings
) -> dict[str, Any]:
    return {
        "minimum_new_labels": {
            "passed": total_new >= settings.min_new_labels,
            "actual": total_new,
            "required": settings.min_new_labels,
        },
        "minimum_per_class": {
            "passed": all(class_counts.get(label, 0) >= settings.min_per_class for label in (0, 1)),
            "actual": {str(label): class_counts.get(label, 0) for label in (0, 1)},
            "required_each": settings.min_per_class,
        },
    }


def evaluate_quality_gates(
    y_true: pd.Series | np.ndarray,
    champion_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    contracts: pd.Series,
    settings: Settings,
    seed: int,
) -> dict[str, Any]:
    """Evaluate every promotion gate on paired, ground-truth-labeled holdout rows."""
    truth = np.asarray(y_true, dtype=np.int64)
    champion = np.asarray(champion_predictions, dtype=np.int64)
    candidate = np.asarray(candidate_predictions, dtype=np.int64)
    segments = contracts.to_numpy()
    if not (len(truth) == len(champion) == len(candidate) == len(segments)) or not len(truth):
        raise ValueError("Gate inputs must be non-empty and aligned on the same holdout rows.")

    champion_f1 = float(f1_score(truth, champion, zero_division=0))
    candidate_f1 = float(f1_score(truth, candidate, zero_division=0))
    champion_recall = float(recall_score(truth, champion, zero_division=0))
    candidate_recall = float(recall_score(truth, candidate, zero_division=0))
    f1_difference = candidate_f1 - champion_f1
    improved_by_margin = f1_difference >= settings.gate_f1_margin
    noninferior_with_recall_gain = (
        f1_difference >= -settings.gate_noninferiority_tol
        and candidate_recall > champion_recall
    )

    rng = np.random.default_rng(seed)
    bootstrap_differences = np.empty(settings.bootstrap_n, dtype=np.float64)
    for index in range(settings.bootstrap_n):
        sample = rng.integers(0, len(truth), size=len(truth))
        bootstrap_differences[index] = f1_score(
            truth[sample], candidate[sample], zero_division=0
        ) - f1_score(truth[sample], champion[sample], zero_division=0)
    ci_low, ci_high = np.quantile(bootstrap_differences, [0.025, 0.975]).tolist()

    segment_results: dict[str, Any] = {}
    for contract in pd.unique(segments):
        mask = segments == contract
        champion_segment_f1 = float(f1_score(truth[mask], champion[mask], zero_division=0))
        candidate_segment_f1 = float(f1_score(truth[mask], candidate[mask], zero_division=0))
        difference = candidate_segment_f1 - champion_segment_f1
        segment_results[str(contract)] = {
            "sample_count": int(mask.sum()),
            "champion_f1": champion_segment_f1,
            "candidate_f1": candidate_segment_f1,
            "difference": difference,
            "passed": difference >= -settings.gate_segment_max_drop,
        }

    results = {
        "f1_policy": {
            "passed": improved_by_margin or noninferior_with_recall_gain,
            "champion_f1": champion_f1,
            "candidate_f1": candidate_f1,
            "difference": f1_difference,
            "required_gain": settings.gate_f1_margin,
            "noninferiority_tolerance": settings.gate_noninferiority_tol,
            "candidate_recall": candidate_recall,
            "champion_recall": champion_recall,
            "recall_improved": candidate_recall > champion_recall,
        },
        "recall_floor": {
            "passed": candidate_recall >= settings.gate_recall_floor,
            "candidate_recall": candidate_recall,
            "required": settings.gate_recall_floor,
        },
        "paired_bootstrap_f1_difference": {
            "passed": float(ci_high) >= 0,
            "confidence_level": 0.95,
            "resamples": settings.bootstrap_n,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "criterion": "the confidence interval is not entirely below zero",
        },
        "contract_segments": {
            "passed": all(result["passed"] for result in segment_results.values()),
            "maximum_allowed_f1_drop": settings.gate_segment_max_drop,
            "results": segment_results,
        },
    }
    results["passed"] = all(result["passed"] for result in results.values())
    return results


def _write_candidate(
    pipeline: Any,
    metrics: dict[str, Any],
    dataset_version: str,
    split_sizes: dict[str, int],
    run_id: uuid.UUID,
    version: str,
    config: RetrainingConfig,
    seed: int,
) -> Path:
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    destination = config.artifacts_dir / version
    temporary = config.artifacts_dir / f".{version}.{run_id}.tmp"
    temporary.mkdir()
    try:
        joblib.dump(pipeline, temporary / "model.joblib")
        (temporary / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (temporary / "feature_schema.json").write_text(
            json.dumps(
                {"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        metadata = {
            "run_id": str(run_id),
            "seed": seed,
            "dataset_version": dataset_version,
            "git_commit": _git_commit(),
            "python_version": platform.python_version(),
            "library_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": package_version("joblib"),
            },
            "split_sizes": split_sizes,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        (temporary / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, destination)
    except Exception:
        if temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()
        raise
    return destination


def _model_dir_value(value: str, env_path: Path) -> Path:
    path = Path(value.strip().strip("\"'"))
    return (env_path.parent / path).resolve() if not path.is_absolute() else path.resolve()


def _write_model_dir(env_path: Path, expected_current: Path, candidate: Path) -> str:
    """Atomically update only MODEL_DIR and return the previous file contents."""
    previous_contents = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    lines = previous_contents.splitlines()
    found = False
    candidate_value = Path(
        os.path.relpath(candidate.resolve(), env_path.parent.resolve())
    ).as_posix()
    for index, line in enumerate(lines):
        stripped = line.strip()
        is_model_dir = (
            stripped
            and not stripped.startswith("#")
            and stripped.partition("=")[0].strip() == "MODEL_DIR"
        )
        if is_model_dir:
            configured = stripped.partition("=")[2].split("#", 1)[0].strip()
            if (
                configured
                and _model_dir_value(configured, env_path) != expected_current.resolve()
            ):
                raise RuntimeError("MODEL_DIR changed during retraining; refusing promotion.")
            lines[index] = f"MODEL_DIR={candidate_value}"
            found = True
            break
    if not found:
        lines.append(f"MODEL_DIR={candidate_value}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = env_path.with_name(f".{env_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        os.replace(temporary, env_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return previous_contents


def _restore_env(env_path: Path, contents: str) -> None:
    temporary = env_path.with_name(f".{env_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        os.replace(temporary, env_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _finish_run(
    engine: Engine,
    run_id: uuid.UUID,
    *,
    ended_at: datetime,
    details: dict[str, Any],
    failure_reason: str | None = None,
    candidate_version: str | None = None,
) -> None:
    with engine.begin() as connection:
        run = connection.execute(
            select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id)
        ).mappings().one()
        connection.execute(
            update(RetrainingRun)
            .where(RetrainingRun.run_id == run_id)
            .values(
                ended_at=ended_at,
                details={**run["details"], **details},
                failure_reason=failure_reason,
                candidate_version=candidate_version,
            )
        )


def _safe_failure_reason(run_id: uuid.UUID, error: Exception) -> str:
    if isinstance(error, (SchemaError, SchemaErrors)):
        return f"Retraining run {run_id} failed dataset schema validation."
    return (
        f"Retraining run {run_id} failed with {type(error).__name__}; "
        "input values were omitted from the audit record."
    )


def _save_decision(
    engine: Engine,
    run_id: uuid.UUID,
    candidate_version: str,
    champion_version: str,
    decision: str,
    gate_results: dict[str, Any],
    metrics: dict[str, dict[str, float]],
    sample_count: int,
    ended_at: datetime,
    details: dict[str, Any],
    next_state: RetrainingState | None = None,
) -> None:
    with engine.begin() as connection:
        for version, values in metrics.items():
            for metric_name, value in values.items():
                connection.execute(
                    ModelEvaluation.__table__.insert().values(
                        run_id=run_id,
                        model_version=version,
                        metric_name=metric_name,
                        value=float(value),
                        split_id="shared_holdout",
                        sample_count=sample_count,
                    )
                )
        difference = gate_results["f1_policy"]["difference"]
        bootstrap = gate_results["paired_bootstrap_f1_difference"]
        connection.execute(
            ModelEvaluation.__table__.insert().values(
                run_id=run_id,
                model_version=candidate_version,
                metric_name="paired_f1_difference",
                value=float(difference),
                split_id="shared_holdout",
                sample_count=sample_count,
                ci_low=bootstrap["ci_low"],
                ci_high=bootstrap["ci_high"],
            )
        )
        run = connection.execute(
            select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id)
        ).mappings().one()
        connection.execute(
            update(RetrainingRun)
            .where(RetrainingRun.run_id == run_id)
            .values(
                ended_at=ended_at,
                candidate_version=candidate_version,
                failure_reason=None,
                details={**run["details"], **details, "decision": decision},
            )
        )
        connection.execute(
            PromotionEvent.__table__.insert().values(
                run_id=run_id,
                candidate_version=candidate_version,
                champion_before=champion_version,
                decision=decision,
                gate_results=gate_results,
                created_at=ended_at,
            )
        )
        if next_state is not None:
            transition_retraining_run(connection, run_id, next_state, at=ended_at)


def _run_locked(
    settings: Settings,
    engine: Engine,
    config: RetrainingConfig,
    now: datetime,
) -> dict[str, Any]:
    run_id = uuid.uuid4()
    with engine.begin() as connection:
        previous_run = _latest_run(connection)
        if previous_run is not None:
            cooldown_ends = previous_run["started_at"] + timedelta(
                hours=settings.cooldown_hours
            )
            if cooldown_active(
                previous_run["started_at"], now, settings.cooldown_hours
            ):
                reason = (
                    f"Cooldown active until {cooldown_ends.isoformat()}; "
                    f"{settings.cooldown_hours} hours are required between runs."
                )
                connection.execute(
                    RetrainingRun.__table__.insert().values(
                        run_id=run_id,
                        trigger_source="manual",
                        state=RetrainingState.IDLE.value,
                        dataset_version="not-created",
                        started_at=now,
                        ended_at=now,
                        failure_reason=reason,
                        details={
                            "state_history": [
                                {"state": RetrainingState.IDLE.value, "at": now.isoformat()}
                            ],
                            "decision": "cooldown_blocked",
                            "cooldown_until": cooldown_ends.isoformat(),
                        },
                    )
                )
                return {
                    "run_id": str(run_id),
                    "state": RetrainingState.IDLE.value,
                    "decision": "cooldown_blocked",
                    "failure_reason": reason,
                    "champion_version": settings.model_dir.name,
                }

        connection.execute(
            RetrainingRun.__table__.insert().values(
                run_id=run_id,
                trigger_source="manual",
                state=RetrainingState.IDLE.value,
                dataset_version="pending",
                started_at=now,
                details={
                    "seed": config.seed,
                    "state_history": [{"state": RetrainingState.IDLE.value, "at": now.isoformat()}],
                    "new_labels_after": previous_run["started_at"].isoformat()
                    if previous_run is not None
                    else None,
                },
            )
        )

    try:
        failure_details: dict[str, Any] = {}
        promotion_previous_env: str | None = None
        persist_state_transition(engine, run_id, RetrainingState.DATA_CHECK, at=now)
        with engine.connect() as connection:
            all_events = _new_labels_after(connection, None)
            new_events = _new_labels_after(connection, previous_run)
        failure_details.update(
            {
                "new_labeled_count": len(new_events),
                "new_class_counts": {
                    str(label): int(count)
                    for label, count in (
                        new_events["observed_label"].value_counts().items()
                        if not new_events.empty
                        else []
                    )
                },
            }
        )
        all_report = validate_training_frame(
            all_events, {"min_new_labels": 1, "min_per_class": 1}
        )
        new_report = validate_training_frame(new_events, settings)
        validation_errors = [*all_report.errors, *new_report.errors]
        if validation_errors:
            reason = " ".join(dict.fromkeys(validation_errors))
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.REJECTED_DATA,
                details={
                    "validation_report": {
                        "row_count": new_report.row_count,
                        "class_counts": {
                            str(label): count for label, count in new_report.class_counts.items()
                        },
                        "errors": validation_errors,
                    }
                },
            )
            _finish_run(
                engine,
                run_id,
                ended_at=datetime.now(timezone.utc),
                details={"decision": "rejected_data"},
                failure_reason=reason,
            )
            return {
                "run_id": str(run_id),
                "state": RetrainingState.REJECTED_DATA.value,
                "decision": "rejected_data",
                "failure_reason": reason,
                "champion_version": settings.model_dir.name,
            }

        labeled = _labeled_frame(all_events)
        new_counts = (
            new_events["observed_label"].value_counts().to_dict()
            if not new_events.empty
            else {}
        )
        minimum_gates = _minimum_data_gates(
            len(new_events),
            {int(label): int(count) for label, count in new_counts.items()},
            settings,
        )
        if not all(gate["passed"] for gate in minimum_gates.values()):
            reason = "Insufficient newly labeled data for retraining."
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.REJECTED_DATA,
                details={"minimum_data_gates": minimum_gates},
            )
            _finish_run(
                engine,
                run_id,
                ended_at=datetime.now(timezone.utc),
                details={"decision": "rejected_data"},
                failure_reason=reason,
            )
            return {
                "run_id": str(run_id),
                "state": RetrainingState.REJECTED_DATA.value,
                "decision": "rejected_data",
                "failure_reason": reason,
                "minimum_data_gates": minimum_gates,
                "champion_version": settings.model_dir.name,
            }

        reference = clean(load_raw(config.raw_path))
        labeled["customerID"] = reference["customerID"].iloc[0]
        validate_cleaned(labeled, reference=reference)
        labeled = labeled.drop(columns=["customerID"])
        if labeled["Churn"].nunique() != 2:
            raise ValueError("Labeled training data must contain both churn classes.")

        snapshot = create_snapshot(all_events, config.snapshot_dir)
        dataset_version = snapshot.dataset_version
        failure_details["dataset_version"] = dataset_version
        with engine.begin() as connection:
            run_row = connection.execute(
                select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id)
            ).mappings().one()
            connection.execute(
                update(RetrainingRun)
                .where(RetrainingRun.run_id == run_id)
                .values(
                    dataset_version=dataset_version,
                    details={
                        **run_row["details"],
                        "new_labeled_count": len(new_events),
                        "new_class_counts": minimum_gates["minimum_per_class"]["actual"],
                        "training_labeled_count": len(labeled),
                        "minimum_data_gates": minimum_gates,
                        "snapshot_path": str(snapshot.data_path),
                        "snapshot_manifest": str(snapshot.manifest_path),
                    },
                )
            )

        temporal_split = split_time_aware(all_events)
        training_partition = _labeled_frame(temporal_split.new_training_part).drop(
            columns=["customerID"]
        )
        test_frame = _labeled_frame(temporal_split.evaluation_holdout).drop(
            columns=["customerID"]
        )
        train_frame, validation_frame = train_test_split(
            training_partition,
            test_size=0.15 / 0.70,
            stratify=training_partition["Churn"],
            random_state=config.seed,
        )
        persist_state_transition(engine, run_id, RetrainingState.TRAINING)
        numeric_columns = [
            column
            for column in EXPECTED_FEATURE_COLUMNS
            if EXPECTED_FEATURE_DTYPES[column] != "object"
        ]
        categorical_columns = [
            column for column in EXPECTED_FEATURE_COLUMNS if column not in numeric_columns
        ]
        pipeline = _make_pipeline(numeric_columns, categorical_columns, seed=config.seed)
        pipeline.fit(train_frame[EXPECTED_FEATURE_COLUMNS], train_frame["Churn"])

        validation_probabilities = pipeline.predict_proba(
            validation_frame[EXPECTED_FEATURE_COLUMNS]
        )[:, 1]
        threshold = max(
            THRESHOLD_GRID,
            key=lambda value: (
                f1_score(
                    validation_frame["Churn"],
                    validation_probabilities >= value,
                    zero_division=0,
                ),
                -value,
            ),
        )
        persist_state_transition(engine, run_id, RetrainingState.EVALUATION)

        champion = ModelStore(settings.model_dir)
        candidate_version = (
            f"{now.strftime('%Y%m%dT%H%M%SZ')}-{str(run_id).split('-')[0]}"
        )
        test_features = test_frame[EXPECTED_FEATURE_COLUMNS]
        y_test = test_frame["Churn"].to_numpy(dtype=np.int64)
        candidate_probabilities = pipeline.predict_proba(test_features)[:, 1]
        champion_probabilities = champion.active_model.predict_proba(test_features)[:, 1]
        candidate_metrics = _metrics(test_frame["Churn"], candidate_probabilities, threshold)
        champion_metrics = _metrics(
            test_frame["Churn"], champion_probabilities, champion.threshold
        )
        candidate_predictions = (candidate_probabilities >= threshold).astype(np.int64)
        champion_predictions = (
            champion_probabilities >= champion.threshold
        ).astype(np.int64)
        gates = evaluate_quality_gates(
            y_test,
            champion_predictions,
            candidate_predictions,
            test_frame["Contract"],
            settings,
            seed=config.seed + 1,
        )
        gates["minimum_data"] = minimum_gates
        gates["passed"] = gates["passed"] and all(
            gate["passed"] for gate in minimum_gates.values()
        )

        split_sizes = {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "shared_holdout": len(test_frame),
        }
        candidate_metrics["split_sizes"] = split_sizes
        candidate_metrics["threshold"] = float(threshold)
        details = {
            "new_labeled_count": len(new_events),
            "new_class_counts": minimum_gates["minimum_per_class"]["actual"],
            "training_labeled_count": len(labeled),
            "snapshot_path": str(snapshot.data_path),
            "snapshot_manifest": str(snapshot.manifest_path),
            "split_sizes": split_sizes,
            "champion_metrics": champion_metrics,
            "candidate_metrics": candidate_metrics,
            "candidate_threshold": float(threshold),
            "minimum_data_gates": minimum_gates,
            "quality_gates": gates,
        }
        ended_at = datetime.now(timezone.utc)
        metric_rows = {
            champion.model_version: {
                name: float(champion_metrics[name])
                for name in ("precision", "recall", "f1", "roc_auc", "pr_auc")
            },
            candidate_version: {
                name: float(candidate_metrics[name])
                for name in ("precision", "recall", "f1", "roc_auc", "pr_auc")
            },
        }

        if not gates["passed"]:
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.REJECTED_QUALITY,
                details={"quality_gates": gates},
            )
            _save_decision(
                engine,
                run_id,
                candidate_version,
                champion.model_version,
                "rejected",
                gates,
                metric_rows,
                len(test_frame),
                ended_at,
                details,
            )
            _finish_run(
                engine,
                run_id,
                ended_at=ended_at,
                details={"decision": "rejected_quality"},
                failure_reason="One or more candidate quality gates failed.",
            )
            return {
                "run_id": str(run_id),
                "state": RetrainingState.REJECTED_QUALITY.value,
                "decision": "rejected_quality",
                "candidate_version": candidate_version,
                "champion_before": champion.model_version,
                "dataset_version": dataset_version,
                "quality_gates": gates,
                "artifact_path": None,
                "api_restart_required": False,
            }

        try:
            candidate_path = _write_candidate(
                pipeline,
                candidate_metrics,
                dataset_version,
                split_sizes,
                run_id,
                candidate_version,
                config,
                config.seed,
            )
            failure_details.update(
                {"candidate_version": candidate_version, "artifact_path": str(candidate_path)}
            )
            smoke_model = ModelStore(candidate_path)
            smoke_features = {
                column: value.item() if isinstance(value, np.generic) else value
                for column, value in test_features.iloc[0].to_dict().items()
            }
            smoke_class, smoke_probability = smoke_model.predict(smoke_features)
            if smoke_class not in (0, 1) or not 0 <= smoke_probability <= 1:
                raise ValueError("Candidate artifact failed its prediction smoke test.")
        except Exception as exc:
            reason = _safe_failure_reason(run_id, exc)
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.REJECTED_ARTIFACT,
                details={"artifact_error_type": type(exc).__name__},
            )
            _finish_run(
                engine,
                run_id,
                ended_at=datetime.now(timezone.utc),
                details={"decision": "rejected_artifact"},
                failure_reason=reason,
                candidate_version=candidate_version,
            )
            return {
                "run_id": str(run_id),
                "state": RetrainingState.REJECTED_ARTIFACT.value,
                "decision": "rejected_artifact",
                "candidate_version": candidate_version,
                "failure_reason": reason,
                "champion_version": champion.model_version,
            }

        persist_state_transition(engine, run_id, RetrainingState.REGISTERED_CANDIDATE)
        persist_state_transition(engine, run_id, RetrainingState.PROMOTION)
        promotion_previous_env = (
            config.env_path.read_text(encoding="utf-8")
            if config.env_path.exists()
            else ""
        )
        promotion_previous_env = _write_model_dir(
            config.env_path, settings.model_dir, candidate_path
        )
        persist_state_transition(engine, run_id, RetrainingState.SERVING_SMOKE_TEST)
        serving_model = ModelStore(candidate_path)
        serving_class, serving_probability = serving_model.predict(smoke_features)
        if serving_class not in (0, 1) or not 0 <= serving_probability <= 1:
            raise ValueError("Promoted model failed the serving smoke test.")
        _save_decision(
            engine,
            run_id,
            candidate_version,
            champion.model_version,
            "promoted",
            gates,
            metric_rows,
            len(test_frame),
            datetime.now(timezone.utc),
            details,
            next_state=RetrainingState.SUCCEEDED,
        )

        return {
            "run_id": str(run_id),
            "state": RetrainingState.SUCCEEDED.value,
            "decision": "promoted",
            "candidate_version": candidate_version,
            "champion_before": champion.model_version,
            "dataset_version": dataset_version,
            "candidate_metrics": candidate_metrics,
            "champion_metrics": champion_metrics,
            "quality_gates": gates,
            "artifact_path": str(candidate_path),
            "api_restart_required": True,
        }
    except Exception as exc:
        failure_reason = _safe_failure_reason(run_id, exc)
        with engine.connect() as connection:
            current_state_value = connection.execute(
                select(RetrainingRun.__table__.c.state).where(
                    RetrainingRun.__table__.c.run_id == run_id
                )
            ).scalar_one()
        current_state = RetrainingState(current_state_value)
        if promotion_previous_env is not None:
            _restore_env(config.env_path, promotion_previous_env)
            if current_state in {
                RetrainingState.PROMOTION,
                RetrainingState.SERVING_SMOKE_TEST,
            }:
                persist_state_transition(engine, run_id, RetrainingState.ROLLBACK)
                current_state = RetrainingState.ROLLBACK
        elif current_state == RetrainingState.REGISTERED_CANDIDATE:
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.REJECTED_ARTIFACT,
                details={"artifact_error_type": type(exc).__name__},
            )
            current_state = RetrainingState.REJECTED_ARTIFACT
        elif current_state in {
            RetrainingState.DATA_CHECK,
            RetrainingState.TRAINING,
            RetrainingState.EVALUATION,
        }:
            persist_state_transition(
                engine,
                run_id,
                RetrainingState.FAILED_TRAINING,
                details={"failure_type": type(exc).__name__},
            )
            current_state = RetrainingState.FAILED_TRAINING
        _finish_run(
            engine,
            run_id,
            ended_at=datetime.now(timezone.utc),
            details={
                **failure_details,
                "failure_type": type(exc).__name__,
            },
            failure_reason=failure_reason,
            candidate_version=failure_details.get("candidate_version"),
        )
        raise RuntimeError(failure_reason) from None


def run_retraining(
    settings: Settings | None = None,
    engine: Engine | None = None,
    config: RetrainingConfig | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run one auditable manual retraining attempt, preserving the champion on any rejection."""
    runtime_settings = settings or Settings()
    run_config = config or RetrainingConfig()
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    db_engine = engine or create_db_engine(runtime_settings)
    owns_engine = engine is None
    try:
        lock_connection = _acquire_lock(db_engine)
    except Exception:
        if owns_engine:
            db_engine.dispose()
        raise
    try:
        return _run_locked(runtime_settings, db_engine, run_config, current_time)
    finally:
        try:
            _release_lock(lock_connection)
        finally:
            if owns_engine:
                db_engine.dispose()
