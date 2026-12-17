"""Run reproducible, synthetic experiments against the local MLOps stack.

Run from the repository root with the Python 3.11 environment active and the API,
PostgreSQL, and MLflow services running. Each repetition is saved under docs/results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from numbers import Integral
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.core.model_loader import (  # noqa: E402
    EXPECTED_FEATURE_COLUMNS,
    EXPECTED_FEATURE_DTYPES,
)
from app.db.models import (  # noqa: E402
    ModelEvaluation,
    MonitoringRun,
    OutcomeLabel,
    PredictionEvent,
    RetrainingRun,
)
from app.db.session import create_db_engine  # noqa: E402
from app.monitoring.drift_report import DEFAULT_REFERENCE_PATH  # noqa: E402
from app.monitoring.labeled_metrics import compute_labeled_metrics  # noqa: E402
from app.monitoring.run_monitor import (  # noqa: E402
    MonitorConfig,
    _active_model_predictor,
    run_once,
)
from app.training.dataset import fetch_eligible_labeled_data  # noqa: E402
from app.training.mlflow_tracking import get_champion_alias_version  # noqa: E402
from app.training.promote import active_champion_version  # noqa: E402
from app.training.run_retraining import (  # noqa: E402
    RetrainingResult,
    RunRetrainingConfig,
    run_retraining,
)
from app.training.train import _make_pipeline  # noqa: E402
from scripts.experiment_tracking import log_experiment_result  # noqa: E402
from simulator.deliver_labels import deliver_labels  # noqa: E402
from simulator.pending_labels import DEFAULT_PENDING_LABELS_PATH  # noqa: E402
from simulator.replay import (  # noqa: E402
    DEFAULT_API_URL,
    DEFAULT_POOL_PATH,
    ReplaySummary,
    build_traffic,
    load_pool,
    replay,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
DEFAULT_REPLAY_ROWS = 1500
DEFAULT_REPLAY_RATE = 40.0
DEFAULT_API_ERROR_REQUESTS = 20
SCENARIOS = {
    "A": "baseline",
    "B": "feature_drift",
    "C": "concept_drift",
    "D": "concept_drift",
    "E": "baseline",
    "F": "baseline",
    "G": "baseline",
}
FAILURE_MODES = ("training_crash", "registry_outage", "broken_artifact", "bad_schema")
DEGRADATION_F1_DROP = 0.0


def calculate_rate(numerator: int, denominator: int) -> float | None:
    """Return a measured ratio, or None when its denominator is unavailable."""
    if (
        isinstance(numerator, bool)
        or isinstance(denominator, bool)
        or not isinstance(numerator, Integral)
        or not isinstance(denominator, Integral)
    ):
        raise ValueError("Rate counts must be non-negative integers.")
    numerator = int(numerator)
    denominator = int(denominator)
    if numerator < 0 or denominator < 0 or numerator > denominator:
        raise ValueError("Rate counts must satisfy 0 <= numerator <= denominator.")
    return numerator / denominator if denominator else None


def time_to_detect(
    injection_started_at: datetime,
    detected_at: datetime | None,
) -> float | None:
    """Return elapsed seconds from injection to detection, or None if not detected."""
    if detected_at is None:
        return None
    if (
        injection_started_at.tzinfo is None
        or injection_started_at.utcoffset() is None
        or detected_at.tzinfo is None
        or detected_at.utcoffset() is None
    ):
        raise ValueError("Detection timestamps must be timezone-aware.")
    elapsed = (detected_at - injection_started_at).total_seconds()
    if elapsed < 0:
        raise ValueError("Detection cannot occur before the injection starts.")
    return elapsed


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} to experiment JSON.")


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _safe_error(exc: Exception) -> dict[str, str]:
    message = str(exc)[:1000]
    message = re.sub(
        r"(?i)(postgresql(?:\+\w+)?://[^:/@\s]+:)[^@\s]+(@)",
        r"\1***\2",
        message,
    )
    message = re.sub(r"(?i)(password|passwd|token|secret)=\S+", r"\1=***", message)
    return {"type": type(exc).__name__, "message": message}


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _thresholds(settings: Settings) -> dict[str, int | float]:
    return {
        "drift_share_threshold": settings.drift_share_threshold,
        "monitor_min_rows": settings.monitor_min_rows,
        "monitor_window_size": settings.monitor_window_size,
        "min_labels": settings.min_labels,
        "min_new_labels": settings.min_new_labels,
        "min_per_class": settings.min_per_class,
        "gate_f1_margin": settings.gate_f1_margin,
        "gate_noninferiority_tol": settings.gate_noninferiority_tol,
        "gate_recall_floor": settings.gate_recall_floor,
        "gate_segment_max_drop": settings.gate_segment_max_drop,
        "cooldown_hours": settings.cooldown_hours,
        "bootstrap_n": settings.bootstrap_n,
        "degradation_f1_drop": DEGRADATION_F1_DROP,
    }


def _runtime_metadata() -> dict[str, Any]:
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": package_version("joblib"),
            "mlflow": package_version("mlflow"),
            "evidently": package_version("evidently"),
        },
        "docker_image_tag": os.getenv("DOCKER_IMAGE_TAG"),
    }


def _champion_state(
    settings: Settings,
    artifacts_dir: Path,
    api_url: str,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "artifact_version": None,
        "registry_version": None,
        "served_version": None,
        "served_source": None,
    }
    try:
        state["artifact_version"] = active_champion_version(
            artifacts_dir,
            fallback_version=Path(settings.model_dir).name,
        )
    except Exception as exc:  # noqa: BLE001 - preserve partial experiment evidence
        state["artifact_error"] = type(exc).__name__
    try:
        state["registry_version"] = get_champion_alias_version()
    except Exception as exc:  # noqa: BLE001 - record an unavailable registry observation
        state["registry_error"] = type(exc).__name__
    try:
        response = httpx.get(f"{api_url.rstrip('/')}/model-info", timeout=5.0)
        response.raise_for_status()
        model_info = response.json()
        state["served_version"] = model_info.get("version")
        state["served_source"] = model_info.get("source")
    except (httpx.HTTPError, ValueError) as exc:
        state["serving_error"] = type(exc).__name__
    return state


def _query_prediction_rows(
    engine,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    model_version: str | None = None,
    limit: int | None = None,
    newest_first: bool = False,
) -> pd.DataFrame:
    predictions = PredictionEvent.__table__
    labels = OutcomeLabel.__table__
    statement = select(
        predictions.c.prediction_id,
        predictions.c.event_time,
        predictions.c.predicted_class,
        predictions.c.predicted_probability,
        predictions.c.model_version,
        predictions.c.latency_ms,
        labels.c.observed_label,
        labels.c.label_time,
    )
    statement = statement.select_from(
        predictions.outerjoin(labels, labels.c.prediction_id == predictions.c.prediction_id)
    )
    if start is not None:
        statement = statement.where(predictions.c.event_time >= start)
    if end is not None:
        statement = statement.where(predictions.c.event_time <= end)
    if model_version is not None:
        statement = statement.where(predictions.c.model_version == model_version)
    ordering = predictions.c.event_time.desc() if newest_first else predictions.c.event_time.asc()
    statement = statement.order_by(ordering, predictions.c.prediction_id)
    if limit is not None:
        statement = statement.limit(limit)
    with engine.connect() as connection:
        rows = connection.execute(statement).mappings().all()
    frame = pd.DataFrame.from_records(
        rows,
        columns=[
            "prediction_id",
            "event_time",
            "predicted_class",
            "predicted_probability",
            "model_version",
            "latency_ms",
            "observed_label",
            "label_time",
        ],
    )
    if not frame.empty:
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
        frame["label_time"] = pd.to_datetime(frame["label_time"], utc=True)
        if newest_first:
            frame = frame.iloc[::-1].reset_index(drop=True)
    return frame


def _performance(frame: pd.DataFrame, min_labels: int) -> dict[str, Any]:
    result = compute_labeled_metrics(frame, min_labels=min_labels).as_dict()
    labeled = frame.dropna(subset=["observed_label"]) if "observed_label" in frame else frame
    result["class_counts"] = (
        {
            str(int(label)): int(count)
            for label, count in labeled["observed_label"].value_counts().sort_index().items()
        }
        if not labeled.empty
        else {}
    )
    return result


def _comparable_performance(
    engine,
    *,
    injection_started_at: datetime,
    replay_finished_at: datetime,
    champion_version: str | None,
    sample_limit: int,
    min_labels: int,
) -> dict[str, Any]:
    before = _query_prediction_rows(
        engine,
        end=injection_started_at,
        model_version=champion_version,
        limit=sample_limit,
        newest_first=True,
    )
    during = _query_prediction_rows(
        engine,
        start=injection_started_at,
        end=replay_finished_at,
        model_version=champion_version,
    )
    before_labeled = before.dropna(subset=["observed_label"])
    during_labeled = during.dropna(subset=["observed_label"])
    comparable_count = min(len(before_labeled), len(during_labeled))
    if comparable_count:
        comparable_before = before_labeled.tail(comparable_count)
        comparable_during = during_labeled.tail(comparable_count)
    else:
        comparable_before = before_labeled.iloc[0:0]
        comparable_during = during_labeled.iloc[0:0]
    return {
        "comparable_sample_count": comparable_count,
        "before": _performance(comparable_before, min_labels),
        "during": _performance(comparable_during, min_labels),
        "during_all_rows": during,
    }


def _experiment_row_counts(engine, start: datetime, end: datetime) -> dict[str, Any]:
    predictions = PredictionEvent.__table__
    labels = OutcomeLabel.__table__
    condition = (predictions.c.event_time >= start) & (predictions.c.event_time <= end)
    with engine.connect() as connection:
        total = connection.execute(
            select(func.count()).select_from(predictions).where(condition)
        ).scalar_one()
        labeled = connection.execute(
            select(func.count())
            .select_from(
                predictions.join(labels, labels.c.prediction_id == predictions.c.prediction_id)
            )
            .where(condition)
        ).scalar_one()
        class_rows = connection.execute(
            select(labels.c.observed_label, func.count())
            .select_from(
                predictions.join(labels, labels.c.prediction_id == predictions.c.prediction_id)
            )
            .where(condition)
            .group_by(labels.c.observed_label)
        ).all()
    return {
        "prediction_events": int(total),
        "labeled_events": int(labeled),
        "label_coverage": calculate_rate(int(labeled), int(total)),
        "class_counts": {str(int(label)): int(count) for label, count in class_rows},
    }


def _monitoring_record(engine, run_id: uuid.UUID) -> dict[str, Any]:
    table = MonitoringRun.__table__
    with engine.connect() as connection:
        row = connection.execute(select(table).where(table.c.run_id == run_id)).mappings().one()
    summary = row["drift_summary"] or {}
    return {
        "run_id": str(row["run_id"]),
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "window_start": row["window_start"],
        "window_end": row["window_end"],
        "sample_count": row["sample_count"],
        "labeled_count": row["labeled_count"],
        "drift_share": row["drift_share"],
        "drift_detected": row["drift_detected"],
        "report_uri": row["report_uri"],
        "performance": summary.get("performance"),
        "error": row["error"],
    }


def _retraining_record(engine, result: RetrainingResult) -> dict[str, Any]:
    run_id = uuid.UUID(result.run_id)
    table = RetrainingRun.__table__
    with engine.connect() as connection:
        row = connection.execute(select(table).where(table.c.run_id == run_id)).mappings().one()
        evaluations = (
            connection.execute(
                select(ModelEvaluation.__table__)
                .where(ModelEvaluation.run_id == run_id)
                .order_by(ModelEvaluation.id)
            )
            .mappings()
            .all()
        )
    return {
        "run_id": result.run_id,
        "final_state": result.final_state,
        "skipped": result.skipped,
        "active_champion": result.active_champion,
        "dataset_version": row["dataset_version"],
        "candidate_version": row["candidate_version"],
        "failure_reason": row["failure_reason"],
        "details": row["details"],
        "gate_results": list(result.gates),
        "evaluation_rows": [dict(evaluation) for evaluation in evaluations],
        "started_at": row["started_at"],
        "ended_at": row["ended_at"],
    }


def _bad_candidate_trainer(
    snapshot_train_df: pd.DataFrame,
    base_train_df: pd.DataFrame,
    *,
    seed: int,
    artifacts_dir: Path,
    dataset_hash: str | None,
    timeout_seconds: int,
    **_: Any,
) -> dict[str, Any]:
    del timeout_seconds
    training = pd.concat([base_train_df, snapshot_train_df], ignore_index=True)
    numeric = [column for column, dtype in EXPECTED_FEATURE_DTYPES.items() if dtype != "object"]
    categorical = [column for column in EXPECTED_FEATURE_COLUMNS if column not in numeric]
    model = _make_pipeline(numeric, categorical, seed=seed)
    model.set_params(classifier=DummyClassifier(strategy="constant", constant=0))
    model.fit(training[EXPECTED_FEATURE_COLUMNS], training["Churn"])

    version_id = f"experiment-bad-{uuid.uuid4().hex[:12]}"
    artifact_dir = Path(artifacts_dir) / version_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, artifact_dir / "model.joblib")
    (artifact_dir / "metrics.json").write_text(
        json.dumps({"threshold": 0.5, "sample_count": len(training)}, indent=2) + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "feature_schema.json").write_text(
        json.dumps(
            {"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    metadata = {
        "seed": seed,
        "dataset_sha256": dataset_hash,
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": package_version("joblib"),
        },
        "classifier": "DummyClassifier(strategy=constant, constant=0)",
    }
    (artifact_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "candidate_version": version_id,
        "artifact_path": artifact_dir,
        "metrics": {"threshold": 0.5, "sample_count": len(training)},
        "metadata": metadata,
    }


def _broken_artifact_trainer(
    snapshot_train_df: pd.DataFrame,
    base_train_df: pd.DataFrame,
    *,
    artifacts_dir: Path,
    **_: Any,
) -> dict[str, Any]:
    del snapshot_train_df, base_train_df
    version_id = f"experiment-broken-{uuid.uuid4().hex[:12]}"
    artifact_dir = Path(artifacts_dir) / version_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    return {
        "candidate_version": version_id,
        "artifact_path": artifact_dir,
        "metrics": {},
        "metadata": {},
    }


def _injected_training_crash(*args: Any, **kwargs: Any) -> dict[str, Any]:
    del args, kwargs
    raise RuntimeError("Controlled experiment failure: injected training crash.")


def _injected_bad_schema(engine) -> pd.DataFrame:
    frame = fetch_eligible_labeled_data(engine=engine)
    return frame.drop(columns=["Contract"], errors="ignore")


def _retraining_attempt(
    mode: str | None,
    *,
    seed: int,
    settings: Settings,
    engine,
    artifacts_dir: Path,
) -> dict[str, Any]:
    trigger = f"experiment_{mode}" if mode else "manual_experiment"
    runtime_config = RunRetrainingConfig(
        artifacts_dir=artifacts_dir,
        snapshot_root=PROJECT_ROOT / "data" / "processed" / "snapshots",
        base_train_path=PROJECT_ROOT / "data" / "reference" / "reference.parquet",
        training_timeout_seconds=int(os.getenv("TRAINING_TIMEOUT_SECONDS", "900")),
        seed=seed,
    )
    kwargs: dict[str, Any] = {}
    if mode == "training_crash":
        kwargs["trainer"] = _injected_training_crash
    elif mode == "broken_artifact":
        kwargs["trainer"] = _broken_artifact_trainer
    elif mode == "bad_schema":
        kwargs["data_loader"] = _injected_bad_schema
    elif mode == "bad_candidate":
        kwargs["trainer"] = _bad_candidate_trainer

    before = _champion_state(
        settings, artifacts_dir, os.getenv("EXPERIMENT_API_URL", DEFAULT_API_URL)
    )
    patched = (
        patch(
            "app.training.run_retraining.log_and_register_model",
            side_effect=ConnectionError("Controlled experiment failure: registry outage."),
        )
        if mode == "registry_outage"
        else None
    )
    try:
        if patched is None:
            result = run_retraining(
                trigger,
                settings=settings,
                engine=engine,
                config=runtime_config,
                **kwargs,
            )
        else:
            with patched:
                result = run_retraining(
                    trigger,
                    settings=settings,
                    engine=engine,
                    config=runtime_config,
                    **kwargs,
                )
        record = _retraining_record(engine, result)
    except Exception as exc:
        record = {"error": _safe_error(exc), "final_state": "EXPERIMENT_ERROR"}
    after = _champion_state(
        settings, artifacts_dir, os.getenv("EXPERIMENT_API_URL", DEFAULT_API_URL)
    )
    record["injection"] = mode
    record["champion_before"] = before
    record["champion_after"] = after
    observed_champions = (
        before.get("artifact_version") is not None
        and after.get("artifact_version") is not None
        and before.get("registry_error") is None
        and after.get("registry_error") is None
    )
    record["champion_unchanged"] = (
        before.get("artifact_version") == after.get("artifact_version")
        and before.get("registry_version") == after.get("registry_version")
        if observed_champions
        else None
    )
    if mode:
        if mode == "bad_candidate":
            safety_gate_failed = any(
                gate.get("name") == "safety_recall" and gate.get("passed") is False
                for gate in record.get("gate_results", [])
            )
            injection_exercised = (
                record.get("final_state") in {"REJECTED_QUALITY", "REJECTED_ARTIFACT"}
                and bool(record.get("candidate_version"))
                and safety_gate_failed
            )
        elif mode == "training_crash":
            injection_exercised = (record.get("details") or {}).get(
                "exception_type"
            ) == "RuntimeError"
        elif mode == "registry_outage":
            injection_exercised = (record.get("details") or {}).get(
                "exception_type"
            ) == "ConnectionError"
        elif mode == "broken_artifact":
            injection_exercised = (
                record.get("final_state") == "FAILED_TRAINING"
                and bool(record.get("candidate_version"))
                and (record.get("details") or {}).get("exception_type")
                in {"FileNotFoundError", "ValueError"}
            )
        else:
            validity_gate = next(
                (
                    gate
                    for gate in record.get("gate_results", [])
                    if gate.get("name") == "data_validity"
                ),
                {},
            )
            injection_exercised = (
                record.get("final_state") == "REJECTED_DATA"
                and validity_gate.get("passed") is False
                and "Contract" in str(validity_gate.get("reason", ""))
            )
        record["failure_injection_verified"] = (
            injection_exercised
            and record["champion_unchanged"] is True
            and not record.get("skipped", False)
        )
        record["no_invalid_promotion"] = (
            record["champion_unchanged"] is True and record.get("final_state") != "SUCCEEDED"
            if not record.get("skipped", False)
            else None
        )
    return record


def _run_operational_incident(api_url: str) -> dict[str, Any]:
    errors_before = _api_error_count(api_url)
    statuses: dict[str, int] = {}
    latencies_ms: list[float] = []
    with httpx.Client(base_url=api_url, timeout=5.0) as client:
        for _ in range(DEFAULT_API_ERROR_REQUESTS):
            started = time.perf_counter()
            response = client.post("/predict", json={})
            latencies_ms.append((time.perf_counter() - started) * 1000)
            statuses[str(response.status_code)] = statuses.get(str(response.status_code), 0) + 1
    errors_after = _api_error_count(api_url)
    return {
        "injected_request_count": DEFAULT_API_ERROR_REQUESTS,
        "http_status_counts": statuses,
        "http_error_rate": calculate_rate(
            sum(count for status, count in statuses.items() if int(status) >= 400),
            DEFAULT_API_ERROR_REQUESTS,
        ),
        "client_latency_ms_p50": float(np.percentile(latencies_ms, 50)),
        "client_latency_ms_p95": float(np.percentile(latencies_ms, 95)),
        "api_errors_total_before": errors_before,
        "api_errors_total_after": errors_after,
        "api_errors_total_delta": (
            errors_after - errors_before
            if errors_before is not None and errors_after is not None
            else None
        ),
        "incident_scope": (
            "Invalid empty request bodies; no model, database, or service was stopped."
        ),
    }


def _api_error_count(api_url: str) -> float | None:
    try:
        response = httpx.get(f"{api_url.rstrip('/')}/metrics", timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    return float(
        sum(
            sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
            if sample.name == "api_errors_total"
        )
    )


def _wait_for_serving(
    api_url: str,
    registry_version: str,
    timeout_seconds: int,
) -> datetime | None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{api_url.rstrip('/')}/model-info", timeout=3.0)
            if response.status_code == 200:
                model_info = response.json()
                if (
                    str(model_info.get("version")) == str(registry_version)
                    and model_info.get("source") == "registry"
                ):
                    return _utc_now()
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(1)
    return None


def _save_result(record: dict[str, Any], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    destination = results_dir / f"{record['run_id']}.json"
    record["result_path"] = str(destination)
    temporary = destination.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(
                _json_ready(record),
                indent=2,
                sort_keys=True,
                default=_json_default,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return destination


def _one_repetition(
    experiment: str,
    seed: int,
    repetition: int,
    settings: Settings,
    engine,
    artifacts_dir: Path,
    api_url: str,
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex
    started_at = _utc_now()
    record: dict[str, Any] = {
        "run_id": run_id,
        "experiment": experiment,
        "repetition": repetition,
        "scenario": SCENARIOS[experiment],
        "seed": seed,
        "git_commit": _git_commit(),
        "protocol": {
            "synthetic": True,
            "dataset_source": "public Telco Customer Churn dataset",
            "replay_rows": DEFAULT_REPLAY_ROWS,
            "replay_rate_per_second": DEFAULT_REPLAY_RATE,
            "label_delivery_delay_minutes": 0,
            "api_url": api_url,
            "runtime": _runtime_metadata(),
            "thresholds": _thresholds(settings),
            "pool_sha256": _sha256(DEFAULT_POOL_PATH),
            "reference_sha256": _sha256(DEFAULT_REFERENCE_PATH),
        },
        "started_at": started_at,
        "time_window": {"started_at": started_at},
        "champion_before": _champion_state(settings, artifacts_dir, api_url),
        "champion_after": None,
        "row_counts": {},
        "label_coverage": None,
        "monitoring": None,
        "performance": {},
        "time_to_detect_drift_seconds": None,
        "time_to_enough_labels_seconds": None,
        "time_to_serving_recovery_seconds": None,
        "retraining_attempts": [],
        "final_decision": "not_started",
        "errors": [],
    }
    try:
        pool = load_pool(DEFAULT_POOL_PATH)
        injection_started_at = _utc_now()
        with httpx.Client(base_url=api_url, timeout=10.0) as client:
            traffic = build_traffic(
                pool,
                SCENARIOS[experiment],
                DEFAULT_REPLAY_ROWS,
                np.random.default_rng(seed),
            )
            snapshot_dir = PROJECT_ROOT / "data" / "processed" / "experiments" / run_id
            snapshot_dir.mkdir(parents=True, exist_ok=False)
            snapshot_path = snapshot_dir / "traffic.parquet"
            snapshot = traffic.loc[:, [*EXPECTED_FEATURE_COLUMNS, "Churn"]]
            snapshot.to_parquet(snapshot_path, index=False)
            record["dataset_snapshot"] = {
                "path": snapshot_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": _sha256(snapshot_path),
                "row_count": len(snapshot),
                "class_counts": {
                    str(int(label)): int(count)
                    for label, count in snapshot["Churn"].value_counts().sort_index().items()
                },
            }
            replay_summary: ReplaySummary = replay(
                traffic,
                SCENARIOS[experiment],
                client,
                rate=DEFAULT_REPLAY_RATE,
            )
        replay_finished_at = _utc_now()
        record["time_window"]["injection_started_at"] = injection_started_at
        record["time_window"]["replay_finished_at"] = replay_finished_at
        record["replay"] = {
            "scenario": replay_summary.scenario,
            "requested": replay_summary.requested,
            "sent": replay_summary.sent,
            "failed": replay_summary.failed,
            "retries": replay_summary.retries,
        }

        with engine.begin() as connection:
            delivery = deliver_labels(
                connection,
                pending_labels_path=DEFAULT_PENDING_LABELS_PATH,
                min_age_minutes=0,
            )
        labels_completed_at = _utc_now()
        record["time_window"]["labels_completed_at"] = labels_completed_at
        record["label_delivery"] = {
            "delivered": delivery.delivered,
            "eligible_unlabeled": delivery.eligible_unlabeled,
            "without_pending_label": delivery.without_pending_label,
            "invalid_pending_rows": delivery.invalid_pending_rows,
            "conflicting_pending_ids": delivery.conflicting_pending_ids,
        }

        before_model = record["champion_before"]
        serving_version = before_model.get("served_version")
        all_experiment_rows = _query_prediction_rows(
            engine,
            start=injection_started_at,
            end=replay_finished_at,
        )
        comparison = _comparable_performance(
            engine,
            injection_started_at=injection_started_at,
            replay_finished_at=replay_finished_at,
            champion_version=serving_version,
            sample_limit=DEFAULT_REPLAY_ROWS,
            min_labels=settings.min_labels,
        )
        comparison.pop("during_all_rows")
        row_counts = _experiment_row_counts(engine, injection_started_at, replay_finished_at)
        record["row_counts"] = {
            **row_counts,
            "replay_requested": replay_summary.requested,
            "replay_sent": replay_summary.sent,
            "replay_failed": replay_summary.failed,
        }
        record["label_coverage"] = row_counts["label_coverage"]
        record["performance"] = {
            "comparable_sample_count": comparison["comparable_sample_count"],
            "before_shift": comparison["before"],
            "during_shift": comparison["during"],
            "monitoring_window": None,
        }
        if not all_experiment_rows.empty:
            latencies = all_experiment_rows["latency_ms"].dropna().to_numpy(dtype=float)
            record["api_latency_ms"] = {
                "sample_count": len(latencies),
                "p50": float(np.percentile(latencies, 50)) if len(latencies) else None,
                "p95": float(np.percentile(latencies, 95)) if len(latencies) else None,
            }

        monitor_config: MonitorConfig | None = None
        if replay_summary.sent:
            monitor_config = MonitorConfig(
                window_size=replay_summary.sent,
                min_rows=settings.monitor_min_rows,
                drift_share_threshold=settings.drift_share_threshold,
                min_labels=settings.min_labels,
                reference_path=DEFAULT_REFERENCE_PATH,
                reports_dir=PROJECT_ROOT / "reports" / "monitoring",
            )
            monitor_result = run_once(
                engine,
                monitor_config,
                _active_model_predictor(artifacts_dir, Path(settings.model_dir).name),
            )
            monitor = _monitoring_record(engine, monitor_result.run_id)
            record["monitoring"] = monitor
            record["performance"]["monitoring_window"] = monitor.get("performance")
            detection_at = monitor.get("finished_at") if monitor.get("drift_detected") else None
            record["time_to_detect_drift_seconds"] = time_to_detect(
                injection_started_at,
                detection_at,
            )
            label_times = all_experiment_rows["label_time"].dropna().sort_values()
            if len(label_times) >= settings.min_labels:
                enough_labels_at = label_times.iloc[settings.min_labels - 1].to_pydatetime()
                record["time_to_enough_labels_seconds"] = time_to_detect(
                    injection_started_at,
                    enough_labels_at,
                )

        before_metrics = comparison["before"]
        during_metrics = comparison["during"]
        before_f1 = before_metrics.get("f1")
        during_f1 = during_metrics.get("f1")
        measured_degradation = (
            before_f1 is not None
            and during_f1 is not None
            and during_f1 < before_f1 - DEGRADATION_F1_DROP
        )
        record["measured_degradation"] = {
            "detected": measured_degradation,
            "comparison": "during_shift_f1 < before_shift_f1",
            "before_f1": before_f1,
            "during_f1": during_f1,
            "sample_count": comparison["comparable_sample_count"],
        }
        if measured_degradation and record["monitoring"]:
            record["time_window"]["degradation_detected_at"] = record["monitoring"].get(
                "finished_at"
            )

        if experiment == "G":
            record["operational_incident"] = _run_operational_incident(api_url)
            if monitor_config is not None:
                incident_result = run_once(
                    engine,
                    monitor_config,
                    _active_model_predictor(artifacts_dir, Path(settings.model_dir).name),
                )
                incident_monitor = _monitoring_record(engine, incident_result.run_id)
                record["operational_incident"]["monitoring_run_id"] = incident_monitor["run_id"]
                record["operational_incident"]["drift_detected_after_incident"] = incident_monitor[
                    "drift_detected"
                ]

        attempts: list[dict[str, Any]] = []
        should_retrain = experiment in {"D", "E", "F"}
        if experiment == "C":
            should_retrain = measured_degradation and row_counts["labeled_events"] >= (
                settings.min_new_labels
            )
        if experiment == "B":
            should_retrain = measured_degradation and row_counts["labeled_events"] >= (
                settings.min_new_labels
            )

        if should_retrain and experiment != "F":
            mode = "bad_candidate" if experiment == "E" else None
            attempt = _retraining_attempt(
                mode,
                seed=seed,
                settings=settings,
                engine=engine,
                artifacts_dir=artifacts_dir,
            )
            attempts.append(attempt)
        elif experiment == "F":
            class_counts = row_counts["class_counts"]
            enough_rows = row_counts["labeled_events"] >= settings.min_new_labels
            enough_per_class = all(
                class_counts.get(str(label), 0) >= settings.min_per_class for label in (0, 1)
            )
            if enough_rows and enough_per_class:
                for mode in FAILURE_MODES:
                    attempts.append(
                        _retraining_attempt(
                            mode,
                            seed=seed,
                            settings=settings,
                            engine=engine,
                            artifacts_dir=artifacts_dir,
                        )
                    )
            else:
                record["retraining_not_started_reason"] = (
                    "Failure injection requires enough newly labeled rows and MIN_PER_CLASS "
                    "examples for both classes."
                )
        elif experiment == "C" and measured_degradation:
            record["retraining_not_started_reason"] = (
                "Measured degradation was present but there were fewer than MIN_NEW_LABELS labels."
            )
        elif experiment == "B":
            if measured_degradation:
                record["retraining_not_started_reason"] = (
                    "Measured degradation was present but there were fewer than MIN_NEW_LABELS "
                    "labels."
                )
            else:
                record["retraining_not_started_reason"] = (
                    "Feature drift alone never starts retraining; a measured degradation is "
                    "required."
                )
        record["retraining_attempts"] = attempts
        attempted_runs = [attempt for attempt in attempts if not attempt.get("skipped")]
        failed_runs = sum(
            attempt.get("final_state") == "FAILED_TRAINING" for attempt in attempted_runs
        )
        record["retraining_failure_rate"] = calculate_rate(failed_runs, len(attempted_runs))
        record["promotion_error_count"] = sum(
            (
                attempt.get("final_state") != "SUCCEEDED"
                and attempt.get("champion_unchanged") is False
            )
            or (
                attempt.get("final_state") == "SUCCEEDED"
                and (
                    not attempt.get("gate_results")
                    or not all(gate.get("passed") for gate in attempt["gate_results"])
                )
            )
            for attempt in attempts
        )
        if experiment == "E":
            bad_candidate_attempt = next(
                (attempt for attempt in attempts if attempt.get("injection") == "bad_candidate"),
                None,
            )
            attempted_bad_candidate = bool(
                bad_candidate_attempt and bad_candidate_attempt.get("candidate_version")
            )
            record["correct_rejection_rate"] = (
                calculate_rate(
                    int(bad_candidate_attempt.get("failure_injection_verified") is True),
                    1,
                )
                if attempted_bad_candidate
                else None
            )
        elif experiment == "F":
            injected = [attempt for attempt in attempts if not attempt.get("skipped")]
            verified = sum(
                attempt.get("failure_injection_verified") is True for attempt in injected
            )
            record["correct_rejection_rate"] = calculate_rate(verified, len(injected))
        paired_evaluations = [
            {
                "retraining_run_id": attempt["run_id"],
                "final_state": attempt.get("final_state"),
                "candidate_version": attempt.get("candidate_version"),
                "evaluation_rows": attempt["evaluation_rows"],
                "holdout_protocol": "time_aware_holdout",
            }
            for attempt in attempts
            if attempt.get("evaluation_rows")
        ]
        record["paired_evaluations"] = paired_evaluations
        record["recovery_performance"] = [
            evaluation
            for evaluation in paired_evaluations
            if evaluation["final_state"] == "SUCCEEDED"
        ]

        recovery_started = record["time_window"].get("degradation_detected_at")
        for attempt in attempts:
            if attempt.get("final_state") == "SUCCEEDED" and not attempt.get("skipped"):
                expected_version = attempt["champion_after"].get("registry_version")
                if expected_version and recovery_started:
                    served_at = _wait_for_serving(
                        api_url,
                        str(expected_version),
                        max(10, settings.model_poll_seconds * 2 + 5),
                    )
                    record["time_window"]["approved_serving_at"] = served_at
                    record["time_to_serving_recovery_seconds"] = time_to_detect(
                        recovery_started,
                        served_at,
                    )
                    if served_at is None:
                        record["serving_recovery_timeout_seconds"] = max(
                            10, settings.model_poll_seconds * 2 + 5
                        )
                break

        if experiment == "A":
            drift_alert = bool((record.get("monitoring") or {}).get("drift_detected"))
            record["baseline_false_drift_alerts"] = int(drift_alert)
            record["baseline_monitoring_runs"] = 1 if record.get("monitoring") else 0
            record["baseline_false_drift_alert_rate"] = calculate_rate(
                int(drift_alert),
                record["baseline_monitoring_runs"],
            )
            record["final_decision"] = "FALSE_DRIFT_ALERT" if drift_alert else "BASELINE_STABLE"
        elif experiment == "B":
            if attempts:
                record["final_decision"] = attempts[-1].get(
                    "final_state",
                    "ATTEMPT_RECORDED",
                )
            elif measured_degradation:
                record["final_decision"] = "DEGRADATION_INSUFFICIENT_LABELS"
            else:
                record["final_decision"] = "INVESTIGATE_DRIFT_ONLY"
        elif experiment == "C":
            if attempts:
                record["final_decision"] = attempts[-1].get("final_state", "ATTEMPT_RECORDED")
            elif measured_degradation:
                record["final_decision"] = "DEGRADATION_INSUFFICIENT_LABELS"
            else:
                record["final_decision"] = "DEGRADATION_NOT_MEASURED"
        elif attempts:
            record["final_decision"] = attempts[-1].get("final_state", "ATTEMPT_RECORDED")
        else:
            record["final_decision"] = "NO_RETRAINING"
        record["status"] = "completed"
    except Exception as exc:
        record["status"] = "failed"
        record["errors"].append(_safe_error(exc))
        record["final_decision"] = "EXPERIMENT_FAILED"
    finally:
        record["finished_at"] = _utc_now()
        record["time_window"]["finished_at"] = record["finished_at"]
        record["champion_after"] = _champion_state(settings, artifacts_dir, api_url)
    return record


def run_experiments(
    experiment: str,
    seed: int,
    repetitions: int,
    *,
    results_dir: Path = RESULTS_DIR,
    track: Callable[[dict[str, Any], Path], str] = log_experiment_result,
) -> list[dict[str, Any]]:
    """Run repetitions, preserving each result even if that repetition fails.

    Each saved result is passed to ``track`` (MLflow by default) and its run ID is kept.
    """
    if experiment not in SCENARIOS:
        raise ValueError(f"experiment must be one of {', '.join(SCENARIOS)}.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    if repetitions < 1:
        raise ValueError("repetitions must be at least one.")

    api_url = os.getenv("EXPERIMENT_API_URL", DEFAULT_API_URL)
    results: list[dict[str, Any]] = []
    for repetition in range(1, repetitions + 1):
        repetition_seed = seed + repetition - 1
        engine = None
        settings = None
        try:
            settings = Settings()
            artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", settings.model_dir.parent))
            engine = create_db_engine(settings)
            result = _one_repetition(
                experiment,
                repetition_seed,
                repetition,
                settings,
                engine,
                artifacts_dir,
                api_url,
            )
        except Exception as exc:
            result = {
                "run_id": uuid.uuid4().hex,
                "experiment": experiment,
                "repetition": repetition,
                "scenario": SCENARIOS[experiment],
                "seed": repetition_seed,
                "git_commit": _git_commit(),
                "started_at": _utc_now(),
                "finished_at": _utc_now(),
                "status": "failed",
                "final_decision": "EXPERIMENT_SETUP_FAILED",
                "errors": [_safe_error(exc)],
                "thresholds": _thresholds(settings) if settings is not None else None,
                "champion_before": None,
                "champion_after": None,
                "row_counts": {},
                "label_coverage": None,
                "monitoring": None,
                "retraining_attempts": [],
            }
        finally:
            if engine is not None:
                engine.dispose()
        result_path = _save_result(result, results_dir)
        try:
            result["mlflow_run_id"] = track(result, result_path)
        except Exception as exc:  # the JSON file is already saved; MLflow is a copy
            result["mlflow_run_id"] = None
            print(f"  mlflow_logging_failed={type(exc).__name__}: {exc}")
        results.append(result)
        _print_result(result)
    if experiment == "A":
        false_alerts = sum(result.get("baseline_false_drift_alerts", 0) for result in results)
        monitor_runs = sum(result.get("baseline_monitoring_runs", 0) for result in results)
        print(
            "baseline_false_drift_alerts="
            f"{false_alerts}/{monitor_runs} rate="
            f"{calculate_rate(false_alerts, monitor_runs)}"
        )
    return results


def _print_result(record: dict[str, Any]) -> None:
    monitoring = record.get("monitoring") or {}
    retraining_ids = [
        attempt["run_id"]
        for attempt in record.get("retraining_attempts", [])
        if attempt.get("run_id")
    ]
    candidate_versions = [
        attempt["candidate_version"]
        for attempt in record.get("retraining_attempts", [])
        if attempt.get("candidate_version")
    ]
    print(
        f"experiment_run_id={record['run_id']} experiment={record['experiment']} "
        f"repetition={record['repetition']} decision={record['final_decision']}"
    )
    print(f"  monitoring_run_id={monitoring.get('run_id')} " f"retraining_run_ids={retraining_ids}")
    print(
        f"  champion_before={(record.get('champion_before') or {}).get('served_version')} "
        f"champion_after={(record.get('champion_after') or {}).get('served_version')}"
    )
    print(f"  candidate_versions={candidate_versions}")
    print(f"  result={record.get('result_path')} mlflow_run_id={record.get('mlflow_run_id')}")
    for error in record.get("errors", []):
        print(f"  error={error['type']}: {error['message']}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiment",
        choices=[*sorted(SCENARIOS), "all"],
        required=True,
        help="One experiment letter, or 'all' to run A-G in order.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.repetitions < 1:
        parser.error("--repetitions must be at least one")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    experiments = sorted(SCENARIOS) if args.experiment == "all" else [args.experiment]
    results = [
        result
        for experiment in experiments
        for result in run_experiments(experiment, args.seed, args.repetitions)
    ]
    return 1 if any(result.get("status") != "completed" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
