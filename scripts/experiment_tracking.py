"""Log experiment results (docs/results/*.json) to MLflow and read them back for the demo UI.

The JSON files stay the source of truth; MLflow is the searchable copy. Logging is idempotent:
a result whose run ID is already in MLflow is skipped. Run this file to log every saved result.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from app.training.mlflow_tracking import MlflowTrackingSettings  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "docs" / "results"
EXPERIMENT_NAME = "churn-system-experiments"
RESULT_ID_TAG = "experiment_run_id"
# Parts of a result record that hold measurements; every finite number inside becomes a metric.
METRIC_SOURCES = (
    "label_coverage",
    "time_to_detect_drift_seconds",
    "time_to_enough_labels_seconds",
    "time_to_serving_recovery_seconds",
    "baseline_false_drift_alert_rate",
    "correct_rejection_rate",
    "promotion_error_count",
    "monitoring",
    "performance",
    "measured_degradation",
    "api_latency_ms",
    "replay",
    "operational_incident",
)
SKIPPED_KEYS = {"class_counts", "min_labels", "total_count", "injected_request_count"}


def experiment_metrics(record: Mapping[str, Any]) -> dict[str, float]:
    """Flatten the measured numbers of one result; missing measurements are left out."""
    metrics: dict[str, float] = {}

    def visit(name: str, value: Any) -> None:
        if isinstance(value, bool):
            metrics[name] = float(value)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            metrics[name] = float(value)
        elif isinstance(value, Mapping):
            for key, item in value.items():
                if key not in SKIPPED_KEYS:
                    visit(f"{name}.{key}", item)

    for source in METRIC_SOURCES:
        visit(source, record.get(source))
    metrics["retraining_attempts"] = float(len(record.get("retraining_attempts") or []))
    return metrics


def _client(settings: MlflowTrackingSettings | None) -> MlflowClient:
    uri = (settings or MlflowTrackingSettings()).mlflow_tracking_uri
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _experiment_id(client: MlflowClient) -> str:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is not None:
        return experiment.experiment_id
    return client.create_experiment(
        EXPERIMENT_NAME,
        tags={"mlflow.note.content": "Synthetic MLOps system experiments A-G."},
    )


def log_experiment_result(
    record: Mapping[str, Any],
    result_path: Path,
    *,
    settings: MlflowTrackingSettings | None = None,
) -> str:
    """Log one result as an MLflow run and return that run's ID (existing runs are reused)."""
    client = _client(settings)
    experiment_id = _experiment_id(client)
    existing = client.search_runs(
        [experiment_id], filter_string=f"tags.{RESULT_ID_TAG} = '{record['run_id']}'"
    )
    if existing:
        return existing[0].info.run_id
    run = client.create_run(
        experiment_id,
        run_name=f"{record['experiment']} {record.get('scenario', '')} seed {record.get('seed')}",
        tags={
            RESULT_ID_TAG: str(record["run_id"]),
            "experiment": str(record["experiment"]),
            "scenario": str(record.get("scenario", "")),
            "repetition": str(record.get("repetition", "")),
            "final_decision": str(record.get("final_decision", "")),
            "status": str(record.get("status", "")),
            "git_commit": str(record.get("git_commit") or "unknown"),
            "synthetic": "true",
        },
    )
    run_id = run.info.run_id
    try:
        thresholds = (record.get("protocol") or {}).get("thresholds") or record.get("thresholds")
        params = {"seed": record.get("seed"), **(thresholds or {})}
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in experiment_metrics(record).items():
            client.log_metric(run_id, key, value)
        client.log_artifact(run_id, str(result_path))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def fetch_experiment_runs(settings: MlflowTrackingSettings | None = None) -> pd.DataFrame:
    """Return one row per logged experiment result, newest first (empty if none)."""
    client = _client(settings)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return pd.DataFrame()
    runs = client.search_runs(
        [experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=500
    )
    rows = []
    for run in runs:
        metrics, tags = run.data.metrics, run.data.tags
        rows.append(
            {
                "experiment": tags.get("experiment", ""),
                "scenario": tags.get("scenario", ""),
                "seed": run.data.params.get("seed"),
                "status": tags.get("status", ""),
                "final_decision": tags.get("final_decision", ""),
                "drift_detected": metrics.get("monitoring.drift_detected"),
                "drift_share": metrics.get("monitoring.drift_share"),
                "f1_before": metrics.get("performance.before_shift.f1"),
                "f1_during": metrics.get("performance.during_shift.f1"),
                "label_coverage": metrics.get("label_coverage"),
                "seconds_to_detect": metrics.get("time_to_detect_drift_seconds"),
                "retraining_attempts": metrics.get("retraining_attempts"),
                "started_at": pd.to_datetime(run.info.start_time, unit="ms", utc=True),
                "mlflow_run_id": run.info.run_id,
            }
        )
    return pd.DataFrame(rows)


def log_saved_results(results_dir: Path = RESULTS_DIR) -> int:
    """Log every saved result file that MLflow does not have yet; return how many were seen."""
    paths = sorted(results_dir.glob("*.json"))
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.name} -> mlflow run {log_experiment_result(record, path)}")
    return len(paths)


if __name__ == "__main__":
    print(f"{log_saved_results()} result files are in MLflow experiment '{EXPERIMENT_NAME}'.")
