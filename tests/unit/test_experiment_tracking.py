"""Experiment results are flattened into MLflow metrics without inventing missing values."""

from __future__ import annotations

from scripts.experiment_tracking import experiment_metrics


def test_metrics_keep_measured_numbers_and_drop_missing_ones() -> None:
    record = {
        "label_coverage": 0.998,
        "time_to_detect_drift_seconds": None,
        "monitoring": {"drift_detected": True, "drift_share": 0.1, "run_id": "abc"},
        "performance": {
            "before_shift": {"f1": 0.61, "status": "ok", "class_counts": {"0": 5}},
            "during_shift": {"f1": float("nan")},
        },
        "retraining_attempts": [{"run_id": "r1"}],
    }

    metrics = experiment_metrics(record)

    assert metrics == {
        "label_coverage": 0.998,
        "monitoring.drift_detected": 1.0,
        "monitoring.drift_share": 0.1,
        "performance.before_shift.f1": 0.61,
        "retraining_attempts": 1.0,
    }


def test_an_empty_failed_record_has_no_invented_measurements() -> None:
    assert experiment_metrics({"status": "failed"}) == {"retraining_attempts": 0.0}
