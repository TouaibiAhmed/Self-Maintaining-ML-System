"""Unit tests for exported monitoring metrics."""

from __future__ import annotations

import math
from contextlib import contextmanager
from uuid import uuid4

import app.monitoring.run_monitor as run_monitor_module
from app.monitoring.metrics import MONITOR_REGISTRY, monitor_runs_total
from app.monitoring.run_monitor import MonitorConfig, MonitorResult, run_once


class SavepointEngine:
    @contextmanager
    def begin(self):
        yield object()


def _sample_value(name: str, labels: dict[str, str] | None = None) -> float:
    expected_labels = labels or {}
    for family in MONITOR_REGISTRY.collect():
        for sample in family.samples:
            if sample.name == name and all(
                sample.labels.get(key) == value for key, value in expected_labels.items()
            ):
                return sample.value
    raise AssertionError(f"Metric sample {name!r} with labels {expected_labels!r} not found")


def _run_with_result(monkeypatch, result: MonitorResult) -> MonitorResult:
    config = MonitorConfig(
        window_size=1000,
        min_rows=800,
        drift_share_threshold=0.05,
        min_labels=100,
    )
    monkeypatch.setattr(
        run_monitor_module,
        "run_monitoring",
        lambda connection, config, predict_proba, run_id=None: result,
    )
    return run_once(SavepointEngine(), config, lambda features: None)


def test_successful_monitor_run_updates_drift_and_performance_gauges(monkeypatch) -> None:
    monitor_runs_total.clear()
    result = MonitorResult(
        run_id=uuid4(),
        status="ok",
        sample_count=1000,
        labeled_count=250,
        drift_share=0.105,
        drift_detected=True,
        summary={
            "performance": {
                "status": "ok",
                "sample_count": 250,
                "label_coverage": 0.25,
                "f1": 0.61,
                "recall": 0.72,
            }
        },
    )

    assert _run_with_result(monkeypatch, result) is result

    assert _sample_value("drift_detected") == 1
    assert _sample_value("drift_share") == 0.105
    assert _sample_value("monitor_sample_count") == 1000
    assert _sample_value("label_coverage") == 0.25
    assert _sample_value("labeled_f1") == 0.61
    assert _sample_value("labeled_recall") == 0.72
    assert _sample_value("labeled_sample_count") == 250
    assert _sample_value("last_monitor_success_timestamp_seconds") > 0
    assert _sample_value("monitor_runs_total", {"status": "ok"}) >= 1


def test_unknown_performance_is_exported_as_nan_not_zero(monkeypatch) -> None:
    result = MonitorResult(
        run_id=uuid4(),
        status="insufficient_data",
        sample_count=50,
        labeled_count=10,
        summary={
            "performance": {
                "status": "unknown",
                "sample_count": 10,
                "label_coverage": 0.2,
                "f1": None,
                "recall": None,
            }
        },
    )

    _run_with_result(monkeypatch, result)

    assert math.isnan(_sample_value("labeled_f1"))
    assert math.isnan(_sample_value("labeled_recall"))
    assert math.isnan(_sample_value("drift_share"))
    assert math.isnan(_sample_value("drift_detected"))
    assert _sample_value("monitor_runs_total", {"status": "insufficient_data"}) >= 1
