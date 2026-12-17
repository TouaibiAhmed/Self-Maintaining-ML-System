import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import run_experiment
from scripts.run_experiment import calculate_rate, time_to_detect


def test_calculate_rate_returns_observed_ratio() -> None:
    assert calculate_rate(3, 12) == pytest.approx(0.25)


def test_calculate_rate_returns_none_for_empty_denominator() -> None:
    assert calculate_rate(0, 0) is None


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    [(-1, 2), (3, 2), (1, -2), (True, 1), (1.5, 2)],
)
def test_calculate_rate_rejects_invalid_counts(numerator, denominator) -> None:
    with pytest.raises(ValueError, match="Rate counts"):
        calculate_rate(numerator, denominator)


def test_time_to_detect_returns_elapsed_seconds() -> None:
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    detected = started + timedelta(seconds=12, milliseconds=500)

    assert time_to_detect(started, detected) == pytest.approx(12.5)


def test_time_to_detect_is_unknown_when_no_detection_occurs() -> None:
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)

    assert time_to_detect(started, None) is None


def test_time_to_detect_rejects_naive_or_pre_injection_timestamps() -> None:
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="timezone-aware"):
        time_to_detect(datetime(2026, 1, 1), started)
    with pytest.raises(ValueError, match="before the injection"):
        time_to_detect(started, started - timedelta(seconds=1))


def test_setup_failure_still_writes_a_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_settings() -> None:
        raise RuntimeError("configuration unavailable")

    monkeypatch.setattr(run_experiment, "Settings", fail_settings)

    tracked: list[str] = []

    def track(record, path) -> str:
        tracked.append(record["run_id"])
        return "mlflow-run-1"

    results = run_experiment.run_experiments(
        "A",
        seed=3,
        repetitions=1,
        results_dir=tmp_path,
        track=track,
    )

    result_path = Path(results[0]["result_path"])
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert tracked == [results[0]["run_id"]]
    assert results[0]["mlflow_run_id"] == "mlflow-run-1"
    assert results[0]["status"] == "failed"
    assert saved["final_decision"] == "EXPERIMENT_SETUP_FAILED"
    assert saved["errors"][0]["type"] == "RuntimeError"


def test_non_finite_measurements_are_saved_as_null() -> None:
    assert run_experiment._json_ready({"metric": float("nan")}) == {"metric": None}


def test_mlflow_outage_does_not_lose_the_saved_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_settings() -> None:
        raise RuntimeError("configuration unavailable")

    def mlflow_down(record, path) -> str:
        raise ConnectionError("MLflow unavailable")

    monkeypatch.setattr(run_experiment, "Settings", fail_settings)

    (result,) = run_experiment.run_experiments(
        "A", seed=3, repetitions=1, results_dir=tmp_path, track=mlflow_down
    )

    assert result["mlflow_run_id"] is None
    assert Path(result["result_path"]).is_file()
