from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.training.data_validation import TrainingFrameReport, validate_training_frame
from app.training.promote import apply_gates


@pytest.fixture
def policy_settings(tmp_path: Path) -> Settings:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    return Settings(
        model_dir=model_dir,
        log_level="INFO",
        max_body_bytes=1_000_000,
        database_url="postgresql://user:password@localhost/test",
        min_new_labels=200,
        min_per_class=30,
        bootstrap_n=10,
    )


def _training_frame(rows: int = 220) -> pd.DataFrame:
    frame: dict[str, object] = {
        column: ["Female" if column == "gender" else "Yes"] * rows
        for column in EXPECTED_FEATURE_COLUMNS
        if column not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    }
    frame.update(
        {
            "SeniorCitizen": [0] * rows,
            "tenure": [index % 73 for index in range(rows)],
            "MonthlyCharges": [45.5] * rows,
            "TotalCharges": [100.0] * rows,
            "prediction_id": [f"prediction-{index}" for index in range(rows)],
            "event_time": pd.date_range("2025-01-01", periods=rows, tz="UTC"),
            "Churn": [index % 2 for index in range(rows)],
        }
    )
    return pd.DataFrame(frame)


def _evaluation() -> dict[str, object]:
    return {
        "champion": {"f1": 0.70, "recall": 0.70},
        "candidate": {"f1": 0.75, "recall": 0.80},
        "bootstrap_ci": {"low": 0.01, "high": 0.10},
        "segment_f1": {
            "champion": {"Month-to-month": 0.70, "One year": 0.70},
            "candidate": {"Month-to-month": 0.70, "One year": 0.70},
        },
    }


def _candidate_metadata(path: Path, *, seed: int = 42) -> None:
    path.mkdir()
    (path / "run_metadata.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "dataset_sha256": "d" * 64,
                "git_commit": "test-commit",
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


@pytest.mark.parametrize(
    ("failed_gate", "report_change", "evaluation_change", "smoke_test", "seed"),
    [
        ("data_validity", "invalid", "normal", True, 42),
        ("minimum_data", "too_few", "normal", True, 42),
        ("primary_metric", "normal", "poor_f1", True, 42),
        ("safety_recall", "normal", "poor_recall", True, 42),
        ("segment_check", "normal", "poor_segment", True, 42),
        ("artifact_smoke_test", "normal", "normal", False, 42),
        ("reproducibility_metadata", "normal", "normal", True, 7),
    ],
)
def test_each_quality_gate_fails_closed_independently(
    tmp_path: Path,
    policy_settings: Settings,
    failed_gate: str,
    report_change: str,
    evaluation_change: str,
    smoke_test: bool,
    seed: int,
) -> None:
    report = validate_training_frame(_training_frame(), policy_settings)
    if report_change == "invalid":
        report = replace(report, data_errors=("duplicate prediction IDs",))
    elif report_change == "too_few":
        report = replace(report, row_count=10, class_counts={0: 5, 1: 5})

    evaluation = _evaluation()
    if evaluation_change == "poor_f1":
        evaluation["candidate"] = {"f1": 0.65, "recall": 0.80}
    elif evaluation_change == "poor_recall":
        evaluation["candidate"] = {"f1": 0.80, "recall": 0.50}
    elif evaluation_change == "poor_segment":
        evaluation["segment_f1"] = {
            "champion": {"Month-to-month": 0.90},
            "candidate": {"Month-to-month": 0.70},
        }

    artifact = tmp_path / "candidate"
    _candidate_metadata(artifact, seed=seed)
    gates = apply_gates(
        report,
        evaluation,
        artifact,
        settings=policy_settings,
        expected_seed=42,
        dataset_hash="d" * 64,
        artifact_smoke_test=smoke_test,
    )

    failed = {gate.name for gate in gates if not gate.passed}
    assert failed == {failed_gate}


def test_training_frame_report_identifies_schema_and_minimum_failures(
    policy_settings: Settings,
) -> None:
    frame = _training_frame(20).drop(columns=["tenure"])
    report: TrainingFrameReport = validate_training_frame(frame, policy_settings)

    assert not report.is_valid
    assert any("tenure" in error for error in report.data_errors)
    assert any("Too few rows" in error for error in report.minimum_errors)
