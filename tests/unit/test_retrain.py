from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.training.retrain import (
    _labeled_frame,
    _minimum_data_gates,
    _restore_env,
    _safe_failure_reason,
    _write_model_dir,
    cooldown_active,
    evaluate_quality_gates,
)


def _settings() -> Settings:
    return Settings()


def test_quality_gates_accept_candidate_with_clear_f1_gain() -> None:
    truth = np.tile([0, 1], 500)
    champion = truth.copy()
    candidate = truth.copy()
    positive_rows = np.flatnonzero(truth == 1)
    champion[positive_rows[:100]] = 0
    candidate[positive_rows[:10]] = 0
    contracts = pd.Series(np.resize(["Month-to-month", "One year", "Two year"], len(truth)))

    result = evaluate_quality_gates(
        truth, champion, candidate, contracts, _settings(), seed=42
    )

    assert result["passed"] is True
    assert result["f1_policy"]["difference"] >= 0.01
    assert result["recall_floor"]["passed"] is True
    assert result["paired_bootstrap_f1_difference"]["passed"] is True
    assert result["contract_segments"]["passed"] is True


def test_quality_gates_reject_candidate_below_recall_floor() -> None:
    truth = np.tile([0, 1], 300)
    champion = truth.copy()
    candidate = np.zeros_like(truth)
    contracts = pd.Series(np.resize(["Month-to-month", "One year", "Two year"], len(truth)))

    result = evaluate_quality_gates(
        truth, champion, candidate, contracts, _settings(), seed=42
    )

    assert result["passed"] is False
    assert result["recall_floor"]["passed"] is False
    assert result["f1_policy"]["passed"] is False


def test_contract_segment_gate_rejects_large_local_regression() -> None:
    contracts = np.repeat(["Month-to-month", "One year", "Two year"], 400)
    truth = np.tile(np.tile([0, 1], 200), 3)
    champion = truth.copy()
    candidate = truth.copy()
    champion[np.flatnonzero(truth[:400] == 1)] = 0
    champion[800 + np.flatnonzero(truth[800:] == 1)] = 0
    candidate[400 + np.flatnonzero(truth[400:800] == 1)[:60]] = 0

    result = evaluate_quality_gates(
        truth, champion, candidate, pd.Series(contracts), _settings(), seed=42
    )

    assert result["f1_policy"]["passed"] is True
    assert result["contract_segments"]["passed"] is False
    assert result["contract_segments"]["results"]["One year"]["passed"] is False
    assert result["passed"] is False


def test_quality_gates_reject_misaligned_holdout_inputs() -> None:
    with pytest.raises(ValueError, match="aligned"):
        evaluate_quality_gates(
            np.array([0, 1]),
            np.array([0, 1]),
            np.array([0]),
            pd.Series(["Month-to-month", "One year"]),
            _settings(),
            seed=42,
        )


def test_minimum_data_gates_require_counts_and_both_classes() -> None:
    accepted = _minimum_data_gates(200, {0: 30, 1: 170}, _settings())
    rejected = _minimum_data_gates(199, {0: 29, 1: 170}, _settings())

    assert all(gate["passed"] for gate in accepted.values())
    assert not all(gate["passed"] for gate in rejected.values())


def test_cooldown_includes_exact_boundary_and_rejects_naive_times() -> None:
    started = datetime(2026, 12, 1, tzinfo=timezone.utc)

    assert cooldown_active(started, started + timedelta(hours=24) - timedelta(seconds=1), 24)
    assert not cooldown_active(started, started + timedelta(hours=24), 24)
    with pytest.raises(ValueError, match="timezone-aware"):
        cooldown_active(started.replace(tzinfo=None), started, 24)


def test_labeled_frame_preserves_prediction_id_and_casts_model_columns() -> None:
    features = {
        column: (
            0 if column in {"SeniorCitizen", "tenure"}
            else 0.0 if column in {"MonthlyCharges", "TotalCharges"}
            else "Female"
        )
        for column in EXPECTED_FEATURE_COLUMNS
    }
    events = pd.DataFrame.from_records(
        [
            {
                "prediction_id": "prediction-uuid",
                "observed_label": 1,
                "label_time": datetime.now(timezone.utc),
                **features,
            }
        ]
    )

    labeled = _labeled_frame(events)

    assert labeled.loc[0, "customerID"] == "prediction-uuid"
    assert labeled.loc[0, "Churn"] == 1
    assert str(labeled["SeniorCitizen"].dtype) == "int64"
    assert str(labeled["MonthlyCharges"].dtype) == "float64"


def test_labeled_frame_rejects_missing_feature() -> None:
    events = pd.DataFrame(
        [{"prediction_id": "id", "observed_label": 1, "label_time": datetime.now(timezone.utc)}]
    )

    with pytest.raises(ValueError, match="schema mismatch"):
        _labeled_frame(events)


def test_failure_reason_does_not_persist_exception_payload() -> None:
    reason = _safe_failure_reason(
        uuid4(), RuntimeError("feature payload should not be persisted")
    )

    assert "RuntimeError" in reason
    assert "feature payload" not in reason


def test_model_dir_update_preserves_other_env_values_and_can_restore(tmp_path: Path) -> None:
    champion = tmp_path / "artifacts" / "champion"
    candidate = tmp_path / "artifacts" / "candidate"
    champion.mkdir(parents=True)
    candidate.mkdir()
    env_path = tmp_path / ".env"
    original = "MODEL_DIR=artifacts/champion\nLOG_LEVEL=INFO\n"
    env_path.write_text(original, encoding="utf-8")

    previous = _write_model_dir(env_path, champion, candidate)

    assert previous == original
    assert env_path.read_text(encoding="utf-8") == (
        "MODEL_DIR=artifacts/candidate\nLOG_LEVEL=INFO\n"
    )
    _restore_env(env_path, previous)
    assert env_path.read_text(encoding="utf-8") == original


def test_model_dir_update_refuses_unexpected_champion_change(tmp_path: Path) -> None:
    expected = tmp_path / "champion"
    candidate = tmp_path / "candidate"
    other = tmp_path / "other"
    expected.mkdir()
    candidate.mkdir()
    other.mkdir()
    env_path = tmp_path / ".env"
    original = "MODEL_DIR=other\n"
    env_path.write_text(original, encoding="utf-8")

    with pytest.raises(RuntimeError, match="changed during retraining"):
        _write_model_dir(env_path, expected, candidate)

    assert env_path.read_text(encoding="utf-8") == original
