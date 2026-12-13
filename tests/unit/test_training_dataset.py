from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.training.data_validation import validate_training_frame
from app.training.dataset import create_snapshot, split_time_aware
from app.training.state import RetrainingState, is_valid_transition


@pytest.fixture
def labeled_frame(pool: pd.DataFrame) -> pd.DataFrame:
    frame = pool.iloc[10:310].copy()
    frame["prediction_id"] = [str(uuid4()) for _ in range(len(frame))]
    frame["event_time"] = pd.date_range("2026-01-01", periods=len(frame), tz="UTC")
    frame = frame.drop(columns=["customerID", "row_id"])
    return frame[["prediction_id", "event_time", *EXPECTED_FEATURE_COLUMNS, "Churn"]]


def _validation_settings() -> Settings:
    return Settings(min_new_labels=200, min_per_class=30)


def test_validate_training_frame_reports_success(labeled_frame: pd.DataFrame) -> None:
    report = validate_training_frame(labeled_frame, _validation_settings())

    assert report.is_valid
    assert report.row_count == len(labeled_frame)
    assert report.class_counts == labeled_frame["Churn"].value_counts().to_dict()
    assert report.errors == ()


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda frame: frame.drop(columns=["tenure"]), "Missing required columns: tenure"),
        (
            lambda frame: frame.assign(tenure="not-an-integer"),
            "tenure must have a numeric dtype",
        ),
        (
            lambda frame: frame.assign(tenure=frame["tenure"].astype(float)),
            "tenure must have an integer dtype",
        ),
        (lambda frame: frame.assign(tenure=73), "tenure values must be between 0 and 72"),
        (
            lambda frame: pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
            "Duplicate prediction_id values",
        ),
        (lambda frame: frame.iloc[:100], "Too few rows"),
        (
            lambda frame: frame.assign(Churn=0),
            "Too few rows for Churn=1",
        ),
    ],
)
def test_validate_training_frame_reports_invalid_data(
    labeled_frame: pd.DataFrame, mutate, reason: str
) -> None:
    report = validate_training_frame(mutate(labeled_frame), _validation_settings())

    assert not report.is_valid
    assert any(reason in error for error in report.errors)


def test_validate_training_frame_reports_missing_values(
    labeled_frame: pd.DataFrame,
) -> None:
    invalid = labeled_frame.copy()
    invalid.loc[invalid.index[0], "TotalCharges"] = float("nan")

    report = validate_training_frame(invalid, _validation_settings())

    assert not report.is_valid
    assert report.missing_counts == {"TotalCharges": 1}
    assert any("TotalCharges=1" in error for error in report.errors)


def test_split_time_aware_reserves_newest_rows_for_holdout(
    labeled_frame: pd.DataFrame,
) -> None:
    split = split_time_aware(labeled_frame.sample(frac=1, random_state=8))

    assert len(split.new_training_part) == 210
    assert len(split.evaluation_holdout) == 90
    assert split.new_training_part["event_time"].max() < split.evaluation_holdout[
        "event_time"
    ].min()
    assert split.evaluation_holdout["event_time"].max() == labeled_frame["event_time"].max()


def test_split_time_aware_rejects_missing_time_and_too_few_rows(
    labeled_frame: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="missing event_time"):
        split_time_aware(labeled_frame.assign(event_time=pd.NaT))
    with pytest.raises(ValueError, match="at least two"):
        split_time_aware(labeled_frame.iloc[:1])


def test_snapshot_hash_is_stable_and_manifest_records_counts(
    labeled_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = create_snapshot(labeled_frame, tmp_path)
    second = create_snapshot(labeled_frame.copy(), tmp_path)

    assert first.dataset_version == second.dataset_version == first.sha256
    assert first.data_path.is_file()
    assert first.manifest_path.is_file()
    manifest = pd.read_json(first.manifest_path, typ="series")
    assert manifest["row_count"] == len(labeled_frame)
    assert manifest["sha256"] == first.sha256
    assert manifest["class_counts"] == {
        str(label): int(count)
        for label, count in labeled_frame["Churn"].value_counts().sort_index().items()
    }


def test_snapshot_is_order_independent_and_rejects_empty_data(
    labeled_frame: pd.DataFrame, tmp_path: Path
) -> None:
    first = create_snapshot(labeled_frame, tmp_path / "first")
    shuffled = create_snapshot(
        labeled_frame.sample(frac=1, random_state=17), tmp_path / "second"
    )

    assert first.sha256 == shuffled.sha256
    with pytest.raises(ValueError, match="empty dataset"):
        create_snapshot(labeled_frame.iloc[:0], tmp_path / "empty")


def test_retraining_state_enum_matches_milestone_states() -> None:
    assert {state.value for state in RetrainingState} == {
        "IDLE",
        "DATA_CHECK",
        "REJECTED_DATA",
        "TRAINING",
        "FAILED_TRAINING",
        "EVALUATION",
        "REJECTED_QUALITY",
        "REGISTERED_CANDIDATE",
        "REJECTED_ARTIFACT",
        "PROMOTION",
        "SERVING_SMOKE_TEST",
        "ROLLBACK",
        "SUCCEEDED",
    }
    assert is_valid_transition(RetrainingState.IDLE, RetrainingState.DATA_CHECK)
    assert is_valid_transition(RetrainingState.PROMOTION, RetrainingState.ROLLBACK)
    assert not is_valid_transition(RetrainingState.SUCCEEDED, RetrainingState.PROMOTION)
