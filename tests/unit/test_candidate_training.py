from pathlib import Path

import pandas as pd
import pytest

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, ModelStore
from app.training.train import train_candidate


def _candidate_frame(rows: int) -> pd.DataFrame:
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
            "Churn": [index % 2 for index in range(rows)],
        }
    )
    return pd.DataFrame(frame)


def test_candidate_training_writes_loadable_versioned_artifact(tmp_path: Path) -> None:
    result = train_candidate(
        _candidate_frame(60),
        _candidate_frame(120),
        seed=17,
        artifacts_dir=tmp_path,
        dataset_hash="a" * 64,
        timeout_seconds=120,
    )

    artifact = Path(result["artifact_path"])
    assert artifact.is_dir()
    assert result["candidate_version"] == artifact.name
    assert {
        "model.joblib",
        "metrics.json",
        "feature_schema.json",
        "run_metadata.json",
    }.issubset({path.name for path in artifact.iterdir()})
    assert result["metadata"]["seed"] == 17
    assert result["metadata"]["dataset_sha256"] == "a" * 64
    assert ModelStore(artifact).predict(
        {
            column: (
                0
                if column in {"SeniorCitizen", "tenure"}
                else 0.0
                if column in {"MonthlyCharges", "TotalCharges"}
                else "Female"
                if column == "gender"
                else "Yes"
            )
            for column in EXPECTED_FEATURE_COLUMNS
        }
    )[0] in (0, 1)


def test_candidate_training_rejects_nonpositive_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        train_candidate(
            _candidate_frame(20),
            _candidate_frame(40),
            seed=1,
            artifacts_dir=tmp_path,
            timeout_seconds=0,
        )
