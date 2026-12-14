from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from app.core.model_loader import (
    EXPECTED_FEATURE_COLUMNS,
    EXPECTED_FEATURE_DTYPES,
    load_registry_model,
    smoke_test_model,
)
from app.training.mlflow_tracking import (
    MlflowTrackingSettings,
    get_champion_alias_version,
    log_and_register_model,
    set_champion_alias_if_missing,
    set_decision_tag,
)
from app.training.train import _make_pipeline

TRACKING_URI = os.getenv("MLFLOW_INTEGRATION_URI")
pytestmark = pytest.mark.skipif(
    not TRACKING_URI,
    reason="Set MLFLOW_INTEGRATION_URI to run the MLflow service integration test.",
)


def test_rejected_candidate_is_registered_without_changing_champion(tmp_path: Path) -> None:
    assert TRACKING_URI is not None
    model_name = f"churn-integration-{uuid.uuid4().hex}"
    settings = MlflowTrackingSettings(
        mlflow_tracking_uri=TRACKING_URI,
        mlflow_experiment_name=f"integration-{uuid.uuid4().hex}",
        model_name=model_name,
        model_alias="champion",
    )
    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text(json.dumps({"columns": ["feature"]}), encoding="utf-8")
    model = LogisticRegression().fit(np.array([[0], [1], [2], [3]]), [0, 0, 1, 1])
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    registered_model_created = False

    try:
        baseline = log_and_register_model(
            model=model,
            feature_schema_path=schema_path,
            params={"seed": 1},
            metrics={"baseline_f1": 0.75},
            dataset_version="baseline-dataset",
            git_commit="test-commit",
            validation_report={"status": "passed"},
            run_id=str(uuid.uuid4()),
            trigger_source="integration",
            decision="SUCCEEDED",
            run_name="integration-baseline",
            settings=settings,
        )
        registered_model_created = True
        assert set_champion_alias_if_missing(baseline)

        candidate = log_and_register_model(
            model=model,
            feature_schema_path=schema_path,
            params={"seed": 2},
            metrics={"candidate_f1": 0.60},
            dataset_version="candidate-dataset",
            git_commit="test-commit",
            validation_report={"status": "passed"},
            run_id=str(uuid.uuid4()),
            trigger_source="integration",
            decision="PENDING",
            run_name="integration-rejected-candidate",
            settings=settings,
        )
        set_decision_tag(candidate, "REJECTED_QUALITY")

        run = client.get_run(candidate.run_id)
        version = client.get_model_version(candidate.model_name, candidate.model_version)
        assert run.data.params["seed"] == "2"
        assert run.data.metrics["candidate_f1"] == pytest.approx(0.60)
        assert run.data.tags["decision"] == "REJECTED_QUALITY"
        assert version.tags["decision"] == "REJECTED_QUALITY"
        assert get_champion_alias_version(settings) == baseline.model_version
    finally:
        if registered_model_created:
            client.delete_registered_model(model_name)


def test_approved_registry_model_downloads_schema_and_loads(tmp_path: Path) -> None:
    assert TRACKING_URI is not None
    model_name = f"churn-load-integration-{uuid.uuid4().hex}"
    settings = MlflowTrackingSettings(
        mlflow_tracking_uri=TRACKING_URI,
        mlflow_experiment_name=f"integration-{uuid.uuid4().hex}",
        model_name=model_name,
        model_alias="champion",
    )
    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "columns": EXPECTED_FEATURE_COLUMNS,
                "dtypes": EXPECTED_FEATURE_DTYPES,
            }
        ),
        encoding="utf-8",
    )
    rows = 8
    frame = pd.DataFrame(
        {
            column: (
                [0] * rows
                if dtype == "int64"
                else [0.0] * rows
                if dtype == "float64"
                else ["Female" if column == "gender" else "Yes"] * rows
            )
            for column, dtype in EXPECTED_FEATURE_DTYPES.items()
        }
    )
    model = _make_pipeline(
        [column for column, dtype in EXPECTED_FEATURE_DTYPES.items() if dtype != "object"],
        [column for column, dtype in EXPECTED_FEATURE_DTYPES.items() if dtype == "object"],
        seed=7,
    ).fit(frame, [0, 1] * 4)
    client = MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)
    registered_model_created = False

    try:
        registration = log_and_register_model(
            model=model,
            feature_schema_path=schema_path,
            params={"seed": 7, "threshold": 0.5},
            metrics={"baseline_f1": 0.7},
            dataset_version="integration-data",
            git_commit="test-commit",
            validation_report={"status": "passed"},
            run_id=str(uuid.uuid4()),
            trigger_source="integration",
            decision="SUCCEEDED",
            run_name="integration-load-model",
            candidate_version="candidate-v1",
            settings=settings,
        )
        registered_model_created = True
        loaded = load_registry_model(
            registration.model_version,
            cache_dir=tmp_path / "cache",
            settings=settings,
        )
        smoke_test_model(loaded)

        assert loaded.model_version == registration.model_version
        assert loaded.source == "registry"
        assert loaded.candidate_version == "candidate-v1"
    finally:
        if registered_model_created:
            client.delete_registered_model(model_name)
