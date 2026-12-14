from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from app.training.mlflow_tracking import (
    MlflowTrackingSettings,
    get_champion_alias_version,
    log_and_register_model,
    set_champion_alias_if_missing,
    set_decision_tag,
)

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
