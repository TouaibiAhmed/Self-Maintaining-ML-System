from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.training import mlflow_tracking


def test_log_and_register_model_logs_provenance_and_metrics(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text('{"columns":["tenure"]}', encoding="utf-8")
    calls: dict[str, Any] = {"tags": {}, "params": {}, "metrics": {}, "model_tags": []}

    @contextmanager
    def start_run(**_: Any):
        yield SimpleNamespace(info=SimpleNamespace(run_id="tracking-run-id"))

    class FakeClient:
        def __init__(self, **_: Any) -> None:
            pass

        def set_model_version_tag(
            self, model_name: str, version: str, key: str, value: str
        ) -> None:
            calls["model_tags"].append((model_name, version, key, value))

    monkeypatch.setattr(mlflow_tracking.mlflow, "set_tracking_uri", lambda *_: None)
    monkeypatch.setattr(mlflow_tracking.mlflow, "set_registry_uri", lambda *_: None)
    monkeypatch.setattr(mlflow_tracking.mlflow, "set_experiment", lambda *_: None)
    monkeypatch.setattr(mlflow_tracking.mlflow, "start_run", start_run)
    monkeypatch.setattr(mlflow_tracking.mlflow, "set_tags", lambda tags: calls["tags"].update(tags))
    monkeypatch.setattr(
        mlflow_tracking.mlflow,
        "log_params",
        lambda params: calls["params"].update(params),
    )
    monkeypatch.setattr(
        mlflow_tracking.mlflow,
        "log_metrics",
        lambda metrics: calls["metrics"].update(metrics),
    )
    monkeypatch.setattr(mlflow_tracking.mlflow, "log_dict", lambda *_: None)
    monkeypatch.setattr(mlflow_tracking.mlflow, "log_artifact", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        mlflow_tracking.mlflow.sklearn,
        "log_model",
        lambda **_: None,
    )
    monkeypatch.setattr(
        mlflow_tracking.mlflow,
        "register_model",
        lambda **_: SimpleNamespace(version="7"),
    )
    monkeypatch.setattr(mlflow_tracking, "MlflowClient", FakeClient)
    settings = mlflow_tracking.MlflowTrackingSettings(
        mlflow_tracking_uri="http://127.0.0.1:5000",
        mlflow_experiment_name="test-experiment",
        model_name="test-model",
        model_alias="champion",
    )

    registration = mlflow_tracking.log_and_register_model(
        model=object(),
        feature_schema_path=schema_path,
        params={"seed": 42},
        metrics={"holdout": {"f1": 0.73}},
        dataset_version="sha256:dataset",
        git_commit="commit-id",
        validation_report={"status": "passed"},
        run_id="retraining-run-id",
        trigger_source="manual",
        decision="REJECTED_QUALITY",
        run_name="candidate-test",
        settings=settings,
    )

    assert registration.run_id == "tracking-run-id"
    assert registration.model_version == "7"
    assert calls["tags"]["run_id"] == "retraining-run-id"
    assert calls["tags"]["trigger_source"] == "manual"
    assert calls["tags"]["decision"] == "REJECTED_QUALITY"
    assert calls["params"]["seed"] == "42"
    assert calls["params"]["dataset_version"] == "sha256:dataset"
    assert calls["metrics"]["holdout_f1"] == 0.73
    assert ("test-model", "7", "decision", "REJECTED_QUALITY") in calls["model_tags"]
