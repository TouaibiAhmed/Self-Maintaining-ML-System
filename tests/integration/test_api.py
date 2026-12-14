import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy.exc import SQLAlchemyError

from app.api import main as api_main
from app.api.main import create_app
from app.core.config import Settings
from app.core.model_loader import ModelStore, copy_model_artifact
from app.db.session import engine
from app.training.train import TrainConfig, train


def _features() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }


def _settings(tmp_path: Path) -> Settings:
    result = train(
        TrainConfig(
            artifacts_dir=tmp_path / "artifacts",
            production_pool_path=tmp_path / "pool.csv",
            reference_path=tmp_path / "reference.parquet",
        ),
        log_to_mlflow=False,
    )
    return Settings(
        model_dir=result["artifact_path"],
        log_level="INFO",
        max_body_bytes=1024,
    )


class RecordingSession:
    """In-memory stand-in for a database session, so API tests never write to Postgres."""

    def __init__(self, events: list) -> None:
        self.events = events

    def add(self, event) -> None:
        self.events.append(event)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


class FailingSession(RecordingSession):
    def commit(self) -> None:
        raise SQLAlchemyError("simulated database failure")


@contextmanager
def _client(settings: Settings, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setattr(
        api_main,
        "_load_startup_model",
        lambda runtime_settings: ModelStore(runtime_settings.model_dir),
    )
    application = create_app(settings)
    with TestClient(application) as client:
        client.logged_events = []
        application.state.session_factory = lambda: RecordingSession(client.logged_events)
        yield client


def test_valid_prediction_returns_uuid(tmp_path: Path, monkeypatch) -> None:
    with _client(_settings(tmp_path), monkeypatch) as client:
        response = client.post("/predict", json=_features())

    assert response.status_code == 200
    body = response.json()
    UUID(body["prediction_id"])
    assert body["predicted_class"] in {0, 1}
    assert 0 <= body["probability"] <= 1
    assert len(client.logged_events) == 1
    assert str(client.logged_events[0].prediction_id) == body["prediction_id"]


def test_missing_field_returns_422(tmp_path: Path, monkeypatch) -> None:
    payload = _features()
    del payload["gender"]
    with _client(_settings(tmp_path), monkeypatch) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_wrong_type_returns_422(tmp_path: Path, monkeypatch) -> None:
    payload = _features()
    payload["tenure"] = "not-an-integer"
    with _client(_settings(tmp_path), monkeypatch) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_oversized_body_is_rejected(tmp_path: Path, monkeypatch) -> None:
    with _client(_settings(tmp_path), monkeypatch) as client:
        response = client.post("/predict", content=json.dumps(_features()) + " " * 1024)

    assert response.status_code == 413


def test_model_load_failure_returns_503(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(model_dir=tmp_path, log_level="INFO", max_body_bytes=1024)
    with _client(settings, monkeypatch) as client:
        ready = client.get("/ready")
        prediction = client.post("/predict", json=_features())

    assert ready.status_code == 503
    assert prediction.status_code == 503


def test_api_starts_from_last_known_good_when_mlflow_is_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    result = train(
        TrainConfig(
            artifacts_dir=tmp_path / "artifacts",
            production_pool_path=tmp_path / "pool.csv",
            reference_path=tmp_path / "reference.parquet",
        ),
        log_to_mlflow=False,
    )
    fallback_dir = tmp_path / "last-known-good"
    copy_model_artifact(result["artifact_path"], fallback_dir)
    (tmp_path / "last_known_good.json").write_text(
        json.dumps(
            {
                "version": result["artifact_path"].name,
                "registry_version": "previous-registry-version",
            }
        ),
        encoding="utf-8",
    )

    def mlflow_unavailable(*_) -> None:
        raise ConnectionError("MLflow is stopped")

    monkeypatch.setattr(api_main, "get_champion_alias_version", mlflow_unavailable)
    settings = Settings(
        model_dir=result["artifact_path"],
        last_known_good_dir=fallback_dir,
        model_poll_seconds=3600,
        log_level="INFO",
        max_body_bytes=1024,
        database_url=str(engine.url),
    )
    with TestClient(create_app(settings)) as client:
        model_info = client.get("/model-info")

    assert model_info.status_code == 200
    assert model_info.json()["source"] == "local_fallback"
    assert model_info.json()["version"] == "previous-registry-version"


def test_metrics_include_prediction_and_bounded_labels(tmp_path: Path, monkeypatch) -> None:
    with _client(_settings(tmp_path), monkeypatch) as client:
        prediction = client.post("/predict", json=_features())
        invalid = client.post("/predict", json={})
        metrics = client.get("/metrics")

    assert prediction.status_code == 200
    assert invalid.status_code == 422
    assert metrics.status_code == 200
    assert metrics.headers["content-type"].startswith("text/plain")

    samples = [
        sample
        for family in text_string_to_metric_families(metrics.text)
        for sample in family.samples
    ]
    sample_names = {sample.name for sample in samples}
    assert {
        "api_requests_total",
        "api_errors_total",
        "api_request_latency_seconds_bucket",
        "api_request_latency_seconds_sum",
        "api_request_latency_seconds_count",
        "predictions_total",
        "prediction_log_failures_total",
        "model_refresh_failures_total",
        "model_info",
    } <= sample_names

    request_sample = next(
        sample
        for sample in samples
        if sample.name == "api_requests_total"
        and sample.labels.get("endpoint") == "/predict"
        and sample.labels.get("status") == "200"
    )
    assert request_sample.value >= 1
    assert any(
        sample.name == "predictions_total"
        and sample.labels.get("predicted_class") in {"0", "1"}
        and sample.value >= 1
        for sample in samples
    )
    assert all(
        not re.fullmatch(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            value,
            re.IGNORECASE,
        )
        for sample in samples
        for value in sample.labels.values()
    )
    assert all(
        key not in {"request_id", "prediction_id", "customer_id"}
        for sample in samples
        for key in sample.labels
    )


def test_prediction_persistence_failure_is_counted_without_failing_request(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with _client(_settings(tmp_path), monkeypatch) as client:
        client.app.state.session_factory = lambda: FailingSession(client.logged_events)
        prediction = client.post("/predict", json=_features())
        metrics = client.get("/metrics")

    assert prediction.status_code == 200
    assert any(
        sample.name == "prediction_log_failures_total" and sample.value >= 1
        for family in text_string_to_metric_families(metrics.text)
        for sample in family.samples
    )
