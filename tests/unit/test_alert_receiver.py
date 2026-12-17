"""Tests for Alertmanager webhook storage and deduplication."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.db.models import AlertEvent, Base
from services.alert_receiver.main import (
    FlowRunDeliveryError,
    _database_url_from_environment,
    create_app,
    deliver_pending_alerts,
    trigger_prefect_flow,
)


@pytest.fixture
def alert_client(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'alerts.sqlite'}")
    Base.metadata.create_all(engine, tables=[AlertEvent.__table__])
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with TestClient(create_app(factory)) as client:
        yield client, factory
    engine.dispose()


def _alert_payload() -> dict:
    return {
        "receiver": "webhook",
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "HighErrorRate", "severity": "warning"},
                "annotations": {"summary": "Error rate is high"},
                "startsAt": "2026-12-13T10:00:00Z",
                "endsAt": "0001-01-01T00:00:00Z",
                "fingerprint": "stable-fingerprint",
            }
        ],
    }


def test_repeated_alert_is_stored_once(alert_client) -> None:
    client, factory = alert_client
    first = client.post("/alerts", json=_alert_payload())
    second = client.post("/alerts", json=_alert_payload())

    assert first.status_code == 200
    assert first.json() == {"received": 1, "inserted": 1, "duplicates": 0}
    assert second.status_code == 200
    assert second.json() == {"received": 1, "inserted": 0, "duplicates": 1}
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(AlertEvent)) == 1
        event = session.scalar(select(AlertEvent))
        assert event.fingerprint == "stable-fingerprint"
        assert event.alertname == "HighErrorRate"
        assert event.starts_at.replace(tzinfo=timezone.utc) == datetime(
            2026, 12, 13, 10, 0, tzinfo=timezone.utc
        )
        assert event.delivery_status == "pending_delivery"


def test_same_fingerprint_with_different_start_time_is_distinct(alert_client) -> None:
    client, factory = alert_client
    first = _alert_payload()
    second = _alert_payload()
    second["alerts"][0]["startsAt"] = "2026-12-13T10:05:00Z"

    assert client.post("/alerts", json=first).json()["inserted"] == 1
    assert client.post("/alerts", json=second).json()["inserted"] == 1
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(AlertEvent)) == 2


def test_alert_missing_fingerprint_is_rejected(alert_client) -> None:
    client, _ = alert_client
    payload = _alert_payload()
    del payload["alerts"][0]["fingerprint"]

    response = client.post("/alerts", json=payload)

    assert response.status_code == 422


def test_database_url_escapes_password_reserved_characters(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "test-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test@pass:/word")
    monkeypatch.setenv("POSTGRES_DB", "test-db")

    url = _database_url_from_environment()

    assert url.host == "postgres"
    assert url.password == "test@pass:/word"
    assert "test%40pass%3A%2Fword" in url.render_as_string(hide_password=False)


def test_missing_database_settings_are_rejected(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    monkeypatch.delenv("POSTGRES_DB", raising=False)

    with pytest.raises(RuntimeError, match="POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB"):
        _database_url_from_environment()


def test_storage_failure_rolls_back_and_returns_service_unavailable(alert_client) -> None:
    client, factory = alert_client

    def fail_before_commit(_session) -> None:
        raise SQLAlchemyError("simulated storage failure")

    event.listen(factory.class_, "before_commit", fail_before_commit)
    try:
        response = client.post("/alerts", json=_alert_payload())
    finally:
        event.remove(factory.class_, "before_commit", fail_before_commit)

    assert response.status_code == 503
    with factory() as session:
        assert session.scalar(select(func.count()).select_from(AlertEvent)) == 0


def test_duplicate_alert_starts_only_one_flow_run(alert_client) -> None:
    _, factory = alert_client
    trigger_calls: list[str] = []

    def trigger(event: AlertEvent) -> str:
        trigger_calls.append(str(event.id))
        return "flow-run-1"

    with TestClient(
        create_app(
            factory,
            flow_trigger=trigger,
            enable_flow_delivery=True,
            enable_delivery_worker=False,
        )
    ) as client:
        first = client.post("/alerts", json=_alert_payload())
        second = client.post("/alerts", json=_alert_payload())

    assert first.status_code == second.status_code == 200
    assert first.json()["inserted"] == 1
    assert second.json()["inserted"] == 0
    assert len(trigger_calls) == 1
    with factory() as session:
        event = session.scalar(select(AlertEvent))
        assert event.delivery_status == "delivered"
        assert event.flow_run_id == "flow-run-1"


def test_prefect_outage_keeps_event_pending_and_retry_delivers(alert_client) -> None:
    _, factory = alert_client

    def unavailable(_event: AlertEvent) -> str:
        raise FlowRunDeliveryError("Prefect unavailable")

    with TestClient(
        create_app(
            factory,
            flow_trigger=unavailable,
            enable_flow_delivery=True,
            enable_delivery_worker=False,
        )
    ) as client:
        response = client.post("/alerts", json=_alert_payload())

    assert response.status_code == 200
    with factory() as session:
        event = session.scalar(select(AlertEvent))
        event_id = event.id
        assert event.delivery_status == "pending_delivery"
        assert event.delivery_attempts == 1
        event.next_delivery_at = datetime(2000, 1, 1, tzinfo=timezone.utc)
        session.commit()

    delivered_ids: list[str] = []

    def available(event: AlertEvent) -> str:
        delivered_ids.append(str(event.id))
        return "flow-run-2"

    assert deliver_pending_alerts(factory, trigger=available) == 1
    assert delivered_ids == [str(event_id)]
    with factory() as session:
        event = session.get(AlertEvent, event_id)
        assert event.delivery_status == "delivered"
        assert event.delivery_attempts == 2


def _event() -> AlertEvent:
    return AlertEvent(
        id=uuid4(),
        alertname="PerformanceDegradation",
        status="firing",
        fingerprint="f",
        starts_at=datetime(2026, 12, 13, tzinfo=timezone.utc),
        received_at=datetime(2026, 12, 13, tzinfo=timezone.utc),
        payload={},
    )


def test_prefect_trigger_starts_the_deployment_with_the_alert_as_idempotency_key(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PREFECT_API_URL", "http://prefect/api")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"id": "deployment-1"})
        return httpx.Response(201, json={"id": "flow-run-9"})

    event = _event()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        flow_run_id = trigger_prefect_flow(event, client=client)

    lookup, create = requests
    body = json.loads(create.content)
    assert flow_run_id == "flow-run-9"
    assert lookup.url.path == "/api/deployments/name/retraining-flow/retraining"
    assert create.url.path == "/api/deployments/deployment-1/create_flow_run"
    assert body["idempotency_key"] == str(event.id)
    assert body["parameters"] == {
        "trigger_source": "alert",
        "alert_id": str(event.id),
        "alertname": "PerformanceDegradation",
        "alert_status": "firing",
    }


def test_prefect_errors_become_retryable_delivery_errors() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Deployment not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(FlowRunDeliveryError, match="HTTPStatusError"):
            trigger_prefect_flow(_event(), client=client)
