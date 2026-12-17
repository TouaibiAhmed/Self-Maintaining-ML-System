"""Small Alertmanager webhook receiver with persistent deduplication."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import URL, Engine, create_engine, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AlertEvent

logger = logging.getLogger(__name__)
DELIVERY_POLL_SECONDS = 2
MAX_RETRY_DELAY_SECONDS = 300


class FlowRunDeliveryError(RuntimeError):
    """Prefect rejected or could not receive a request to start the retraining flow."""


class AlertmanagerAlert(BaseModel):
    """One firing or resolved alert in an Alertmanager webhook batch."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    labels: dict[str, str]
    annotations: dict[str, str] = Field(default_factory=dict)
    starts_at: datetime = Field(alias="startsAt")
    ends_at: datetime | None = Field(default=None, alias="endsAt")
    fingerprint: str = Field(min_length=1)
    status: str = Field(min_length=1)

    @field_validator("labels")
    @classmethod
    def require_alertname(cls, value: dict[str, str]) -> dict[str, str]:
        if not value.get("alertname"):
            raise ValueError("alert labels must include alertname")
        return value

    @field_validator("starts_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("startsAt must include a timezone")
        return value


class AlertmanagerWebhook(BaseModel):
    """Alertmanager webhook request envelope."""

    model_config = ConfigDict(extra="allow")

    alerts: list[AlertmanagerAlert] = Field(min_length=1)


class AlertReceipt(BaseModel):
    """Counts for the accepted and deduplicated alerts in one webhook."""

    received: int
    inserted: int
    duplicates: int


def _insert_for_dialect(session: Session, values: dict[str, Any]):
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        insert = postgresql_insert
    elif dialect == "sqlite":
        insert = sqlite_insert
    else:
        raise RuntimeError(f"Unsupported alert database dialect: {dialect}")
    return (
        insert(AlertEvent)
        .values(**values)
        .on_conflict_do_nothing(index_elements=[AlertEvent.fingerprint, AlertEvent.starts_at])
    )


def store_alerts(session_factory: sessionmaker, alerts: list[AlertmanagerAlert]) -> list[UUID]:
    """Insert alert events once per (fingerprint, startsAt), atomically per webhook."""
    session: Session = session_factory()
    inserted_ids: list[UUID] = []
    received_at = datetime.now(timezone.utc)
    try:
        for alert in alerts:
            event_id = uuid4()
            payload = alert.model_dump(mode="json", by_alias=True)
            statement = _insert_for_dialect(
                session,
                {
                    "id": event_id,
                    "fingerprint": alert.fingerprint,
                    "starts_at": alert.starts_at,
                    "alertname": alert.labels["alertname"],
                    "status": alert.status,
                    "received_at": received_at,
                    "payload": payload,
                },
            ).returning(AlertEvent.id)
            inserted_id = session.execute(statement).scalar_one_or_none()
            if inserted_id is not None:
                inserted_ids.append(inserted_id)
        session.commit()
        return inserted_ids
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def trigger_prefect_flow(
    alert_event: AlertEvent,
    *,
    client: httpx.Client | None = None,
) -> str:
    """Start one retraining flow run per alert and return its Prefect flow-run ID.

    The alert UUID is the idempotency key, so a repeated delivery returns the same run.
    """
    api_url = os.getenv("PREFECT_API_URL", "http://prefect-server:4200/api").rstrip("/")
    deployment = os.getenv("PREFECT_DEPLOYMENT", "retraining-flow/retraining")
    own_client = client is None
    request_client = client or httpx.Client(timeout=5.0)
    try:
        found = request_client.get(f"{api_url}/deployments/name/{deployment}")
        found.raise_for_status()
        created = request_client.post(
            f"{api_url}/deployments/{found.json()['id']}/create_flow_run",
            json={
                "idempotency_key": str(alert_event.id),
                "tags": ["alert", alert_event.alertname],
                "parameters": {
                    "trigger_source": "alert",
                    "alert_id": str(alert_event.id),
                    "alertname": alert_event.alertname,
                    "alert_status": alert_event.status,
                },
            },
        )
        created.raise_for_status()
        return str(created.json()["id"])
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise FlowRunDeliveryError(
            f"Prefect flow-run request failed ({type(exc).__name__})."
        ) from exc
    finally:
        if own_client:
            request_client.close()


def deliver_alert_event(
    session_factory: sessionmaker,
    event_id: UUID,
    *,
    trigger: Callable[[AlertEvent], str] = trigger_prefect_flow,
    max_attempts: int | None = None,
    base_delay_seconds: int | None = None,
) -> bool:
    """Attempt delivery once and persist bounded retry state for transient failures."""
    attempts_limit = max_attempts or int(os.getenv("DELIVERY_MAX_ATTEMPTS", "8"))
    base_delay = base_delay_seconds or int(os.getenv("DELIVERY_BASE_DELAY_SECONDS", "5"))
    session: Session = session_factory()
    try:
        event = session.get(AlertEvent, event_id)
        if event is None:
            raise LookupError(f"Alert event does not exist: {event_id}")
        if event.delivery_status == "delivered":
            return True
        if event.delivery_status == "delivery_failed":
            return False
        detached_event = event
    finally:
        session.close()

    failure: FlowRunDeliveryError | None = None
    flow_run_id: str | None = None
    try:
        flow_run_id = trigger(detached_event)
    except FlowRunDeliveryError as exc:
        failure = exc

    session = session_factory()
    try:
        event = session.get(AlertEvent, event_id)
        if event is None:
            raise LookupError(f"Alert event disappeared during delivery: {event_id}")
        event.delivery_attempts += 1
        if failure is None:
            event.delivery_status = "delivered"
            event.delivery_error = None
            event.next_delivery_at = None
            event.flow_run_id = flow_run_id
        else:
            event.delivery_error = str(failure)[:1000]
            if event.delivery_attempts >= attempts_limit:
                event.delivery_status = "delivery_failed"
                event.next_delivery_at = None
            else:
                event.delivery_status = "pending_delivery"
                delay = min(
                    base_delay * 2 ** (event.delivery_attempts - 1),
                    MAX_RETRY_DELAY_SECONDS,
                )
                event.next_delivery_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
        session.commit()
        if failure is not None:
            logger.warning(
                "flow_run_delivery_failed",
                extra={
                    "alert_event_id": str(event_id),
                    "delivery_attempt": event.delivery_attempts,
                    "delivery_status": event.delivery_status,
                    "error": str(failure),
                },
            )
        return failure is None
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def deliver_pending_alerts(
    session_factory: sessionmaker,
    *,
    trigger: Callable[[AlertEvent], str] = trigger_prefect_flow,
) -> int:
    """Deliver due events in bounded batches; database failures remain visible."""
    session: Session = session_factory()
    try:
        now = datetime.now(timezone.utc)
        event_ids = session.scalars(
            select(AlertEvent.id)
            .where(
                AlertEvent.delivery_status == "pending_delivery",
                (AlertEvent.next_delivery_at.is_(None)) | (AlertEvent.next_delivery_at <= now),
            )
            .order_by(AlertEvent.received_at)
            .limit(50)
        ).all()
    finally:
        session.close()
    delivered = 0
    for event_id in event_ids:
        if deliver_alert_event(session_factory, event_id, trigger=trigger):
            delivered += 1
    return delivered


async def _delivery_retry_loop(
    session_factory: sessionmaker,
    trigger: Callable[[AlertEvent], str],
) -> None:
    while True:
        try:
            await asyncio.to_thread(
                deliver_pending_alerts,
                session_factory,
                trigger=trigger,
            )
        except SQLAlchemyError:
            logger.exception("flow_run_delivery_retry_failed")
        await asyncio.sleep(DELIVERY_POLL_SECONDS)


def _database_url_from_environment() -> str | URL:
    configured_url = os.environ.get("DATABASE_URL", "").strip()
    if configured_url:
        return configured_url

    required = ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise RuntimeError(f"Alert receiver database settings are missing: {', '.join(missing)}")
    return URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host="postgres",
        port=5432,
        database=os.environ["POSTGRES_DB"],
    )


def create_app(
    session_factory: sessionmaker | None = None,
    *,
    flow_trigger: Callable[[AlertEvent], str] = trigger_prefect_flow,
    enable_flow_delivery: bool | None = None,
    enable_delivery_worker: bool | None = None,
) -> FastAPI:
    """Create the receiver app; tests can inject an isolated SQLAlchemy session factory."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.engine = None
        application.state.session_factory = session_factory
        delivery_enabled = (
            session_factory is None if enable_flow_delivery is None else enable_flow_delivery
        )
        worker_enabled = (
            session_factory is None if enable_delivery_worker is None else enable_delivery_worker
        )
        application.state.flow_delivery_enabled = delivery_enabled
        if session_factory is None:
            engine: Engine = create_engine(
                _database_url_from_environment(),
                pool_pre_ping=True,
                connect_args={"connect_timeout": 5},
            )
            application.state.engine = engine
            application.state.session_factory = sessionmaker(
                bind=engine,
                autoflush=False,
                expire_on_commit=False,
            )
        retry_task = None
        if worker_enabled:
            retry_task = asyncio.create_task(
                _delivery_retry_loop(application.state.session_factory, flow_trigger),
                name="flow-run-delivery-retry",
            )
        try:
            yield
        finally:
            if retry_task is not None:
                retry_task.cancel()
                try:
                    await retry_task
                except asyncio.CancelledError:
                    pass
            if application.state.engine is not None:
                application.state.engine.dispose()

    application = FastAPI(title="Alertmanager Webhook Receiver", lifespan=lifespan)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    def ready() -> dict[str, str]:
        factory = getattr(application.state, "session_factory", None)
        if factory is None:
            raise HTTPException(status_code=503, detail="Database is not configured")
        session = factory()
        try:
            session.execute(select(1))
        except SQLAlchemyError:
            raise HTTPException(status_code=503, detail="Database is unavailable") from None
        finally:
            session.close()
        return {"status": "ready"}

    @application.post("/alerts", response_model=AlertReceipt)
    def receive_alerts(webhook: AlertmanagerWebhook) -> AlertReceipt:
        factory = getattr(application.state, "session_factory", None)
        if factory is None:
            raise HTTPException(status_code=503, detail="Database is not configured")
        try:
            inserted_ids = store_alerts(factory, webhook.alerts)
        except SQLAlchemyError as exc:
            logger.error(
                "alert_storage_failed",
                extra={"error_type": type(exc).__name__},
            )
            raise HTTPException(status_code=503, detail="Alert storage is unavailable") from None
        except RuntimeError as exc:
            logger.error(
                "alert_storage_configuration_failed",
                extra={"error_type": type(exc).__name__},
            )
            raise HTTPException(status_code=500, detail="Alert storage is misconfigured") from None

        if getattr(application.state, "flow_delivery_enabled", False):
            for event_id in inserted_ids:
                deliver_alert_event(factory, event_id, trigger=flow_trigger)
        inserted = len(inserted_ids)
        duplicates = len(webhook.alerts) - inserted
        logger.info(
            "alertmanager_webhook_received",
            extra={"received": len(webhook.alerts), "inserted": inserted, "duplicates": duplicates},
        )
        return AlertReceipt(
            received=len(webhook.alerts),
            inserted=inserted,
            duplicates=duplicates,
        )

    return application


app = create_app()
