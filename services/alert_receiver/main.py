"""Small Alertmanager webhook receiver with persistent deduplication."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import URL, Engine, create_engine, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AlertEvent

logger = logging.getLogger(__name__)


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
    return insert(AlertEvent).values(**values).on_conflict_do_nothing(
        index_elements=[AlertEvent.fingerprint, AlertEvent.starts_at]
    )


def store_alerts(session_factory: sessionmaker, alerts: list[AlertmanagerAlert]) -> int:
    """Insert alert events once per (fingerprint, startsAt), atomically per webhook."""
    session: Session = session_factory()
    inserted = 0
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
            if session.execute(statement).scalar_one_or_none() is not None:
                inserted += 1
        session.commit()
        return inserted
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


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


def create_app(session_factory: sessionmaker | None = None) -> FastAPI:
    """Create the receiver app; tests can inject an isolated SQLAlchemy session factory."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.engine = None
        application.state.session_factory = session_factory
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
        try:
            yield
        finally:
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
            inserted = store_alerts(factory, webhook.alerts)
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
