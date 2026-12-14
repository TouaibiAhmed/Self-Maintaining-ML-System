"""HTTP routes for model inference and service status."""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.schemas import CustomerFeatures, PredictionResponse
from app.core.model_loader import ModelStore, ModelStoreRef
from app.db.models import PredictionEvent
from app.monitoring.metrics import (
    CONTENT_TYPE_LATEST,
    prediction_log_failures_total,
    predictions_total,
    render_metrics,
)

router = APIRouter()
logger = logging.getLogger(__name__)


def _active_model(request: Request) -> tuple[ModelStore | None, ModelStoreRef | None]:
    model_ref = getattr(request.app.state, "model_ref", None)
    if model_ref is not None:
        return model_ref.get(), model_ref
    return getattr(request.app.state, "model_store", None), None


def log_prediction(event: dict[str, Any], session_factory: Any) -> bool:
    """Persist one prediction event, rolling back and reporting failures."""
    if session_factory is None:
        prediction_log_failures_total.inc()
        logger.error(
            "prediction_event_insert_failed",
            extra={"request_id": event["request_id"], "event": "prediction_event_insert_failed"},
        )
        return False
    session = session_factory()
    try:
        session.add(PredictionEvent(**event))
        session.commit()
        return True
    except SQLAlchemyError:
        session.rollback()
        prediction_log_failures_total.inc()
        logger.exception(
            "prediction_event_insert_failed",
            extra={"request_id": event["request_id"], "event": "prediction_event_insert_failed"},
        )
        return False
    finally:
        session.close()


@router.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures, request: Request) -> PredictionResponse:
    """Return a churn prediction from the active model."""
    model_store, model_ref = _active_model(request)
    if model_store is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    started = time.perf_counter()
    feature_payload = features.model_dump()
    try:
        predicted_class, probability = model_store.predict(feature_payload)
    except Exception as exc:
        if model_ref is not None:
            model_ref.report_serving_failure(
                model_store,
                f"POST /predict failed: {type(exc).__name__}.",
            )
        raise
    predictions_total.labels(predicted_class=str(predicted_class)).inc()
    prediction_id = uuid4()
    log_prediction(
        {
            "prediction_id": prediction_id,
            "event_time": request.state.event_time,
            "feature_payload": feature_payload,
            "predicted_class": predicted_class,
            "predicted_probability": probability,
            "model_version": model_store.model_version,
            "request_id": request.state.request_id,
            "latency_ms": (time.perf_counter() - started) * 1000,
        },
        request.app.state.session_factory,
    )
    return PredictionResponse(
        prediction_id=prediction_id,
        predicted_class=predicted_class,
        probability=probability,
        model_version=model_store.model_version,
    )


@router.get("/health")
def health() -> dict[str, str]:
    """Return process liveness without checking dependencies."""
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request) -> dict[str, str]:
    """Return readiness only when both model and database are available."""
    model_store, model_ref = _active_model(request)
    if model_store is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    engine = getattr(request.app.state, "db_engine", None)
    if engine is None:
        if model_ref is not None:
            model_ref.report_serving_failure(model_store, "GET /ready failed: database absent.")
        raise HTTPException(status_code=503, detail="Database is not configured")
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        if model_ref is not None:
            model_ref.report_serving_failure(
                model_store,
                "GET /ready failed: database unavailable.",
            )
        raise HTTPException(status_code=503, detail="Database is unavailable") from None
    return {"status": "ready"}


@router.get("/model-info")
def model_info(request: Request) -> dict[str, str | float]:
    """Return metadata for the active model."""
    model_store, _ = _active_model(request)
    if model_store is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "version": model_store.model_version,
        "loaded_at": model_store.loaded_at.isoformat(),
        "schema_hash": model_store.schema_hash,
        "threshold": model_store.threshold,
        "source": model_store.source,
    }


@router.get("/metrics")
def metrics() -> Response:
    """Return Prometheus metrics for the API process."""
    return Response(content=render_metrics(), media_type=CONTENT_TYPE_LATEST)
