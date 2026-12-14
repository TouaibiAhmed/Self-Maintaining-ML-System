"""FastAPI application setup and request middleware."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select, text

from app.api.routes import router
from app.core.config import Settings
from app.core.logging import configure_logging, get_logger, log_event
from app.core.model_loader import (
    ModelStore,
    ModelStoreRef,
    load_registry_model,
    smoke_test_model,
)
from app.db.models import PromotionEvent
from app.db.session import create_db_engine, create_session_factory
from app.monitoring.metrics import (
    bounded_endpoint_label,
    model_refresh_failures_total,
    record_api_request,
    set_active_model_version,
)
from app.training.mlflow_tracking import (
    MlflowTrackingSettings,
    ModelRegistration,
    get_champion_alias_version,
)
from app.training.promote import rollback_promotion

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the API application with optional settings injection for tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        runtime_settings = settings or Settings()
        configure_logging(runtime_settings.log_level)
        application.state.model_ref = ModelStoreRef()
        application.state.db_engine = None
        application.state.session_factory = None
        set_active_model_version(None)
        try:
            application.state.db_engine = create_db_engine(runtime_settings)
            application.state.session_factory = create_session_factory(
                application.state.db_engine
            )
        except (OSError, ValueError) as exc:
            logger.error(
                "database_configuration_failed",
                extra={"request_id": "-", "event": "database_configuration_failed"},
                exc_info=exc,
            )
        try:
            initial_model = await asyncio.to_thread(_load_startup_model, runtime_settings)
            application.state.model_ref.swap(initial_model)
            set_active_model_version(initial_model.model_version)
        except Exception as exc:
            logger.error(
                "model_load_failed",
                extra={"request_id": "-", "event": "model_load_failed"},
                exc_info=exc,
            )
        refresh_task = asyncio.create_task(
            _refresh_model_loop(application, runtime_settings),
            name="mlflow-model-refresh",
        )
        try:
            yield
        finally:
            refresh_task.cancel()
            try:
                await refresh_task
            except asyncio.CancelledError:
                pass

    application = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)

    @application.middleware("http")
    async def request_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        request.state.event_time = datetime.now(timezone.utc)
        started = time.perf_counter()
        try:
            max_body_bytes = (settings or Settings()).max_body_bytes
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > max_body_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body exceeds MAX_BODY_BYTES",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
            else:
                body = await request.body()
                if len(body) > max_body_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": "Request body exceeds MAX_BODY_BYTES",
                            "request_id": request_id,
                        },
                        headers={"X-Request-ID": request_id},
                    )
                else:
                    response = await call_next(request)
        except Exception:
            log_event(
                logger,
                40,
                "request_failed",
                request_id=request_id,
                event="request_failed",
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )

        route = request.scope.get("route")
        endpoint = bounded_endpoint_label(getattr(route, "path", None), request.url.path)
        elapsed_seconds = time.perf_counter() - started
        record_api_request(endpoint, response.status_code, elapsed_seconds)
        response.headers["X-Request-ID"] = request_id
        log_event(
            logger,
            20,
            "request_completed",
            request_id=request_id,
            event="request_completed",
            status_code=response.status_code,
            latency_ms=round(elapsed_seconds * 1000, 3),
        )
        return response

    application.include_router(router)
    return application


def _load_startup_model(settings: Settings) -> ModelStore:
    tracking_settings = MlflowTrackingSettings()
    try:
        version = get_champion_alias_version(tracking_settings)
        if version is None:
            raise RuntimeError("The configured MLflow champion alias is not set.")
        candidate = load_registry_model(
            version,
            cache_dir=settings.model_dir.parent,
            settings=tracking_settings,
        )
        smoke_test_model(candidate)
        return candidate
    except Exception:
        model_refresh_failures_total.inc()
        logger.exception(
            "registry_model_unavailable",
            extra={"request_id": "-", "event": "registry_model_unavailable"},
        )

    return _load_local_fallback(settings)


def _load_local_fallback(settings: Settings) -> ModelStore:
    fallback_dir = Path(settings.last_known_good_dir)
    if fallback_dir.is_dir():
        try:
            pointer_path = fallback_dir.parent / "last_known_good.json"
            pointer = (
                json.loads(pointer_path.read_text(encoding="utf-8"))
                if pointer_path.is_file()
                else {}
            )
            fallback = ModelStore(
                fallback_dir,
                model_version=str(
                    pointer.get("registry_version")
                    or pointer.get("version")
                    or fallback_dir.name
                ),
                source="local_fallback",
            )
            smoke_test_model(fallback)
            return fallback
        except Exception:
            logger.exception(
                "last_known_good_model_unavailable",
                extra={"request_id": "-", "event": "last_known_good_model_unavailable"},
            )

    legacy_fallback = ModelStore(settings.model_dir, source="local_fallback")
    smoke_test_model(legacy_fallback)
    return legacy_fallback


async def _refresh_model_loop(application: FastAPI, settings: Settings) -> None:
    while True:
        await asyncio.sleep(settings.model_poll_seconds)
        try:
            await _refresh_model_once(application, settings)
        except asyncio.CancelledError:
            raise
        except Exception:
            model_refresh_failures_total.inc()
            logger.exception(
                "registry_model_refresh_failed",
                extra={"request_id": "-", "event": "registry_model_refresh_failed"},
            )


async def _refresh_model_once(application: FastAPI, settings: Settings) -> None:
    tracking_settings = MlflowTrackingSettings()
    version = await asyncio.to_thread(get_champion_alias_version, tracking_settings)
    if version is None:
        raise RuntimeError("The configured MLflow champion alias is not set.")
    model_ref: ModelStoreRef = application.state.model_ref
    active = model_ref.get()
    if active is not None and active.model_version == version and active.source == "registry":
        return
    candidate = await asyncio.to_thread(
        load_registry_model,
        version,
        cache_dir=settings.model_dir.parent,
        settings=tracking_settings,
    )
    await asyncio.to_thread(smoke_test_model, candidate)
    engine = application.state.db_engine
    if engine is None:
        raise RuntimeError("Database is unavailable; refusing model refresh.")
    await asyncio.to_thread(_check_serving_dependencies, candidate, engine)
    promotion_run_id = _approved_promotion_run_id(candidate, engine)
    previous = model_ref.swap(
        candidate,
        probation_seconds=(
            settings.promotion_smoke_test_seconds if promotion_run_id is not None else 0
        ),
    )
    set_active_model_version(candidate.model_version)
    if promotion_run_id is not None:
        await _monitor_promoted_model(
            application,
            settings,
            candidate,
            previous,
            promotion_run_id,
            tracking_settings,
        )


def _check_serving_dependencies(model_store: ModelStore, engine) -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    smoke_test_model(model_store)


def _approved_promotion_run_id(model_store: ModelStore, engine) -> UUID | None:
    if not model_store.promotion_run_id or not model_store.candidate_version:
        return None
    try:
        run_id = UUID(model_store.promotion_run_id)
    except ValueError:
        return None
    with engine.connect() as connection:
        event = connection.execute(
            select(PromotionEvent.run_id).where(
                PromotionEvent.run_id == run_id,
                PromotionEvent.candidate_version == model_store.candidate_version,
                PromotionEvent.decision == "promoted",
            )
        ).first()
    return run_id if event is not None else None


async def _monitor_promoted_model(
    application: FastAPI,
    settings: Settings,
    candidate: ModelStore,
    previous: ModelStore | None,
    promotion_run_id: UUID,
    tracking_settings: MlflowTrackingSettings,
) -> None:
    model_ref: ModelStoreRef = application.state.model_ref
    deadline = time.monotonic() + settings.promotion_smoke_test_seconds
    reason: str | None = None
    while time.monotonic() < deadline:
        reason = model_ref.probation_failure(candidate)
        if reason is not None:
            break
        try:
            await asyncio.to_thread(
                _check_serving_dependencies,
                candidate,
                application.state.db_engine,
            )
        except Exception as exc:
            reason = f"Post-promotion serving check failed: {type(exc).__name__}."
            break
        await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    if reason is None:
        model_ref.finish_probation(candidate)
        return

    model_refresh_failures_total.inc()
    logger.error(
        "post_promotion_smoke_failed",
        extra={"request_id": "-", "event": "post_promotion_smoke_failed", "reason": reason},
    )
    registration = ModelRegistration(
        run_id=_registry_tracking_run_id(candidate),
        model_name=tracking_settings.model_name,
        model_version=candidate.model_version,
        tracking_uri=tracking_settings.mlflow_tracking_uri,
        model_alias=tracking_settings.model_alias,
    )
    try:
        await asyncio.to_thread(
            rollback_promotion,
            promotion_run_id,
            candidate.candidate_version,
            artifacts_dir=Path(settings.last_known_good_dir).parent,
            last_known_good_dir=settings.last_known_good_dir,
            registration=registration,
            engine=application.state.db_engine,
            reason=reason,
        )
    except Exception:
        logger.exception(
            "post_promotion_rollback_failed",
            extra={"request_id": "-", "event": "post_promotion_rollback_failed"},
        )
    if previous is None:
        previous = _load_local_fallback(settings)
    model_ref.swap(previous)
    set_active_model_version(previous.model_version)


def _registry_tracking_run_id(model_store: ModelStore) -> str:
    metadata_path = model_store.model_dir / "registry_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return str(metadata["tracking_run_id"])


app = create_app()
