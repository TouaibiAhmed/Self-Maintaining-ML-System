"""Prometheus metrics shared by the API and monitoring process."""

from __future__ import annotations

import math
import time
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)

API_ENDPOINT_PATHS = frozenset({"/predict", "/health", "/ready", "/model-info", "/metrics"})
MONITOR_METRICS_PORT = 8001
MONITOR_RUN_STATUSES = frozenset({"ok", "insufficient_data", "failed"})
API_REGISTRY = CollectorRegistry()
MONITOR_REGISTRY = CollectorRegistry()

api_requests_total = Counter(
    "api_requests_total",
    "Total HTTP requests handled by the API",
    labelnames=("endpoint", "status"),
    registry=API_REGISTRY,
)
api_errors_total = Counter(
    "api_errors_total",
    "Total API responses with an HTTP error status",
    labelnames=("endpoint",),
    registry=API_REGISTRY,
)
api_request_latency_seconds = Histogram(
    "api_request_latency_seconds",
    "API request latency in seconds",
    labelnames=("endpoint",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
    registry=API_REGISTRY,
)
predictions_total = Counter(
    "predictions_total",
    "Total successful model predictions",
    labelnames=("predicted_class",),
    registry=API_REGISTRY,
)
prediction_log_failures_total = Counter(
    "prediction_log_failures_total",
    "Total prediction event persistence failures",
    registry=API_REGISTRY,
)
model_refresh_failures_total = Counter(
    "model_refresh_failures_total",
    "Total failures while loading or validating an approved model from MLflow",
    registry=API_REGISTRY,
)
model_info = Gauge(
    "model_info",
    "Active model version; the active version has value 1",
    labelnames=("model_version",),
    registry=API_REGISTRY,
)

drift_detected = Gauge(
    "drift_detected",
    "Whether the latest monitor run detected drift",
    registry=MONITOR_REGISTRY,
)
drift_share = Gauge(
    "drift_share",
    "Share of features that drifted in the latest monitor run",
    registry=MONITOR_REGISTRY,
)
monitor_sample_count = Gauge(
    "monitor_sample_count",
    "Number of prediction events in the latest monitor window",
    registry=MONITOR_REGISTRY,
)
label_coverage = Gauge(
    "label_coverage",
    "Fraction of monitor-window rows with ground-truth labels",
    registry=MONITOR_REGISTRY,
)
labeled_f1 = Gauge(
    "labeled_f1",
    "F1 score on labeled rows in the latest monitor window",
    registry=MONITOR_REGISTRY,
)
labeled_recall = Gauge(
    "labeled_recall",
    "Recall on labeled rows in the latest monitor window",
    registry=MONITOR_REGISTRY,
)
labeled_sample_count = Gauge(
    "labeled_sample_count",
    "Number of ground-truth-labeled rows used for performance metrics",
    registry=MONITOR_REGISTRY,
)
last_monitor_success_timestamp_seconds = Gauge(
    "last_monitor_success_timestamp_seconds",
    "Unix timestamp of the most recent successful monitoring run",
    registry=MONITOR_REGISTRY,
)
monitor_runs_total = Counter(
    "monitor_runs_total",
    "Total monitoring runs by outcome status",
    labelnames=("status",),
    registry=MONITOR_REGISTRY,
)

labeled_f1.set(math.nan)
labeled_recall.set(math.nan)


def bounded_endpoint_label(route_path: object, request_path: str) -> str:
    """Return a static route template or a fixed fallback, never a raw dynamic URL."""
    if isinstance(route_path, str) and route_path.startswith("/"):
        return route_path
    if request_path in API_ENDPOINT_PATHS:
        return request_path
    return "unmatched"


def record_api_request(endpoint: str, status_code: int, elapsed_seconds: float) -> None:
    """Record one completed API request using bounded labels."""
    status = str(status_code)
    api_requests_total.labels(endpoint=endpoint, status=status).inc()
    if status_code >= 400:
        api_errors_total.labels(endpoint=endpoint).inc()
    api_request_latency_seconds.labels(endpoint=endpoint).observe(elapsed_seconds)


def set_active_model_version(version: str | None) -> None:
    """Expose exactly one active model version, or no version when loading failed."""
    model_info.clear()
    if version is not None:
        model_info.labels(model_version=version).set(1)


def render_metrics() -> bytes:
    """Render API metrics for the prediction process."""
    return generate_latest(API_REGISTRY)


def update_monitor_metrics(result: Any) -> None:
    """Publish the latest monitoring result without inventing unknown performance values."""
    status = result.status if result.status in MONITOR_RUN_STATUSES else "unknown"
    monitor_runs_total.labels(status=status).inc()
    monitor_sample_count.set(result.sample_count)
    labeled_sample_count.set(result.labeled_count)

    performance = result.summary.get("performance", {})
    coverage = performance.get("label_coverage")
    label_coverage.set(float(coverage) if coverage is not None else math.nan)

    metric_status = performance.get("status")
    f1 = performance.get("f1")
    recall = performance.get("recall")
    labeled_f1.set(float(f1) if metric_status == "ok" and f1 is not None else math.nan)
    labeled_recall.set(
        float(recall) if metric_status == "ok" and recall is not None else math.nan
    )

    drift_share.set(float(result.drift_share) if result.drift_share is not None else math.nan)
    drift_detected.set(
        float(result.drift_detected) if result.drift_detected is not None else math.nan
    )
    if status == "ok":
        last_monitor_success_timestamp_seconds.set(time.time())


def start_monitor_metrics_server() -> None:
    """Serve monitoring metrics for Docker Desktop's host-gateway scrape target."""
    start_http_server(port=MONITOR_METRICS_PORT, addr="0.0.0.0", registry=MONITOR_REGISTRY)


__all__ = [
    "API_ENDPOINT_PATHS",
    "API_REGISTRY",
    "CONTENT_TYPE_LATEST",
    "MONITOR_METRICS_PORT",
    "MONITOR_REGISTRY",
    "api_errors_total",
    "api_request_latency_seconds",
    "api_requests_total",
    "bounded_endpoint_label",
    "label_coverage",
    "labeled_f1",
    "labeled_recall",
    "labeled_sample_count",
    "last_monitor_success_timestamp_seconds",
    "model_info",
    "model_refresh_failures_total",
    "monitor_runs_total",
    "monitor_sample_count",
    "prediction_log_failures_total",
    "predictions_total",
    "record_api_request",
    "render_metrics",
    "set_active_model_version",
    "start_monitor_metrics_server",
    "update_monitor_metrics",
]
