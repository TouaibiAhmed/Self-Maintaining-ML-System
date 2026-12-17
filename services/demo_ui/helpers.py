"""Pure helper functions backing the Streamlit MLOps demo UI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families
from sklearn.dummy import DummyClassifier
from sqlalchemy import Engine, desc, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES, ModelStore
from app.db.models import (
    AlertEvent,
    MonitoringRun,
    OutcomeLabel,
    PredictionEvent,
    PromotionEvent,
    RetrainingRun,
)
from app.training.data_validation import validate_training_frame
from app.training.dataset import fetch_eligible_labeled_data, split_time_aware
from app.training.evaluate import evaluate_models
from app.training.mlflow_tracking import MlflowTrackingSettings
from app.training.promote import active_champion_version, apply_gates
from app.training.run_retraining import RunRetrainingConfig
from app.training.train import _make_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RETRAIN_SEED = RunRetrainingConfig().seed

FEATURE_PRESETS: dict[str, dict[str, Any]] = {
    "High-risk churn profile": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    },
    "Loyal low-risk profile": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 54.0,
        "TotalCharges": 3240.0,
    },
}


@dataclass(frozen=True)
class ServiceCheck:
    name: str
    internal_url: str
    public_url: str
    healthy: bool
    detail: str


def service_endpoints() -> list[tuple[str, str, str]]:
    """Return (display_name, health_check_url, browser_url) pairs."""
    api_base = os.getenv("DEMO_API_URL", "http://api:8000").rstrip("/")
    monitor_base = os.getenv("DEMO_MONITOR_URL", "http://monitor:8001").rstrip("/")
    mlflow_base = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
    prom_base = os.getenv("DEMO_PROMETHEUS_URL", "http://prometheus:9090").rstrip("/")
    grafana_base = os.getenv("DEMO_GRAFANA_URL", "http://grafana:3000").rstrip("/")
    am_base = os.getenv("DEMO_ALERTMANAGER_URL", "http://alertmanager:9093").rstrip("/")
    receiver_base = os.getenv("DEMO_ALERT_RECEIVER_URL", "http://alert-receiver:8002").rstrip("/")
    prefect_base = os.getenv("DEMO_PREFECT_URL", "http://prefect-server:4200").rstrip("/")
    return [
        ("Prediction API", f"{api_base}/ready", "http://127.0.0.1:8000/docs"),
        ("Monitor Metrics", f"{monitor_base}/metrics", "http://127.0.0.1:8001/metrics"),
        ("MLflow Registry", f"{mlflow_base}/health", "http://127.0.0.1:5000"),
        ("Prometheus", f"{prom_base}/-/healthy", "http://127.0.0.1:9090"),
        ("Grafana", f"{grafana_base}/api/health", "http://127.0.0.1:3000"),
        ("Alertmanager", f"{am_base}/-/healthy", "http://127.0.0.1:9093"),
        ("Alert Receiver", f"{receiver_base}/ready", "http://127.0.0.1:9000/health"),
        ("Prefect", f"{prefect_base}/api/health", "http://127.0.0.1:4200"),
    ]


def check_services(timeout: float = 2.0) -> list[ServiceCheck]:
    """Probe each stack service health endpoint without raising on failure."""
    checks: list[ServiceCheck] = []
    with httpx.Client(timeout=timeout) as client:
        for name, check_url, public_url in service_endpoints():
            try:
                response = client.get(check_url)
                healthy = 200 <= response.status_code < 300
                detail = f"HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                healthy = False
                detail = type(exc).__name__
            checks.append(ServiceCheck(name, check_url, public_url, healthy, detail))
    return checks


def parse_prometheus_snapshot(metrics_text: str) -> dict[str, float]:
    """Extract key numeric gauges/counters from Prometheus exposition text."""
    extracted: dict[str, float] = {}
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name in {
                "drift_detected",
                "drift_share",
                "monitor_sample_count",
                "label_coverage",
                "labeled_f1",
                "labeled_recall",
                "labeled_sample_count",
                "prediction_log_failures_total",
                "model_refresh_failures_total",
            }:
                extracted[sample.name] = float(sample.value)
            elif sample.name in {"api_requests_total", "api_errors_total", "predictions_total"}:
                extracted[sample.name] = extracted.get(sample.name, 0.0) + float(sample.value)
    return extracted


def fetch_prometheus_metrics(url: str, timeout: float = 2.5) -> dict[str, float]:
    """Fetch and parse metrics from a Prometheus text endpoint."""
    response = httpx.get(url, timeout=timeout)
    response.raise_for_status()
    return parse_prometheus_snapshot(response.text)


def fetch_recent_predictions(engine: Engine, limit: int = 12) -> pd.DataFrame:
    """Return recent prediction_events joined with delayed outcome_labels."""
    stmt = (
        select(
            PredictionEvent.prediction_id,
            PredictionEvent.event_time,
            PredictionEvent.predicted_class,
            PredictionEvent.predicted_probability,
            PredictionEvent.model_version,
            PredictionEvent.latency_ms,
            OutcomeLabel.observed_label,
            OutcomeLabel.label_time,
        )
        .outerjoin(OutcomeLabel, OutcomeLabel.prediction_id == PredictionEvent.prediction_id)
        .order_by(desc(PredictionEvent.event_time))
        .limit(limit)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    records = []
    for row in rows:
        item = dict(row)
        item["prediction_id"] = str(item["prediction_id"])
        records.append(item)
    return pd.DataFrame(records)


def fetch_db_counts(engine: Engine) -> dict[str, int]:
    """Return row counts across prediction, label, monitoring, retraining, and alert tables."""
    tables = {
        "prediction_events": PredictionEvent,
        "outcome_labels": OutcomeLabel,
        "monitoring_runs": MonitoringRun,
        "retraining_runs": RetrainingRun,
        "promotion_events": PromotionEvent,
        "alert_events": AlertEvent,
    }
    counts: dict[str, int] = {}
    with engine.connect() as conn:
        for name, model in tables.items():
            counts[name] = int(conn.execute(select(func.count()).select_from(model)).scalar_one())
    return counts


def fetch_monitoring_runs(engine: Engine, limit: int = 10) -> pd.DataFrame:
    """Return recent monitoring_runs ordered newest first."""
    stmt = select(MonitoringRun).order_by(desc(MonitoringRun.started_at)).limit(limit)
    with Session(engine) as session:
        rows = session.scalars(stmt).all()
    return pd.DataFrame(
        [
            {
                "run_id": str(row.run_id),
                "started_at": row.started_at,
                "status": row.status,
                "sample_count": row.sample_count,
                "labeled_count": row.labeled_count,
                "drift_share": row.drift_share,
                "drift_detected": row.drift_detected,
                "report_uri": row.report_uri,
            }
            for row in rows
        ]
    )


def fetch_latest_monitoring(engine: Engine) -> dict[str, Any] | None:
    """Return the newest monitoring run with its full drift and performance summary."""
    stmt = select(MonitoringRun).order_by(desc(MonitoringRun.started_at)).limit(1)
    with Session(engine) as session:
        row = session.scalars(stmt).first()
        if row is None:
            return None
        return {
            "started_at": row.started_at,
            "status": row.status,
            "sample_count": row.sample_count,
            "labeled_count": row.labeled_count,
            "drift_share": row.drift_share,
            "drift_detected": row.drift_detected,
            "report_uri": row.report_uri,
            "error": row.error,
            "summary": row.drift_summary or {},
        }


def fetch_retraining_and_promotions(
    engine: Engine, limit: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return recent retraining_runs, promotion_events, and alert_events."""
    with Session(engine) as session:
        retrain_rows = session.scalars(
            select(RetrainingRun).order_by(desc(RetrainingRun.started_at)).limit(limit)
        ).all()
        promo_rows = session.scalars(
            select(PromotionEvent).order_by(desc(PromotionEvent.created_at)).limit(limit)
        ).all()
        alert_rows = session.scalars(
            select(AlertEvent).order_by(desc(AlertEvent.received_at)).limit(limit)
        ).all()

    retrain_df = pd.DataFrame(
        [
            {
                "run_id": str(r.run_id),
                "trigger_source": r.trigger_source,
                "state": r.state,
                "candidate_version": r.candidate_version,
                "failure_reason": r.failure_reason,
                "started_at": r.started_at,
            }
            for r in retrain_rows
        ]
    )
    promo_df = pd.DataFrame(
        [
            {
                "run_id": str(p.run_id),
                "candidate_version": p.candidate_version,
                "champion_before": p.champion_before,
                "decision": p.decision,
                "created_at": p.created_at,
                "gate_results": p.gate_results,
            }
            for p in promo_rows
        ]
    )
    alert_df = pd.DataFrame(
        [
            {
                "alertname": a.alertname,
                "severity": (a.payload or {}).get("labels", {}).get("severity", ""),
                "status": a.status,
                "delivery_status": a.delivery_status,
                "flow_run_id": a.flow_run_id,
                "received_at": a.received_at,
            }
            for a in alert_rows
        ]
    )
    return retrain_df, promo_df, alert_df


def fetch_mlflow_overview(
    settings: MlflowTrackingSettings | None = None,
    max_runs: int = 15,
) -> dict[str, Any]:
    """Query MLflow tracking and registry APIs for versions, alias, and recent runs."""
    cfg = settings or MlflowTrackingSettings()
    from mlflow import MlflowClient

    client = MlflowClient(
        tracking_uri=cfg.mlflow_tracking_uri, registry_uri=cfg.mlflow_tracking_uri
    )
    versions_data: list[dict[str, Any]] = []
    champion_version: str | None = None
    try:
        alias_mv = client.get_model_version_by_alias(cfg.model_name, cfg.model_alias)
        champion_version = str(alias_mv.version)
    except Exception:
        champion_version = None

    try:
        versions = client.search_model_versions(f"name='{cfg.model_name}'")
        for mv in sorted(versions, key=lambda item: int(item.version), reverse=True)[:max_runs]:
            versions_data.append(
                {
                    "version": mv.version,
                    "is_champion": str(mv.version) == champion_version,
                    "decision": (mv.tags or {}).get("decision", ""),
                    "trigger_source": (mv.tags or {}).get("trigger_source", ""),
                    "run_id": mv.run_id,
                }
            )
    except Exception:
        versions_data = []

    runs_data: list[dict[str, Any]] = []
    experiment = client.get_experiment_by_name(cfg.mlflow_experiment_name)
    if experiment is not None:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=max_runs,
        )
        for run in runs:
            runs_data.append(
                {
                    "run_name": run.info.run_name,
                    "run_id": run.info.run_id,
                    "decision": run.data.tags.get("decision", ""),
                    "trigger_source": run.data.tags.get("trigger_source", ""),
                    "f1": run.data.metrics.get("f1"),
                    "recall": run.data.metrics.get("recall"),
                    "roc_auc": run.data.metrics.get("roc_auc"),
                }
            )

    return {
        "model_name": cfg.model_name,
        "model_alias": cfg.model_alias,
        "champion_version": champion_version,
        "versions": pd.DataFrame(versions_data),
        "runs": pd.DataFrame(runs_data),
    }


def simulate_bad_candidate_gate_check(
    engine: Engine,
    settings: Settings,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Train a constant-0 DummyClassifier and verify apply_gates rejects it without promoting."""
    labeled = fetch_eligible_labeled_data(engine=engine)
    validation = validate_training_frame(labeled, settings)
    if not validation.is_valid:
        return {
            "executed": False,
            "reason": f"Not enough labeled data yet ({', '.join(validation.errors)}). "
            "Replay >= 300 rows and deliver delayed labels first.",
            "gates": [],
        }

    train_df, holdout_df = split_time_aware(labeled)
    numeric = [c for c, dt in EXPECTED_FEATURE_DTYPES.items() if dt != "object"]
    categorical = [c for c in EXPECTED_FEATURE_COLUMNS if c not in numeric]
    bad_pipe = _make_pipeline(numeric, categorical, seed=RETRAIN_SEED)
    bad_pipe.set_params(classifier=DummyClassifier(strategy="constant", constant=0))
    bad_pipe.fit(train_df[EXPECTED_FEATURE_COLUMNS], train_df["Churn"])

    bad_dir = tmp_dir / "bad-candidate-demo"
    bad_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bad_pipe, bad_dir / "model.joblib")
    (bad_dir / "metrics.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    (bad_dir / "feature_schema.json").write_text(
        json.dumps({"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES}),
        encoding="utf-8",
    )
    (bad_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "seed": RETRAIN_SEED,
                "dataset_sha256": "demo" * 16,
                "git_commit": os.getenv("GIT_COMMIT", "demo"),
                "python_version": "3.11",
                "library_versions": {
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": "1.5.2",
                    "joblib": "1.4.2",
                },
            }
        ),
        encoding="utf-8",
    )

    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
    champion_version = active_champion_version(artifacts_dir)
    champion_path = Path(settings.model_dir)
    if not (champion_path / "model.joblib").is_file():
        champion_path = artifacts_dir / champion_version
    champion_store = ModelStore(champion_path)
    evaluation = evaluate_models(
        champion_store,
        ModelStore(bad_dir),
        holdout_df,
        bootstrap_n=min(settings.bootstrap_n, 200),
        seed=RETRAIN_SEED,
    )
    gates = apply_gates(
        data_report=validation,
        evaluation=evaluation,
        candidate_artifact=bad_dir,
        settings=settings,
    )
    return {
        "executed": True,
        "approved": all(g.passed for g in gates),
        "champion_preserved": champion_version,
        "gates": [
            {
                "gate": g.name,
                "passed": g.passed,
                "reason": g.reason,
            }
            for g in gates
        ],
    }
