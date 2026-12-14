from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.api import main as api_main
from app.api.main import create_app
from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES, ModelStore
from app.monitoring.drift_report import run_drift_report
from app.monitoring.labeled_metrics import compute_labeled_metrics
from app.training.data_validation import validate_training_frame
from app.training.evaluate import evaluate_models
from app.training.promote import apply_gates
from app.training.train import TrainConfig, _make_pipeline, train
from simulator.inject_drift import feature_drift
from simulator.replay import build_traffic, load_pool
from tests.fixtures.create_synthetic_raw import create_synthetic_raw


class _InMemorySession:
    """Minimal SQLAlchemy session stub capturing prediction_events without Postgres."""

    def __init__(self, store: list) -> None:
        self._store = store

    def add(self, row) -> None:
        self._store.append(row)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def execute(self, statement) -> None:
        del statement


class _FakeEngine:
    def connect(self) -> _FakeConnection:
        return _FakeConnection()


def test_full_mlops_lifecycle_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """Exercise training -> API serving -> drift -> delayed labels -> gated rejection."""
    raw_path = tmp_path / "raw.csv"
    create_synthetic_raw(raw_path)

    pool_path = tmp_path / "production_pool.csv"
    reference_path = tmp_path / "reference.parquet"
    train_result = train(
        TrainConfig(
            raw_path=raw_path,
            artifacts_dir=tmp_path / "artifacts",
            production_pool_path=pool_path,
            reference_path=reference_path,
            seed=7,
        ),
        log_to_mlflow=False,
    )
    champion_dir = Path(train_result["artifact_path"])
    champion_store = ModelStore(champion_dir)

    settings = Settings(
        model_dir=champion_dir,
        log_level="INFO",
        max_body_bytes=1_048_576,
        min_labels=50,
        min_new_labels=100,
        min_per_class=10,
        bootstrap_n=50,
        gate_recall_floor=0.50,
    )

    recorded_events: list = []

    monkeypatch.setattr(
        api_main,
        "_load_startup_model",
        lambda runtime_settings: ModelStore(runtime_settings.model_dir),
    )

    pool = load_pool(pool_path)
    traffic = build_traffic(pool, "baseline", 120, np.random.default_rng(7))
    pending_labels: dict[str, int] = {}

    app = create_app(settings)
    with TestClient(app) as client:
        app.state.db_engine = _FakeEngine()
        app.state.session_factory = lambda: _InMemorySession(recorded_events)
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        for _, row in traffic.iterrows():
            payload = {col: row[col] for col in EXPECTED_FEATURE_COLUMNS}
            response = client.post("/predict", json=payload)
            assert response.status_code == 200
            body = response.json()
            assert body["model_version"] == champion_store.model_version
            pending_labels[body["prediction_id"]] = int(row["Churn"])

    assert len(recorded_events) == 120

    # Before delayed labels arrive, performance must be "unknown" (never 0).
    unlabeled_df = pd.DataFrame(
        {
            "predicted_class": [e.predicted_class for e in recorded_events],
            "observed_label": [None] * len(recorded_events),
        }
    )
    before_labels = compute_labeled_metrics(unlabeled_df, min_labels=settings.min_labels)
    assert before_labels.status == "unknown"
    assert before_labels.f1 is None

    # Attach delayed labels by prediction_id and verify labeled metrics.
    labeled_df = pd.DataFrame(
        {
            "predicted_class": [e.predicted_class for e in recorded_events],
            "observed_label": [pending_labels[str(e.prediction_id)] for e in recorded_events],
        }
    )
    after_labels = compute_labeled_metrics(labeled_df, min_labels=settings.min_labels)
    assert after_labels.status == "ok"
    assert after_labels.sample_count == 120
    assert after_labels.f1 is not None

    # Verify Evidently drift detection separates baseline vs feature_drift.
    ref_df = pd.read_parquet(reference_path)
    ref_df["predicted_probability"] = champion_store.active_model.predict_proba(
        ref_df[EXPECTED_FEATURE_COLUMNS]
    )[:, 1]
    base_current = traffic[EXPECTED_FEATURE_COLUMNS].copy()
    base_current["predicted_probability"] = [e.predicted_probability for e in recorded_events]
    base_drift = run_drift_report(ref_df, base_current, drift_share_threshold=0.30)

    drifted_features = feature_drift(traffic, np.random.default_rng(7))[
        EXPECTED_FEATURE_COLUMNS
    ].copy()
    drifted_features["predicted_probability"] = champion_store.active_model.predict_proba(
        drifted_features[EXPECTED_FEATURE_COLUMNS]
    )[:, 1]
    shifted_drift = run_drift_report(ref_df, drifted_features, drift_share_threshold=0.30)
    assert shifted_drift.drift_share > base_drift.drift_share

    # Build a deliberately bad candidate (predicts constant 0) and confirm gates reject it.
    holdout_df = traffic.copy()
    bad_dir = tmp_path / "artifacts" / "bad-candidate"
    bad_dir.mkdir(parents=True)
    numeric = [col for col, dt in EXPECTED_FEATURE_DTYPES.items() if dt != "object"]
    categorical = [col for col in EXPECTED_FEATURE_COLUMNS if col not in numeric]
    bad_pipe = _make_pipeline(numeric, categorical, seed=7)
    bad_pipe.set_params(classifier=DummyClassifier(strategy="constant", constant=0))
    bad_pipe.fit(holdout_df[EXPECTED_FEATURE_COLUMNS], holdout_df["Churn"])
    joblib.dump(bad_pipe, bad_dir / "model.joblib")
    (bad_dir / "metrics.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    (bad_dir / "feature_schema.json").write_text(
        json.dumps({"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES}),
        encoding="utf-8",
    )
    (bad_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "seed": 7,
                "dataset_sha256": "a" * 64,
                "git_commit": "e2e-test",
                "python_version": "3.11.0",
                "library_versions": {
                    "numpy": "2.1.3",
                    "pandas": "2.2.3",
                    "scikit-learn": "1.5.2",
                    "joblib": "1.4.2",
                },
            }
        ),
        encoding="utf-8",
    )

    training_frame = holdout_df.copy()
    training_frame["prediction_id"] = [str(e.prediction_id) for e in recorded_events]
    training_frame["event_time"] = [datetime.now(timezone.utc) for _ in recorded_events]
    validation_report = validate_training_frame(training_frame, settings)
    assert validation_report.is_valid

    evaluation = evaluate_models(
        champion_store,
        ModelStore(bad_dir),
        holdout_df,
        bootstrap_n=settings.bootstrap_n,
        seed=7,
    )
    gates = apply_gates(
        data_report=validation_report,
        evaluation=evaluation,
        candidate_artifact=bad_dir,
        settings=settings,
    )
    assert not all(gate.passed for gate in gates)
    assert any(gate.name == "safety_recall" and not gate.passed for gate in gates)
