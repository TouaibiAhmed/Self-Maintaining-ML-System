"""Safe loading and inference for the active serialized model."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

EXPECTED_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

EXPECTED_FEATURE_DTYPES = {
    "gender": "object",
    "SeniorCitizen": "int64",
    "Partner": "object",
    "Dependents": "object",
    "tenure": "int64",
    "PhoneService": "object",
    "MultipleLines": "object",
    "InternetService": "object",
    "OnlineSecurity": "object",
    "OnlineBackup": "object",
    "DeviceProtection": "object",
    "TechSupport": "object",
    "StreamingTV": "object",
    "StreamingMovies": "object",
    "Contract": "object",
    "PaperlessBilling": "object",
    "PaymentMethod": "object",
    "MonthlyCharges": "float64",
    "TotalCharges": "float64",
}


class ModelStore:
    """Load one validated model and keep it available for inference."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_version: str | None = None,
        source: str = "local",
        promotion_run_id: str | None = None,
        candidate_version: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.schema_hash = self._schema_hash()
        self.active_model: Any = self._load()
        self.threshold = self._load_threshold()
        registry_metadata_path = self.model_dir / "registry_metadata.json"
        registry_metadata = (
            json.loads(registry_metadata_path.read_text(encoding="utf-8"))
            if registry_metadata_path.is_file()
            else {}
        )
        self.model_version = model_version or registry_metadata.get(
            "registry_version", self.model_dir.name
        )
        self.source = source
        self.promotion_run_id = promotion_run_id or registry_metadata.get("promotion_run_id")
        self.candidate_version = candidate_version or registry_metadata.get("candidate_version")
        self.loaded_at = datetime.now(timezone.utc)

    def _load_threshold(self) -> float:
        """Read the decision threshold chosen during training, so serving matches evaluation."""
        metrics_path = self.model_dir / "metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing model metrics: {metrics_path}")
        threshold = json.loads(metrics_path.read_text(encoding="utf-8")).get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, int | float):
            raise ValueError(f"metrics.json has no numeric decision threshold: {metrics_path}")
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"Decision threshold must be between 0 and 1, got {threshold}")
        return float(threshold)

    def _load(self) -> Any:
        schema_path = self.model_dir / "feature_schema.json"
        model_path = self.model_dir / "model.joblib"
        if not schema_path.is_file():
            raise FileNotFoundError(f"Missing model schema: {schema_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing serialized model: {model_path}")

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        columns = schema.get("columns")
        dtypes = schema.get("dtypes")
        if columns != EXPECTED_FEATURE_COLUMNS or dtypes != EXPECTED_FEATURE_DTYPES:
            raise ValueError(
                "Model feature schema does not match the API feature contract"
            )
        return joblib.load(model_path)

    def _schema_hash(self) -> str:
        schema_path = self.model_dir / "feature_schema.json"
        if not schema_path.is_file():
            raise FileNotFoundError(f"Missing model schema: {schema_path}")
        return hashlib.sha256(schema_path.read_bytes()).hexdigest()

    def predict(self, features_dict: dict[str, Any]) -> tuple[int, float]:
        """Predict one row after validating its exact feature names."""
        received = list(features_dict)
        if set(received) != set(EXPECTED_FEATURE_COLUMNS):
            missing = sorted(set(EXPECTED_FEATURE_COLUMNS) - set(received))
            extra = sorted(set(received) - set(EXPECTED_FEATURE_COLUMNS))
            raise ValueError(f"Feature schema mismatch; missing={missing}, extra={extra}")

        features = pd.DataFrame(
            [[features_dict[column] for column in EXPECTED_FEATURE_COLUMNS]],
            columns=EXPECTED_FEATURE_COLUMNS,
        )
        probability = float(self.active_model.predict_proba(features)[0, 1])
        predicted_class = int(probability >= self.threshold)
        return predicted_class, probability


class ModelStoreRef:
    """Provide atomic model snapshots and swaps for concurrent request threads."""

    def __init__(self, initial: ModelStore | None = None) -> None:
        self._lock = threading.RLock()
        self._active = initial
        self._probation_model: ModelStore | None = None
        self._probation_deadline = 0.0
        self._probation_failure: str | None = None

    def get(self) -> ModelStore | None:
        with self._lock:
            return self._active

    def swap(self, model: ModelStore, *, probation_seconds: int = 0) -> ModelStore | None:
        import time

        with self._lock:
            previous = self._active
            self._active = model
            self._probation_model = model if probation_seconds > 0 else None
            self._probation_deadline = (
                time.monotonic() + probation_seconds if probation_seconds > 0 else 0.0
            )
            self._probation_failure = None
            return previous

    def report_serving_failure(self, model: ModelStore, reason: str) -> None:
        import time

        with self._lock:
            if (
                self._active is model
                and self._probation_model is model
                and time.monotonic() < self._probation_deadline
                and self._probation_failure is None
            ):
                self._probation_failure = reason

    def probation_failure(self, model: ModelStore) -> str | None:
        import time

        with self._lock:
            if self._probation_model is not model:
                return None
            if time.monotonic() >= self._probation_deadline:
                self._probation_model = None
                self._probation_failure = None
                return None
            return self._probation_failure

    def finish_probation(self, model: ModelStore) -> None:
        with self._lock:
            if self._probation_model is model:
                self._probation_model = None
                self._probation_failure = None


def load_registry_model(
    version: str,
    *,
    cache_dir: Path,
    settings: Any = None,
) -> ModelStore:
    """Download, validate, and instantiate an approved registry model."""
    from app.training.mlflow_tracking import MlflowTrackingSettings, download_registered_model

    runtime_settings = settings or MlflowTrackingSettings()
    artifact_dir, tags = download_registered_model(
        version,
        cache_dir=cache_dir,
        settings=runtime_settings,
    )
    return ModelStore(
        artifact_dir,
        model_version=version,
        source="registry",
        promotion_run_id=tags.get("run_id"),
        candidate_version=tags.get("candidate_version"),
    )


def smoke_test_model(model_store: ModelStore) -> None:
    """Exercise the loaded model with the fixed API feature contract."""
    features = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 0.0,
        "TotalCharges": 0.0,
    }
    predicted_class, probability = model_store.predict(features)
    if predicted_class not in (0, 1) or not 0.0 <= probability <= 1.0:
        raise ValueError("Model smoke prediction returned invalid output.")


def copy_model_artifact(source: Path, destination: Path) -> None:
    """Replace a local model directory atomically with a complete artifact copy."""
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(f"Model artifact directory does not exist: {source_path}")
    if source_path == destination_path:
        return
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination_path.name}.",
        dir=destination_path.parent,
    ) as temporary_root:
        staging_path = Path(temporary_root) / "staging"
        backup_path = Path(temporary_root) / "backup"
        shutil.copytree(source_path, staging_path)
        if destination_path.exists():
            os.replace(destination_path, backup_path)
        try:
            os.replace(staging_path, destination_path)
        except Exception:
            if backup_path.exists():
                os.replace(backup_path, destination_path)
            raise
