"""Deterministic baseline training and artifact packaging."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES
from app.training.data_prep import clean, load_raw
from app.training.data_validation import REQUIRED_COLUMNS, validate_cleaned
from app.training.mlflow_tracking import (
    MlflowTrackingSettings,
    ModelRegistration,
    log_and_register_model,
)

DEFAULT_RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DEFAULT_ARTIFACTS_PATH = Path("artifacts")
DEFAULT_PRODUCTION_POOL_PATH = Path("data/processed/production_pool.csv")
DEFAULT_REFERENCE_PATH = Path("data/reference/reference.parquet")
DEFAULT_SEED = 42
DEFAULT_CANDIDATE_TIMEOUT_SECONDS = 300
THRESHOLD_GRID = (0.30, 0.40, 0.50, 0.60, 0.70)


@dataclass(frozen=True)
class TrainConfig:
    """Paths and reproducibility settings for a training run."""

    raw_path: Path = DEFAULT_RAW_PATH
    artifacts_dir: Path = DEFAULT_ARTIFACTS_PATH
    production_pool_path: Path = DEFAULT_PRODUCTION_POOL_PATH
    reference_path: Path = DEFAULT_REFERENCE_PATH
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_path", Path(self.raw_path))
        object.__setattr__(self, "artifacts_dir", Path(self.artifacts_dir))
        object.__setattr__(self, "production_pool_path", Path(self.production_pool_path))
        object.__setattr__(self, "reference_path", Path(self.reference_path))


def _config_from_input(config: TrainConfig | Mapping[str, Any] | None) -> TrainConfig:
    if config is None:
        return TrainConfig()
    if isinstance(config, TrainConfig):
        return config
    return TrainConfig(**config)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    configured_commit = os.getenv("GIT_COMMIT", "").strip()
    if configured_commit:
        return configured_commit
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_value) + "\n", encoding="utf-8")


def _metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1]).tolist()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": matrix,
        "positive_prevalence": float(np.mean(y_true)),
        "sample_count": int(len(y_true)),
        "positive_count": int(np.sum(y_true)),
        "negative_count": int(len(y_true) - np.sum(y_true)),
    }


def _make_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    seed: int | None = None,
) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
            ),
        ]
    )


def _candidate_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {*EXPECTED_FEATURE_DTYPES, "Churn"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Candidate training data is missing columns: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Candidate training data must contain at least one row.")
    if frame["Churn"].isna().any() or not frame["Churn"].isin([0, 1]).all():
        raise ValueError("Candidate training labels must be non-missing values in {0, 1}.")

    features = frame[EXPECTED_FEATURE_COLUMNS].copy()
    for column, dtype in EXPECTED_FEATURE_DTYPES.items():
        if dtype == "object":
            if features[column].isna().any():
                raise ValueError(f"Candidate training feature {column} contains missing values.")
            features[column] = features[column].astype("object")
        else:
            features[column] = pd.to_numeric(features[column], errors="raise").astype(dtype)
    features["Churn"] = frame["Churn"].astype("int64")
    if features["Churn"].nunique() != 2:
        raise ValueError("Candidate training data must contain both churn classes.")
    return features


def _train_candidate_worker(
    snapshot_path: str,
    base_path: str,
    artifact_dir: str,
    seed: int,
    dataset_hash: str,
    version: str,
) -> None:
    """Fit and package a candidate in a child process that the parent can time out."""
    snapshot = _candidate_training_frame(pd.read_parquet(snapshot_path))
    base = _candidate_training_frame(pd.read_parquet(base_path))
    combined = pd.concat([base, snapshot], ignore_index=True)
    numeric_columns = [
        column
        for column, dtype in EXPECTED_FEATURE_DTYPES.items()
        if dtype != "object"
    ]
    categorical_columns = [
        column for column in EXPECTED_FEATURE_COLUMNS if column not in numeric_columns
    ]
    pipeline = _make_pipeline(numeric_columns, categorical_columns, seed=seed)
    pipeline.fit(combined[EXPECTED_FEATURE_COLUMNS], combined["Churn"])

    timestamp = datetime.now(timezone.utc)
    destination = Path(artifact_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination / "model.joblib")
    _write_json(
        destination / "metrics.json",
        {
            "threshold": 0.5,
            "sample_count": len(combined),
            "training_rows": {
                "base": len(base),
                "new": len(snapshot),
                "combined": len(combined),
            },
            "evaluation_status": "not_evaluated_on_training_data",
        },
    )
    _write_json(
        destination / "feature_schema.json",
        {"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES},
    )
    _write_json(
        destination / "run_metadata.json",
        {
            "seed": seed,
            "dataset_sha256": dataset_hash,
            "git_commit": _git_commit(),
            "python_version": platform.python_version(),
            "library_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": package_version("joblib"),
            },
            "split_sizes": {
                "base_train": len(base),
                "snapshot_train": len(snapshot),
                "combined_train": len(combined),
            },
            "timestamp_utc": timestamp.isoformat(),
            "candidate_version": version,
        },
    )


def train_candidate(
    snapshot_train_df: pd.DataFrame,
    base_train_df: pd.DataFrame,
    seed: int,
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_PATH,
    dataset_hash: str | None = None,
    timeout_seconds: int = DEFAULT_CANDIDATE_TIMEOUT_SECONDS,
    candidate_version: str | None = None,
) -> dict[str, Any]:
    """Train a candidate on base plus new data with a hard process timeout.

    Candidate thresholds are fixed at 0.5; candidate training rows are never
    used to choose a threshold or report performance metrics.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
        raise ValueError("timeout_seconds must be a positive integer.")
    snapshot = _candidate_training_frame(snapshot_train_df)
    base = _candidate_training_frame(base_train_df)

    if dataset_hash is None:
        digest = hashlib.sha256()
        for frame in (base, snapshot):
            payload = frame.to_parquet(index=False, engine="pyarrow")
            digest.update(payload)
        dataset_hash = digest.hexdigest()

    root = Path(artifacts_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = candidate_version or f"{timestamp}-{uuid.uuid4().hex[:8]}"
    if Path(version).name != version or version in {".", ".."}:
        raise ValueError("candidate_version must be a single safe directory name.")
    final_dir = root / version
    if final_dir.is_dir():
        metadata_path = final_dir / "run_metadata.json"
        required_files = (
            final_dir / "model.joblib",
            final_dir / "metrics.json",
            final_dir / "feature_schema.json",
            metadata_path,
        )
        if not all(path.is_file() for path in required_files):
            raise FileExistsError(f"Existing candidate artifact is incomplete: {final_dir}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("seed") != seed or metadata.get("dataset_sha256") != dataset_hash:
            raise FileExistsError(
                f"Existing candidate artifact does not match this run: {final_dir}"
            )
        return {
            "candidate_version": version,
            "artifact_path": final_dir,
            "metrics": json.loads((final_dir / "metrics.json").read_text(encoding="utf-8")),
            "metadata": metadata,
        }
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{version}.", dir=root))

    try:
        with tempfile.TemporaryDirectory(prefix="ml-candidate-") as input_dir:
            snapshot_path = Path(input_dir) / "snapshot.parquet"
            base_path = Path(input_dir) / "base.parquet"
            snapshot.to_parquet(snapshot_path, index=False)
            base.to_parquet(base_path, index=False)

            process = multiprocessing.get_context("spawn").Process(
                target=_train_candidate_worker,
                args=(
                    str(snapshot_path),
                    str(base_path),
                    str(staging_dir),
                    seed,
                    dataset_hash,
                    version,
                ),
            )
            process.start()
            process.join(timeout_seconds)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
                raise TimeoutError(
                    f"Candidate training exceeded {timeout_seconds} seconds."
                )
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Candidate training subprocess failed with exit code {process.exitcode}."
                )

        required_files = {
            "model.joblib",
            "metrics.json",
            "feature_schema.json",
            "run_metadata.json",
        }
        missing_files = sorted(
            name for name in required_files if not (staging_dir / name).is_file()
        )
        if missing_files:
            raise RuntimeError(
                f"Candidate artifact is incomplete: {', '.join(missing_files)}."
            )
        if final_dir.exists():
            raise FileExistsError(f"Candidate version already exists: {final_dir}")
        os.replace(staging_dir, final_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise

    metrics = json.loads((final_dir / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((final_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return {
        "candidate_version": version,
        "artifact_path": final_dir,
        "metrics": metrics,
        "metadata": metadata,
    }


def train(
    config: TrainConfig | Mapping[str, Any] | None = None,
    *,
    log_to_mlflow: bool = True,
    trigger_source: str = "initial",
) -> dict[str, Any]:
    """Train the baseline model and return its artifact directory and metrics."""
    settings = _config_from_input(config)
    raw = load_raw(settings.raw_path)
    cleaned = clean(raw)
    validate_cleaned(cleaned)
    validation_report = {
        "status": "passed",
        "row_count": len(cleaned),
        "columns": list(cleaned.columns),
        "missing_counts": {
            column: int(count)
            for column, count in cleaned.isna().sum().items()
            if count
        },
        "churn_class_counts": {
            str(label): int(count)
            for label, count in cleaned["Churn"].value_counts().sort_index().items()
        },
    }
    cleaned.insert(0, "row_id", np.arange(len(cleaned), dtype=np.int64))

    production_pool, remaining = train_test_split(
        cleaned,
        test_size=0.70,
        stratify=cleaned["Churn"],
        random_state=settings.seed,
    )
    settings.production_pool_path.parent.mkdir(parents=True, exist_ok=True)
    production_pool.to_csv(settings.production_pool_path, index=False)

    train_df, holdout = train_test_split(
        remaining,
        test_size=0.30,
        stratify=remaining["Churn"],
        random_state=settings.seed,
    )
    validation_df, test_df = train_test_split(
        holdout,
        test_size=0.50,
        stratify=holdout["Churn"],
        random_state=settings.seed,
    )

    feature_columns = [
        column for column in REQUIRED_COLUMNS if column not in {"customerID", "Churn"}
    ]
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(cleaned[column])
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]
    pipeline = _make_pipeline(numeric_columns, categorical_columns, seed=settings.seed)
    pipeline.fit(train_df[feature_columns], train_df["Churn"])

    validation_probabilities = pipeline.predict_proba(validation_df[feature_columns])[:, 1]
    threshold = max(
        THRESHOLD_GRID,
        key=lambda candidate: (
            f1_score(
                validation_df["Churn"],
                validation_probabilities >= candidate,
                zero_division=0,
            ),
            -candidate,
        ),
    )
    test_probabilities = pipeline.predict_proba(test_df[feature_columns])[:, 1]
    metrics = _metrics(test_df["Churn"], test_probabilities, threshold)
    metrics["split_sizes"] = {
        "production_pool": len(production_pool),
        "train": len(train_df),
        "validation": len(validation_df),
        "test": len(test_df),
    }

    timestamp = datetime.now(timezone.utc)
    version = timestamp.strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = settings.artifacts_dir / version
    suffix = 1
    while artifact_dir.exists():
        artifact_dir = settings.artifacts_dir / f"{version}-{suffix}"
        suffix += 1
    artifact_dir.mkdir(parents=True)
    joblib.dump(pipeline, artifact_dir / "model.joblib")
    _write_json(artifact_dir / "metrics.json", metrics)
    _write_json(
        artifact_dir / "feature_schema.json",
        {
            "columns": feature_columns,
            "dtypes": {column: str(cleaned[column].dtype) for column in feature_columns},
        },
    )
    raw_hash = _sha256(settings.raw_path)
    _write_json(
        artifact_dir / "run_metadata.json",
        {
            "seed": settings.seed,
            "raw_sha256": raw_hash,
            "dataset_version": raw_hash,
            "git_commit": _git_commit(),
            "python_version": platform.python_version(),
            "library_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": package_version("joblib"),
            },
            "split_sizes": metrics["split_sizes"],
            "timestamp_utc": timestamp.isoformat(),
            "config": asdict(settings),
        },
    )

    if not settings.reference_path.exists():
        settings.reference_path.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(settings.reference_path, index=False)

    registration: ModelRegistration | None = None
    if log_to_mlflow:
        registration = log_and_register_model(
            model=pipeline,
            feature_schema_path=artifact_dir / "feature_schema.json",
            params={
                "seed": settings.seed,
                "classifier": "LogisticRegression",
                "class_weight": "balanced",
                "max_iter": 1000,
                "threshold": threshold,
                "split_sizes": metrics["split_sizes"],
            },
            metrics=metrics,
            dataset_version=raw_hash,
            git_commit=_git_commit(),
            validation_report=validation_report,
            run_id=str(uuid.uuid4()),
            trigger_source=trigger_source,
            decision="SUCCEEDED",
            run_name=f"baseline-{version}",
            candidate_version=version,
            settings=MlflowTrackingSettings(),
        )

    return {
        "artifact_path": artifact_dir,
        "metrics": metrics,
        "dataset_version": raw_hash,
        "mlflow_registration": registration,
    }
