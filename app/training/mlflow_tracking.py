"""MLflow tracking and registry operations for baseline and candidate models."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MlflowTrackingSettings(BaseSettings):
    """MLflow settings loaded from environment or the project .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "customer-churn"
    model_name: str = "churn-model"
    model_alias: str = "champion"

    @field_validator("mlflow_tracking_uri", "mlflow_experiment_name", "model_name", "model_alias")
    @classmethod
    def strip_setting(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("MLflow settings must not be empty.")
        return normalized


@dataclass(frozen=True)
class ModelRegistration:
    """References to a completed MLflow run and its registered model version."""

    run_id: str
    model_name: str
    model_version: str
    tracking_uri: str
    model_alias: str


def _client(settings: MlflowTrackingSettings) -> MlflowClient:
    return MlflowClient(
        tracking_uri=settings.mlflow_tracking_uri,
        registry_uri=settings.mlflow_tracking_uri,
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _flatten_metrics(values: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            metrics.update(_flatten_metrics(value, f"{name}_"))
        elif isinstance(value, Real) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                metrics[name] = number
    return metrics


def _normalize_params(values: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            result[key] = str(value)
        else:
            result[key] = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return result


def log_and_register_model(
    *,
    model: Any,
    feature_schema_path: Path,
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
    dataset_version: str,
    git_commit: str | None,
    validation_report: Mapping[str, Any],
    run_id: str,
    trigger_source: str,
    decision: str,
    run_name: str,
    settings: MlflowTrackingSettings | None = None,
) -> ModelRegistration:
    """Log a fitted model and provenance, then create its registry version."""
    runtime_settings = settings or MlflowTrackingSettings()
    schema_path = Path(feature_schema_path)
    if not schema_path.is_file():
        raise FileNotFoundError(f"Feature schema artifact does not exist: {schema_path}")
    if not dataset_version:
        raise ValueError("dataset_version must not be empty.")

    mlflow.set_tracking_uri(runtime_settings.mlflow_tracking_uri)
    mlflow.set_registry_uri(runtime_settings.mlflow_tracking_uri)
    mlflow.set_experiment(runtime_settings.mlflow_experiment_name)
    tags = {
        "run_id": str(run_id),
        "trigger_source": trigger_source,
        "decision": decision,
        "dataset_version": dataset_version,
        "git_commit": git_commit or "unknown",
    }
    logged_params = _normalize_params(
        {
            **params,
            "dataset_version": dataset_version,
            "git_commit": git_commit or "unknown",
        }
    )
    run_metrics = _flatten_metrics(metrics)

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.set_tags(tags)
        if logged_params:
            mlflow.log_params(logged_params)
        if run_metrics:
            mlflow.log_metrics(run_metrics)
        mlflow.log_dict(_jsonable(validation_report), "validation_report.json")
        mlflow.log_artifact(str(schema_path), artifact_path="model_metadata")
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="cloudpickle",
        )
        mlflow_run_id = active_run.info.run_id

    registered = mlflow.register_model(
        model_uri=f"runs:/{mlflow_run_id}/model",
        name=runtime_settings.model_name,
    )
    client = _client(runtime_settings)
    version = str(registered.version)
    for key, value in tags.items():
        client.set_model_version_tag(runtime_settings.model_name, version, key, value)
    return ModelRegistration(
        run_id=mlflow_run_id,
        model_name=runtime_settings.model_name,
        model_version=version,
        tracking_uri=runtime_settings.mlflow_tracking_uri,
        model_alias=runtime_settings.model_alias,
    )


def log_evaluation_metrics(
    registration: ModelRegistration,
    metrics: Mapping[str, Any],
) -> None:
    """Append evaluation evidence to the already-registered training run."""
    values = _flatten_metrics(metrics)
    if not values:
        return
    client = MlflowClient(
        tracking_uri=registration.tracking_uri,
        registry_uri=registration.tracking_uri,
    )
    for key, value in values.items():
        client.log_metric(registration.run_id, key, value)


def set_decision_tag(
    registration: ModelRegistration,
    decision: str,
) -> None:
    """Set the final decision on both the tracking run and registry version."""
    client = MlflowClient(
        tracking_uri=registration.tracking_uri,
        registry_uri=registration.tracking_uri,
    )
    client.set_tag(registration.run_id, "decision", decision)
    client.set_model_version_tag(
        registration.model_name,
        registration.model_version,
        "decision",
        decision,
    )


def get_champion_alias_version(
    settings: MlflowTrackingSettings | None = None,
) -> str | None:
    """Return the version currently assigned to the configured champion alias."""
    runtime_settings = settings or MlflowTrackingSettings()
    registered_model = _client(runtime_settings).get_registered_model(runtime_settings.model_name)
    return registered_model.aliases.get(runtime_settings.model_alias)


def set_champion_alias(
    registration: ModelRegistration,
    version: str | None = None,
) -> None:
    """Assign the configured champion alias to a registered model version."""
    client = MlflowClient(
        tracking_uri=registration.tracking_uri,
        registry_uri=registration.tracking_uri,
    )
    client.set_registered_model_alias(
        registration.model_name,
        registration.model_alias,
        version or registration.model_version,
    )


def set_champion_alias_if_missing(
    registration: ModelRegistration,
) -> bool:
    """Set the initial champion alias without replacing an existing champion."""
    settings = MlflowTrackingSettings(
        mlflow_tracking_uri=registration.tracking_uri,
        model_name=registration.model_name,
        model_alias=registration.model_alias,
    )
    if get_champion_alias_version(settings) is not None:
        return False
    set_champion_alias(registration)
    return True


def restore_champion_alias(
    registration: ModelRegistration,
    previous_version: str | None,
) -> None:
    """Restore a prior alias assignment or remove a newly created alias."""
    client = MlflowClient(
        tracking_uri=registration.tracking_uri,
        registry_uri=registration.tracking_uri,
    )
    if previous_version is None:
        client.delete_registered_model_alias(
            registration.model_name,
            registration.model_alias,
        )
    else:
        client.set_registered_model_alias(
            registration.model_name,
            registration.model_alias,
            previous_version,
        )
