"""Train and package the initial churn model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.model_loader import load_registry_model  # noqa: E402
from app.training.mlflow_tracking import (  # noqa: E402
    MlflowTrackingSettings,
    ModelRegistration,
    get_champion_alias_version,
    set_champion_alias_if_missing,
)
from app.training.promote import (  # noqa: E402
    active_champion_version,
    initialize_local_champion,
)
from app.training.train import train  # noqa: E402


def _existing_champion_version(settings: MlflowTrackingSettings) -> str | None:
    """Return the alias only when the registered model exists; propagate registry failures."""
    from mlflow import MlflowClient

    client = MlflowClient(
        tracking_uri=settings.mlflow_tracking_uri,
        registry_uri=settings.mlflow_tracking_uri,
    )
    escaped_name = settings.model_name.replace("'", "''")
    registered_models = client.search_registered_models(
        filter_string=f"name = '{escaped_name}'",
        max_results=1,
    )
    if not registered_models:
        return None
    return get_champion_alias_version(settings)


def _has_local_champion(artifacts_dir: Path, last_known_good_dir: Path) -> bool:
    required_files = ("model.joblib", "feature_schema.json", "metrics.json")
    if not all((last_known_good_dir / name).is_file() for name in required_files):
        return False
    try:
        active_champion_version(artifacts_dir)
    except (FileNotFoundError, ValueError):
        return False
    return True


def _copy_registered_champion(
    version: str,
    tracking_settings: MlflowTrackingSettings,
    artifacts_dir: Path,
    last_known_good_dir: Path,
) -> None:
    active_store = load_registry_model(
        version,
        cache_dir=artifacts_dir,
        settings=tracking_settings,
    )
    registration = ModelRegistration(
        run_id=active_store.promotion_run_id or f"initial-bootstrap-{version}",
        model_name=tracking_settings.model_name,
        model_version=version,
        tracking_uri=tracking_settings.mlflow_tracking_uri,
        model_alias=tracking_settings.model_alias,
    )
    initialize_local_champion(
        active_store.model_dir,
        registration,
        artifact_version=active_store.candidate_version or active_store.model_dir.name,
        artifacts_dir=artifacts_dir,
        last_known_good_dir=last_known_good_dir,
    )


def main() -> None:
    """Register a baseline only when the registry has no champion alias."""
    tracking_settings = MlflowTrackingSettings()
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    last_known_good_dir = Path(
        os.getenv("LAST_KNOWN_GOOD_DIR", str(artifacts_dir / "last_known_good"))
    )
    existing_version = _existing_champion_version(tracking_settings)
    if existing_version is not None:
        if not _has_local_champion(artifacts_dir, last_known_good_dir):
            _copy_registered_champion(
                existing_version,
                tracking_settings,
                artifacts_dir,
                last_known_good_dir,
            )
        print(f"Existing MLflow champion version {existing_version}; baseline training skipped.")
        return

    result = train(log_to_mlflow=True, trigger_source="initial")
    registration = result["mlflow_registration"]
    if registration is None:
        raise RuntimeError("Initial model was not registered with MLflow.")
    alias_set = set_champion_alias_if_missing(registration)
    if alias_set:
        artifact_path = Path(result["artifact_path"])
        initialize_local_champion(
            artifact_path,
            registration,
            artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", artifact_path.parent)),
            last_known_good_dir=last_known_good_dir,
        )
    elif not _has_local_champion(artifacts_dir, last_known_good_dir):
        active_version = get_champion_alias_version(tracking_settings)
        if active_version is None:
            raise RuntimeError("The configured MLflow champion alias is not set.")
        _copy_registered_champion(
            active_version,
            tracking_settings,
            artifacts_dir,
            last_known_good_dir,
        )
    print(f"Artifact path: {result['artifact_path']}")
    print(
        f"MLflow model: {registration.model_name} version {registration.model_version}; "
        f"champion alias {'set' if alias_set else 'left unchanged'}"
    )
    print("Metrics:")
    for name, value in result["metrics"].items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
