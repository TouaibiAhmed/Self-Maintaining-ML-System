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
from app.training.promote import initialize_local_champion  # noqa: E402
from app.training.train import train  # noqa: E402

if __name__ == "__main__":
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
            artifacts_dir=artifact_path.parent,
            last_known_good_dir=Path(
                os.getenv("LAST_KNOWN_GOOD_DIR", "artifacts/last_known_good")
            ),
        )
    else:
        artifact_path = Path(result["artifact_path"])
        fallback_dir = Path(
            os.getenv("LAST_KNOWN_GOOD_DIR", "artifacts/last_known_good")
        )
        if not fallback_dir.is_dir():
            tracking_settings = MlflowTrackingSettings()
            active_version = get_champion_alias_version(tracking_settings)
            if active_version is None:
                raise RuntimeError("The configured MLflow champion alias is not set.")
            active_store = load_registry_model(
                active_version,
                cache_dir=artifact_path.parent,
                settings=tracking_settings,
            )
            active_registration = ModelRegistration(
                run_id=registration.run_id,
                model_name=registration.model_name,
                model_version=active_version,
                tracking_uri=registration.tracking_uri,
                model_alias=registration.model_alias,
            )
            initialize_local_champion(
                active_store.model_dir,
                active_registration,
                artifact_version=active_store.candidate_version,
                artifacts_dir=artifact_path.parent,
                last_known_good_dir=fallback_dir,
            )
    print(f"Artifact path: {result['artifact_path']}")
    print(
        f"MLflow model: {registration.model_name} version {registration.model_version}; "
        f"champion alias {'set' if alias_set else 'left unchanged'}"
    )
    print("Metrics:")
    for name, value in result["metrics"].items():
        print(f"{name}: {value}")
