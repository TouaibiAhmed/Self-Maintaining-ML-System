"""Train and package the initial churn model."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.training.mlflow_tracking import set_champion_alias_if_missing  # noqa: E402
from app.training.train import train  # noqa: E402

if __name__ == "__main__":
    result = train(log_to_mlflow=True, trigger_source="initial")
    registration = result["mlflow_registration"]
    if registration is None:
        raise RuntimeError("Initial model was not registered with MLflow.")
    alias_set = set_champion_alias_if_missing(registration)
    print(f"Artifact path: {result['artifact_path']}")
    print(
        f"MLflow model: {registration.model_name} version {registration.model_version}; "
        f"champion alias {'set' if alias_set else 'left unchanged'}"
    )
    print("Metrics:")
    for name, value in result["metrics"].items():
        print(f"{name}: {value}")
