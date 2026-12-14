"""Create a deterministic, synthetic Telco-shaped CSV for local tests and CI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No phone service", "No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def create_synthetic_raw(path: Path = DEFAULT_OUTPUT) -> Path:
    """Write synthetic training rows, refusing to overwrite an existing dataset."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {path}")

    rng = np.random.default_rng(2026)
    row_count = 4000
    frame = pd.DataFrame(
        {column: rng.choice(values, row_count) for column, values in CATEGORIES.items()}
    )
    frame.insert(0, "customerID", [f"CI{i:05d}" for i in range(row_count)])
    frame["SeniorCitizen"] = rng.integers(0, 2, row_count)
    frame["tenure"] = rng.integers(0, 73, row_count)
    frame["MonthlyCharges"] = rng.uniform(18, 120, row_count).round(2)
    frame["TotalCharges"] = (frame["MonthlyCharges"] * frame["tenure"]).round(2)
    churn_risk = (
        0.12
        + 0.32 * frame["Contract"].eq("Month-to-month")
        + 0.10 * frame["tenure"].lt(12)
        + 0.08 * frame["InternetService"].eq("Fiber optic")
    )
    frame["Churn"] = np.where(rng.random(row_count) < churn_risk, "Yes", "No")

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        output = create_synthetic_raw(args.output)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f"Created {output} with 4000 synthetic rows.")


if __name__ == "__main__":
    main()
