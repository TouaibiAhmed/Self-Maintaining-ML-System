from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.training.evaluate import evaluate_models


class _ProbabilityModel:
    def __init__(self, *, perfect: bool, model_version: str) -> None:
        self.perfect = perfect
        self.threshold = 0.5
        self.model_version = model_version

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.perfect:
            positive = (features["tenure"].to_numpy() % 2) == 1
            probabilities = np.where(positive, 0.9, 0.1)
        else:
            probabilities = np.full(len(features), 0.7)
        return np.column_stack((1 - probabilities, probabilities))


def _holdout() -> pd.DataFrame:
    rows = 12
    data: dict[str, object] = {
        column: ["Female" if column == "gender" else "Yes"] * rows
        for column in EXPECTED_FEATURE_COLUMNS
        if column not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    }
    data.update(
        {
            "SeniorCitizen": [0] * rows,
            "tenure": list(range(rows)),
            "MonthlyCharges": [45.5] * rows,
            "TotalCharges": [100.0] * rows,
            "Churn": [index % 2 for index in range(rows)],
            "Contract": ["Month-to-month" if index % 2 else "One year" for index in range(rows)],
        }
    )
    frame = pd.DataFrame(data)
    frame.loc[[0, 1], "Churn"] = np.nan
    return frame


def test_evaluate_models_scores_both_versions_on_same_labeled_holdout() -> None:
    result = evaluate_models(
        _ProbabilityModel(perfect=False, model_version="champion-v1"),
        _ProbabilityModel(perfect=True, model_version="candidate-v2"),
        _holdout(),
        bootstrap_n=25,
        seed=42,
    )

    assert result["sample_count"] == 10
    assert result["champion_version"] == "champion-v1"
    assert result["candidate_version"] == "candidate-v2"
    assert result["candidate"]["f1"] == 1.0
    assert result["candidate"]["roc_auc"] == 1.0
    assert set(result["segment_f1"]["candidate"]) == {"Month-to-month", "One year"}
    assert (
        result["bootstrap_ci"]
        == evaluate_models(
            _ProbabilityModel(perfect=False, model_version="champion-v1"),
            _ProbabilityModel(perfect=True, model_version="candidate-v2"),
            _holdout(),
            bootstrap_n=25,
            seed=42,
        )["bootstrap_ci"]
    )
