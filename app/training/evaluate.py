"""Paired champion/candidate evaluation on the same labeled holdout."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sqlalchemy import Engine, delete

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, ModelStore
from app.db.models import ModelEvaluation
from app.db.session import create_db_engine


def _model_and_threshold(model: Any) -> tuple[Any, float, str]:
    if isinstance(model, ModelStore):
        return model.active_model, model.threshold, model.model_version
    if isinstance(model, dict) and "artifact_path" in model:
        store = ModelStore(model["artifact_path"])
        return store.active_model, store.threshold, store.model_version
    predictor = getattr(model, "active_model", model)
    threshold = float(getattr(model, "threshold", 0.5))
    version = str(getattr(model, "model_version", getattr(model, "version", "unknown")))
    if not hasattr(predictor, "predict_proba"):
        raise TypeError("Models must expose predict_proba or be a ModelStore.")
    return predictor, threshold, version


def _model_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    predictions = (probabilities >= threshold).astype(np.int64)
    roc_auc = (
        float(roc_auc_score(y_true, probabilities))
        if np.unique(y_true).size == 2
        else None
    )
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": roc_auc,
    }


def _paired_bootstrap_ci(
    y_true: np.ndarray,
    champion_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    if resamples < 1:
        raise ValueError("bootstrap resamples must be positive.")
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    row_count = len(y_true)
    for index in range(resamples):
        sample = rng.integers(0, row_count, size=row_count)
        differences[index] = f1_score(
            y_true[sample], candidate_predictions[sample], zero_division=0
        ) - f1_score(y_true[sample], champion_predictions[sample], zero_division=0)
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def _write_evaluation_rows(
    engine: Engine,
    run_id: UUID,
    champion_version: str,
    candidate_version: str,
    result: dict[str, Any],
) -> None:
    sample_count = int(result["sample_count"])
    with engine.begin() as connection:
        connection.execute(
            delete(ModelEvaluation.__table__).where(ModelEvaluation.run_id == run_id)
        )
        for role, version in (
            ("champion", champion_version),
            ("candidate", candidate_version),
        ):
            for metric_name, value in result[role].items():
                if value is None:
                    continue
                connection.execute(
                    ModelEvaluation.__table__.insert().values(
                        run_id=run_id,
                        model_version=version,
                        metric_name=metric_name,
                        value=float(value),
                        split_id="time_aware_holdout",
                        sample_count=sample_count,
                    )
                )
            for contract, value in result["segment_f1"][role].items():
                connection.execute(
                    ModelEvaluation.__table__.insert().values(
                        run_id=run_id,
                        model_version=version,
                        metric_name=f"segment_f1:{contract}",
                        value=float(value),
                        split_id="time_aware_holdout",
                        sample_count=int(result["segment_sample_counts"][contract]),
                    )
                )

        interval = result["bootstrap_ci"]
        connection.execute(
            ModelEvaluation.__table__.insert().values(
                run_id=run_id,
                model_version=candidate_version,
                metric_name="paired_f1_difference",
                value=float(result["candidate"]["f1"] - result["champion"]["f1"]),
                split_id="time_aware_holdout",
                sample_count=sample_count,
                ci_low=interval["low"],
                ci_high=interval["high"],
            )
        )


def evaluate_models(
    champion: Any,
    candidate: Any,
    holdout_df: pd.DataFrame,
    *,
    run_id: UUID | None = None,
    engine: Engine | None = None,
    bootstrap_n: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Score champion and candidate on identical labeled rows and persist evidence."""
    required = {*EXPECTED_FEATURE_COLUMNS, "Churn", "Contract"}
    missing_columns = sorted(required - set(holdout_df.columns))
    if missing_columns:
        raise ValueError(f"Holdout is missing required columns: {', '.join(missing_columns)}.")
    labeled = holdout_df.loc[holdout_df["Churn"].notna()].copy().reset_index(drop=True)
    if not labeled["Churn"].isin([0, 1]).all():
        raise ValueError("Holdout Churn labels must be in {0, 1}.")
    if labeled.empty:
        raise ValueError("Holdout contains no ground-truth labels.")

    y_true = labeled["Churn"].to_numpy(dtype=np.int64)
    features = labeled[EXPECTED_FEATURE_COLUMNS]
    champion_model, champion_threshold, champion_version = _model_and_threshold(champion)
    candidate_model, candidate_threshold, candidate_version = _model_and_threshold(candidate)
    champion_probabilities = np.asarray(
        champion_model.predict_proba(features)[:, 1], dtype=np.float64
    )
    candidate_probabilities = np.asarray(
        candidate_model.predict_proba(features)[:, 1], dtype=np.float64
    )
    if (
        len(champion_probabilities) != len(y_true)
        or len(candidate_probabilities) != len(y_true)
        or not np.isfinite(champion_probabilities).all()
        or not np.isfinite(candidate_probabilities).all()
        or (champion_probabilities < 0).any()
        or (champion_probabilities > 1).any()
        or (candidate_probabilities < 0).any()
        or (candidate_probabilities > 1).any()
    ):
        raise ValueError("Model probabilities must be finite values in [0, 1].")

    champion_predictions = (champion_probabilities >= champion_threshold).astype(np.int64)
    candidate_predictions = (candidate_probabilities >= candidate_threshold).astype(np.int64)
    segment_f1: dict[str, dict[str, float]] = {"champion": {}, "candidate": {}}
    segment_sample_counts: dict[str, int] = {}
    for contract, group in labeled.groupby("Contract", sort=True, dropna=False):
        key = str(contract)
        segment_sample_counts[key] = len(group)
        positions = labeled.index.get_indexer(group.index)
        segment_f1["champion"][key] = float(
            f1_score(y_true[positions], champion_predictions[positions], zero_division=0)
        )
        segment_f1["candidate"][key] = float(
            f1_score(y_true[positions], candidate_predictions[positions], zero_division=0)
        )

    settings = Settings() if bootstrap_n is None else None
    resamples = bootstrap_n if bootstrap_n is not None else settings.bootstrap_n
    ci_low, ci_high = _paired_bootstrap_ci(
        y_true,
        champion_predictions,
        candidate_predictions,
        resamples,
        seed,
    )
    result = {
        "sample_count": len(labeled),
        "champion": _model_metrics(y_true, champion_probabilities, champion_threshold),
        "candidate": _model_metrics(y_true, candidate_probabilities, candidate_threshold),
        "segment_f1": segment_f1,
        "segment_sample_counts": segment_sample_counts,
        "bootstrap_ci": {
            "confidence_level": 0.95,
            "low": ci_low,
            "high": ci_high,
            "resamples": resamples,
            "seed": seed,
        },
        "holdout_id": "time_aware_holdout",
        "champion_version": champion_version,
        "candidate_version": candidate_version,
    }
    if run_id is not None:
        db_engine = engine or create_db_engine(Settings())
        owns_engine = engine is None
        try:
            _write_evaluation_rows(
                db_engine,
                run_id,
                champion_version,
                candidate_version,
                result,
            )
        finally:
            if owns_engine:
                db_engine.dispose()
    return result
