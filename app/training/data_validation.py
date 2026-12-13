"""Pandera validation for the cleaned Telco churn dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pandera import Check, Column, DataFrameSchema

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES

REQUIRED_COLUMNS = [
    "customerID",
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
    "Churn",
]

NUMERIC_COLUMNS = {
    "SeniorCitizen": int,
    "tenure": int,
    "MonthlyCharges": float,
    "TotalCharges": float,
    "Churn": int,
}

TRAINING_REQUIRED_COLUMNS = [
    "prediction_id",
    "event_time",
    *EXPECTED_FEATURE_COLUMNS,
    "Churn",
]


@dataclass(frozen=True)
class TrainingFrameReport:
    """Structured validation result for a labeled retraining frame."""

    is_valid: bool
    row_count: int
    class_counts: dict[int, int]
    errors: tuple[str, ...]
    missing_counts: dict[str, int]
    duplicate_prediction_ids: int
    data_errors: tuple[str, ...]
    minimum_errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible validation evidence for run records."""
        return {
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "class_counts": {str(label): count for label, count in self.class_counts.items()},
            "errors": list(self.errors),
            "data_errors": list(self.data_errors),
            "minimum_errors": list(self.minimum_errors),
            "missing_counts": self.missing_counts,
            "duplicate_prediction_ids": self.duplicate_prediction_ids,
        }

    @property
    def valid(self) -> bool:
        """Alias for callers that prefer a concise validity attribute."""
        return self.is_valid


def _minimum(cfg: Any, name: str) -> int:
    if isinstance(cfg, Mapping):
        value = cfg.get(name, cfg.get(name.upper()))
    else:
        value = getattr(cfg, name, getattr(cfg, name.upper(), None))
    if value is None:
        raise ValueError(f"Training validation config is missing {name}.")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Training validation config {name} must be a positive integer.")
    return value


def validate_training_frame(
    df: pd.DataFrame,
    cfg: Any,
    *,
    minimum_rows: int | None = None,
    minimum_per_class: int | None = None,
    check_class_counts: bool = True,
) -> TrainingFrameReport:
    """Validate retraining rows and return all discovered issues in a report."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    errors: list[str] = []
    missing_columns = [column for column in TRAINING_REQUIRED_COLUMNS if column not in df]
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}.")

    available = [column for column in TRAINING_REQUIRED_COLUMNS if column in df]
    missing_counts = {
        column: int(df[column].isna().sum())
        for column in available
        if df[column].isna().any()
    }
    if missing_counts:
        errors.append(
            "Missing values found: "
            + ", ".join(f"{column}={count}" for column, count in missing_counts.items())
            + "."
        )

    duplicate_count = 0
    if "prediction_id" in df:
        duplicate_count = int(df["prediction_id"].duplicated(keep=False).sum())
        if duplicate_count:
            errors.append(f"Duplicate prediction_id values found in {duplicate_count} rows.")
        if not df["prediction_id"].map(lambda value: isinstance(value, str)).all():
            errors.append("prediction_id values must be strings.")
        elif df["prediction_id"].str.strip().eq("").any():
            errors.append("prediction_id values must not be empty.")

    if "event_time" in df:
        if not pd.api.types.is_datetime64_any_dtype(df["event_time"].dtype):
            errors.append("event_time must have a datetime dtype.")
        elif df["event_time"].dt.tz is None:
            errors.append("event_time must use a timezone-aware datetime dtype.")

    for column, dtype in EXPECTED_FEATURE_DTYPES.items():
        if column not in df:
            continue
        values = df[column]
        if dtype == "object":
            if not values.map(lambda value: isinstance(value, str)).all():
                errors.append(f"{column} must contain text values.")
            elif values.str.strip().eq("").any():
                errors.append(f"{column} values must not be empty.")
            continue
        if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
            values.dtype
        ):
            errors.append(f"{column} must have a numeric dtype.")
            continue
        if dtype == "int64" and not pd.api.types.is_integer_dtype(values.dtype):
            errors.append(f"{column} must have an integer dtype.")
            continue
        if dtype == "float64" and not pd.api.types.is_float_dtype(values.dtype):
            errors.append(f"{column} must have a floating-point dtype.")
            continue
        numeric = pd.to_numeric(values, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=np.float64, na_value=np.nan)).all():
            errors.append(f"{column} values must be finite.")
        if column == "SeniorCitizen" and not numeric.isin([0, 1]).all():
            errors.append("SeniorCitizen values must be 0 or 1.")
        if column == "tenure" and not numeric.between(0, 72).all():
            errors.append("tenure values must be between 0 and 72.")
        if column in {"MonthlyCharges", "TotalCharges"} and (numeric < 0).any():
            errors.append(f"{column} values must be greater than or equal to 0.")

    if "Churn" in df:
        churn = df["Churn"]
        if not pd.api.types.is_integer_dtype(churn.dtype) or pd.api.types.is_bool_dtype(
            churn.dtype
        ):
            errors.append("Churn must have an integer dtype.")
        elif not churn.isin([0, 1]).all():
            errors.append("Churn values must be 0 or 1.")

    class_counts: dict[int, int] = {}
    if "Churn" in df:
        for label in (0, 1):
            class_counts[label] = int((df["Churn"] == label).sum())

    data_errors = tuple(errors)
    required_rows = (
        _minimum(cfg, "min_new_labels") if minimum_rows is None else minimum_rows
    )
    required_per_class = (
        _minimum(cfg, "min_per_class")
        if minimum_per_class is None
        else minimum_per_class
    )
    if isinstance(required_rows, bool) or not isinstance(required_rows, int) or required_rows < 1:
        raise ValueError("minimum_rows must be a positive integer.")
    if (
        isinstance(required_per_class, bool)
        or not isinstance(required_per_class, int)
        or required_per_class < 1
    ):
        raise ValueError("minimum_per_class must be a positive integer.")
    minimum_errors: list[str] = []
    if len(df) < required_rows:
        minimum_errors.append(
            f"Too few rows: found {len(df)}, require at least {required_rows}."
        )
    if check_class_counts:
        for label in (0, 1):
            count = class_counts.get(label, 0)
            if count < required_per_class:
                minimum_errors.append(
                    f"Too few rows for Churn={label}: found {count}, "
                    f"require at least {required_per_class}."
                )
    errors.extend(minimum_errors)

    return TrainingFrameReport(
        is_valid=not errors,
        row_count=len(df),
        class_counts=class_counts,
        errors=tuple(errors),
        missing_counts=missing_counts,
        duplicate_prediction_ids=duplicate_count,
        data_errors=data_errors,
        minimum_errors=tuple(minimum_errors),
    )


def build_schema(reference: pd.DataFrame) -> DataFrameSchema:
    """Build a schema using categories observed in the cleaned reference data."""
    columns: dict[str, Column] = {}
    for column in REQUIRED_COLUMNS:
        if column in NUMERIC_COLUMNS:
            checks = []
            if column in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}:
                checks.append(Check.ge(0))
            if column == "Churn":
                checks.append(Check.isin([0, 1]))
            columns[column] = Column(
                NUMERIC_COLUMNS[column],
                checks=checks,
                nullable=column == "TotalCharges",
                required=True,
            )
        else:
            categories = (
                reference[column].dropna().unique().tolist()
                if column in reference.columns
                else []
            )
            columns[column] = Column(
                str,
                checks=Check.isin(categories),
                nullable=False,
                required=True,
            )

    return DataFrameSchema(columns, strict=True, coerce=False, checks=None)


def validate_cleaned(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Validate cleaned data and return it unchanged when validation succeeds."""
    schema = build_schema(df if reference is None else reference)
    return schema.validate(df, lazy=True)
