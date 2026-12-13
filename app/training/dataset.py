"""Fetch, time-split, and snapshot labeled prediction events for retraining."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
from sqlalchemy import Connection, Engine, select

from app.core.config import Settings
from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.db.models import OutcomeLabel, PredictionEvent
from app.db.session import create_db_engine

DEFAULT_SNAPSHOT_ROOT = Path("data/processed/snapshots")
DATASET_COLUMNS = [
    "prediction_id",
    "event_time",
    "label_time",
    *EXPECTED_FEATURE_COLUMNS,
    "Churn",
]


class TimeAwareSplit(NamedTuple):
    """Chronologically ordered training and evaluation datasets."""

    new_training_part: pd.DataFrame
    evaluation_holdout: pd.DataFrame


@dataclass(frozen=True)
class DatasetSnapshot:
    """Paths and content-addressed metadata for one immutable snapshot."""

    dataset_version: str
    sha256: str
    row_count: int
    class_counts: dict[int, int]
    time_range: dict[str, str | None]
    directory: Path
    data_path: Path
    manifest_path: Path


def _records_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    expected_features = set(EXPECTED_FEATURE_COLUMNS)
    for row in rows:
        payload = row["feature_payload"]
        if set(payload) != expected_features:
            missing = sorted(expected_features - set(payload))
            extra = sorted(set(payload) - expected_features)
            raise ValueError(
                f"Prediction feature schema mismatch; missing={missing}, extra={extra}."
            )
        records.append(
            {
                "prediction_id": str(row["prediction_id"]),
                "event_time": row["event_time"],
                "label_time": row["label_time"],
                **payload,
                "Churn": int(row["observed_label"]),
            }
        )
    frame = pd.DataFrame.from_records(records, columns=DATASET_COLUMNS)
    if not frame.empty:
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
    return frame


def fetch_eligible_labeled_data(
    connection: Connection | None = None,
    settings: Settings | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Load labeled prediction events, joined by prediction_id and ordered oldest first."""
    statement = (
        select(
            PredictionEvent.prediction_id,
            PredictionEvent.event_time,
            PredictionEvent.feature_payload,
            OutcomeLabel.observed_label,
            OutcomeLabel.label_time,
        )
        .join(OutcomeLabel, OutcomeLabel.prediction_id == PredictionEvent.prediction_id)
        .order_by(PredictionEvent.event_time, PredictionEvent.prediction_id)
    )
    if connection is not None:
        rows = connection.execute(statement).mappings().all()
        return _records_to_frame(rows)

    db_engine = engine or create_db_engine(settings or Settings())
    owns_engine = engine is None
    try:
        with db_engine.connect() as db_connection:
            rows = db_connection.execute(statement).mappings().all()
        return _records_to_frame(rows)
    finally:
        if owns_engine:
            db_engine.dispose()


def split_time_aware(df: pd.DataFrame) -> TimeAwareSplit:
    """Put the oldest 70% of labeled events in training and newest 30% in holdout."""
    required = {"prediction_id", "event_time"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Time-aware split requires columns: {', '.join(missing)}.")
    if len(df) < 2:
        raise ValueError("Time-aware split requires at least two labeled events.")
    if df["event_time"].isna().any():
        raise ValueError("Time-aware split cannot use missing event_time values.")

    ordered = df.sort_values(
        ["event_time", "prediction_id"], kind="mergesort"
    ).reset_index(drop=True)
    split_at = min(len(ordered) - 1, max(1, int(len(ordered) * 0.70)))
    return TimeAwareSplit(
        new_training_part=ordered.iloc[:split_at].copy(),
        evaluation_holdout=ordered.iloc[split_at:].copy(),
    )


def _snapshot_bytes(df: pd.DataFrame) -> bytes:
    if df.empty:
        raise ValueError("Cannot create a snapshot from an empty dataset.")
    required = {"prediction_id", "event_time", "Churn"}
    missing = sorted(required - set(df.columns))
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"Cannot create a snapshot without required columns: {names}.")
    if df["Churn"].isna().any() or not df["Churn"].isin([0, 1]).all():
        raise ValueError("Snapshot labels must be non-missing values in {0, 1}.")
    if df["event_time"].isna().any():
        raise ValueError("Snapshot event_time values must not be missing.")

    ordered = df.copy()
    ordered = ordered.sort_values(
        ["event_time", "prediction_id"], kind="mergesort"
    ).reset_index(drop=True)
    buffer = BytesIO()
    ordered.to_parquet(buffer, index=False, engine="pyarrow")
    return buffer.getvalue()


def create_snapshot(
    df: pd.DataFrame,
    snapshot_root: Path = DEFAULT_SNAPSHOT_ROOT,
) -> DatasetSnapshot:
    """Write an immutable Parquet snapshot and deterministic JSON manifest."""
    parquet_bytes = _snapshot_bytes(df)
    digest = hashlib.sha256(parquet_bytes).hexdigest()
    dataset_version = digest
    root = Path(snapshot_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / dataset_version
    data_path = destination / "dataset.parquet"
    manifest_path = destination / "manifest.json"

    class_counts = {
        int(label): int(count)
        for label, count in df["Churn"].value_counts(dropna=False).items()
    }
    event_times = pd.to_datetime(df["event_time"], utc=True)
    time_range = {
        "start": event_times.min().isoformat(),
        "end": event_times.max().isoformat(),
    }
    manifest = {
        "dataset_version": dataset_version,
        "sha256": digest,
        "row_count": len(df),
        "class_counts": {str(label): count for label, count in sorted(class_counts.items())},
        "time_range": time_range,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    if destination.exists():
        if not data_path.is_file():
            raise FileExistsError(f"Snapshot directory is incomplete: {destination}")
        existing_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if existing_digest != digest:
            raise ValueError(
                f"Existing snapshot hash does not match its dataset version: {destination}"
            )
    else:
        temporary = root / f".{dataset_version}.{uuid.uuid4().hex}.tmp"
        temporary.mkdir()
        try:
            (temporary / "dataset.parquet").write_bytes(parquet_bytes)
            (temporary / "manifest.json").write_bytes(manifest_bytes)
            try:
                os.replace(temporary, destination)
            except OSError:
                if not destination.exists():
                    raise
        finally:
            if temporary.exists():
                for child in temporary.iterdir():
                    child.unlink()
                temporary.rmdir()

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot manifest is missing: {manifest_path}")
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError(f"Existing snapshot manifest does not match the dataset: {manifest_path}")

    return DatasetSnapshot(
        dataset_version=dataset_version,
        sha256=digest,
        row_count=len(df),
        class_counts=class_counts,
        time_range=time_range,
        directory=destination,
        data_path=data_path,
        manifest_path=manifest_path,
    )
