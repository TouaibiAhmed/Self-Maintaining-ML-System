"""Persisted retraining workflow states and validated state transitions."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Engine, select, update

from app.db.models import RetrainingRun


class RetrainingState(str, Enum):
    """Milestone 6 retraining state names."""

    IDLE = "IDLE"
    DATA_CHECK = "DATA_CHECK"
    REJECTED_DATA = "REJECTED_DATA"
    TRAINING = "TRAINING"
    FAILED_TRAINING = "FAILED_TRAINING"
    EVALUATION = "EVALUATION"
    REJECTED_QUALITY = "REJECTED_QUALITY"
    REGISTERED_CANDIDATE = "REGISTERED_CANDIDATE"
    REJECTED_ARTIFACT = "REJECTED_ARTIFACT"
    PROMOTION = "PROMOTION"
    SERVING_SMOKE_TEST = "SERVING_SMOKE_TEST"
    ROLLBACK = "ROLLBACK"
    SUCCEEDED = "SUCCEEDED"


_ALLOWED_TRANSITIONS = {
    RetrainingState.IDLE: {
        RetrainingState.DATA_CHECK,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.DATA_CHECK: {
        RetrainingState.REJECTED_DATA,
        RetrainingState.TRAINING,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.TRAINING: {
        RetrainingState.EVALUATION,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.EVALUATION: {
        RetrainingState.REJECTED_QUALITY,
        RetrainingState.REGISTERED_CANDIDATE,
        RetrainingState.REJECTED_ARTIFACT,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.REGISTERED_CANDIDATE: {
        RetrainingState.REJECTED_ARTIFACT,
        RetrainingState.PROMOTION,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.PROMOTION: {
        RetrainingState.SERVING_SMOKE_TEST,
        RetrainingState.ROLLBACK,
        RetrainingState.FAILED_TRAINING,
    },
    RetrainingState.SERVING_SMOKE_TEST: {
        RetrainingState.SUCCEEDED,
        RetrainingState.ROLLBACK,
    },
    RetrainingState.REJECTED_DATA: set(),
    RetrainingState.FAILED_TRAINING: set(),
    RetrainingState.REJECTED_QUALITY: set(),
    RetrainingState.REJECTED_ARTIFACT: set(),
    RetrainingState.ROLLBACK: set(),
    RetrainingState.SUCCEEDED: set(),
}


def is_valid_transition(current: RetrainingState, following: RetrainingState) -> bool:
    """Return whether a state edge is permitted by the retraining workflow."""
    return following in _ALLOWED_TRANSITIONS[current]


def transition_retraining_run(
    connection: Connection,
    run_id: UUID,
    next_state: RetrainingState,
    *,
    at: datetime | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Atomically append a state transition to the run's audit history."""
    row = (
        connection.execute(
            select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id).with_for_update()
        )
        .mappings()
        .one()
    )
    try:
        current_state = RetrainingState(row["state"])
    except ValueError as exc:
        raise ValueError(f"Unknown persisted retraining state: {row['state']}") from exc
    if not is_valid_transition(current_state, next_state):
        raise ValueError(f"Invalid retraining transition: {current_state} -> {next_state}.")

    timestamp = at or datetime.now(timezone.utc)
    history = list(row["details"].get("state_history", []))
    history.append({"state": next_state.value, "at": timestamp.isoformat()})
    updated_details = {**row["details"], "state_history": history}
    if details:
        updated_details.update(details)
    connection.execute(
        update(RetrainingRun.__table__)
        .where(RetrainingRun.run_id == run_id)
        .values(state=next_state.value, details=updated_details)
    )


def persist_state_transition(
    engine: Engine,
    run_id: UUID,
    next_state: RetrainingState,
    *,
    at: datetime | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Persist one state transition in its own database transaction."""
    with engine.begin() as connection:
        transition_retraining_run(
            connection,
            run_id,
            next_state,
            at=at,
            details=details,
        )
