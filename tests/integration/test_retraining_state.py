from datetime import datetime, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.db.models import OutcomeLabel, PredictionEvent, RetrainingRun
from app.db.session import engine
from app.training.dataset import fetch_eligible_labeled_data
from app.training.state import RetrainingState, transition_retraining_run


def test_state_transitions_are_persisted_and_invalid_edges_rejected() -> None:
    connection = engine.connect()
    transaction = connection.begin()
    run_id = uuid4()
    now = datetime.now(timezone.utc)
    connection.execute(
        RetrainingRun.__table__.insert().values(
            run_id=run_id,
            trigger_source="test",
            state=RetrainingState.IDLE.value,
            dataset_version="pending",
            started_at=now,
            details={
                "state_history": [{"state": RetrainingState.IDLE.value, "at": now.isoformat()}]
            },
        )
    )
    try:
        path = [
            RetrainingState.DATA_CHECK,
            RetrainingState.TRAINING,
            RetrainingState.EVALUATION,
            RetrainingState.REGISTERED_CANDIDATE,
            RetrainingState.PROMOTION,
            RetrainingState.SERVING_SMOKE_TEST,
            RetrainingState.SUCCEEDED,
        ]
        for state in path:
            transition_retraining_run(
                connection,
                run_id,
                state,
                at=now,
                details={"last_transition": state.value},
            )
        row = (
            connection.execute(
                select(RetrainingRun.__table__).where(RetrainingRun.run_id == run_id)
            )
            .mappings()
            .one()
        )

        assert row["state"] == RetrainingState.SUCCEEDED.value
        assert [entry["state"] for entry in row["details"]["state_history"]] == [
            RetrainingState.IDLE.value,
            *[state.value for state in path],
        ]
        assert row["details"]["last_transition"] == RetrainingState.SUCCEEDED.value
        with pytest.raises(ValueError, match="Invalid retraining transition"):
            transition_retraining_run(connection, run_id, RetrainingState.PROMOTION)
    finally:
        transaction.rollback()
        connection.close()


def test_fetch_eligible_labeled_data_joins_labels_and_orders_by_event_time() -> None:
    connection = engine.connect()
    transaction = connection.begin()
    now = datetime(2099, 1, 1, tzinfo=timezone.utc)
    labeled_id, unlabeled_id = uuid4(), uuid4()
    feature_payload = {
        column: (
            0
            if column in {"SeniorCitizen", "tenure"}
            else 0.0
            if column in {"MonthlyCharges", "TotalCharges"}
            else "Female"
            if column == "gender"
            else "Yes"
        )
        for column in EXPECTED_FEATURE_COLUMNS
    }
    try:
        connection.execute(
            PredictionEvent.__table__.insert(),
            [
                {
                    "prediction_id": labeled_id,
                    "event_time": now,
                    "feature_payload": feature_payload,
                    "predicted_class": 0,
                    "predicted_probability": 0.1,
                    "model_version": "test-version",
                    "request_id": "test-labeled",
                    "latency_ms": 1.0,
                },
                {
                    "prediction_id": unlabeled_id,
                    "event_time": now.replace(day=2),
                    "feature_payload": feature_payload,
                    "predicted_class": 1,
                    "predicted_probability": 0.9,
                    "model_version": "test-version",
                    "request_id": "test-unlabeled",
                    "latency_ms": 1.0,
                },
            ],
        )
        connection.execute(
            OutcomeLabel.__table__.insert().values(
                prediction_id=labeled_id,
                observed_label=1,
                label_time=now,
                label_source="test",
            )
        )

        frame = fetch_eligible_labeled_data(connection=connection)
        ids = frame["prediction_id"].tolist()

        assert labeled_id.__str__() in ids
        assert unlabeled_id.__str__() not in ids
        assert frame["event_time"].is_monotonic_increasing
        assert frame.loc[frame["prediction_id"] == str(labeled_id), "Churn"].item() == 1
    finally:
        transaction.rollback()
        connection.close()
