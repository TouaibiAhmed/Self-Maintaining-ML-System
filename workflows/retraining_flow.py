"""Prefect flow: guarded churn-model retraining, started by an alert, a schedule, or a person.

Run ``python workflows/retraining_flow.py`` to serve the ``retraining-flow/retraining``
deployment. Each stage is a Prefect task over the persisted stages in
``app.training.retraining_workflow``; only network and database-connection errors are retried.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefect import flow, task  # noqa: E402
from prefect.cache_policies import NO_CACHE  # noqa: E402
from prefect.runtime import flow_run  # noqa: E402
from prefect.schedules import Cron  # noqa: E402
from prefect.tasks import exponential_backoff  # noqa: E402

from app.training import retraining_workflow as workflow  # noqa: E402

logger = logging.getLogger(__name__)
FLOW_NAME = "retraining-flow"
DEPLOYMENT_NAME = "retraining"

# Stage name, function, and time limit in seconds, in execution order.
STAGES: tuple[tuple[str, Callable[..., Any], int], ...] = (
    ("check_trigger_and_cooldown", workflow.check_trigger_and_cooldown, 120),
    ("fetch_eligible_labeled_data", workflow.fetch_eligible_labeled_data_task, 600),
    ("validate_data", workflow.validate_data_task, 600),
    ("create_dataset_snapshot", workflow.create_dataset_snapshot_task, 600),
    ("train_candidate", workflow.train_candidate_task, 2700),
    ("evaluate_candidate_vs_champion", workflow.evaluate_candidate_task, 1200),
    ("apply_quality_gates", workflow.apply_quality_gates_task, 600),
    ("register_candidate", workflow.register_candidate_task, 1200),
    ("promote_if_approved", workflow.promote_if_approved_task, 600),
    ("smoke_test_serving", workflow.smoke_test_serving_task, 300),
    ("record_result_and_notify", workflow.record_result_and_notify_task, 300),
)


def retry_only_transient_errors(_task: Any, _task_run: Any, state: Any) -> bool:
    """Retry network and connection failures; never a timeout or a recorded decision."""
    if state.name == "TimedOut":
        return False
    try:
        state.result()
    except workflow.NonRetryableOutcome:
        return False
    except Exception as exc:
        return workflow.is_transient_error(exc)
    return False


def _stage_task(name: str, function: Callable[..., Any], timeout_seconds: int):
    return task(
        function,
        name=name,
        retries=3,
        retry_delay_seconds=exponential_backoff(backoff_factor=30),
        retry_condition_fn=retry_only_transient_errors,
        timeout_seconds=timeout_seconds,
        cache_policy=NO_CACHE,
    )


STAGE_TASKS = [(name, _stage_task(name, function, timeout)) for name, function, timeout in STAGES]


@flow(name=FLOW_NAME, description="Guarded churn-model retraining with promotion gates.")
def retraining_flow(
    trigger_source: str = "manual",
    alert_id: str | None = None,
    alertname: str | None = None,
    alert_status: str | None = None,
) -> dict[str, Any]:
    """Run every stage in order and return the decision; a failure is recorded, then raised."""
    context = workflow.StageContext(
        flow_run_id=str(flow_run.id),
        trigger_source=trigger_source,
        alert_id=alert_id,
        alertname=alertname,
        alert_status=alert_status,
    )
    (_, check), *stages = STAGE_TASKS
    try:
        context.run_context = check(context)
        if not context.run_context["allowed"]:
            return {"started": False, "reason": context.run_context["reason"]}
        for name, stage in stages:
            context.results[name] = stage(context)
    except workflow.NonRetryableOutcome as exc:
        # A rejection (for example invalid data) is a valid decision, not a broken run.
        workflow.record_failure(context, exc)
        return {"started": True, "decision": "rejected", "reason": str(exc)}
    except Exception as exc:
        workflow.record_failure(context, exc)
        raise
    return context.results["record_result_and_notify"]


def serve() -> None:
    """Serve the deployment with the nightly data check; one run at a time."""
    schedule = Cron(
        os.getenv("RETRAIN_SCHEDULE_CRON", "0 2 * * *"),
        timezone="UTC",
        parameters={"trigger_source": "scheduled"},
    )
    retraining_flow.serve(name=DEPLOYMENT_NAME, schedules=[schedule], limit=1)


if __name__ == "__main__":
    serve()
