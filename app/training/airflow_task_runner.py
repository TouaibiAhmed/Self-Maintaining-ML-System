"""Run one Airflow stage inside the project's SQLAlchemy 2 runtime."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any


class XComValues:
    """Small XCom adapter so app task functions do not depend on Airflow imports."""

    def __init__(self, values: dict[str, Any], run_context: dict[str, Any] | None) -> None:
        self.values = values
        self.run_context = run_context

    def xcom_pull(self, *, task_ids: str, key: str = "return_value") -> Any:
        if task_ids == "check_trigger_and_cooldown" and key == "run_context":
            return self.run_context
        return self.values.get(task_ids)

    def xcom_push(self, *, key: str, value: Any) -> None:
        if key == "run_context":
            self.run_context = value


def _stage_function(stage: str):
    from app.training import airflow_workflow as workflow

    functions = {
        "check_trigger_and_cooldown": workflow.check_trigger_and_cooldown,
        "fetch_eligible_labeled_data": workflow.fetch_eligible_labeled_data_task,
        "validate_data": workflow.validate_data_task,
        "create_dataset_snapshot": workflow.create_dataset_snapshot_task,
        "train_candidate": workflow.train_candidate_task,
        "evaluate_candidate_vs_champion": workflow.evaluate_candidate_task,
        "apply_quality_gates": workflow.apply_quality_gates_task,
        "register_candidate": workflow.register_candidate_task,
        "promote_if_approved": workflow.promote_if_approved_task,
        "smoke_test_serving": workflow.smoke_test_serving_task,
        "record_result_and_notify": workflow.record_result_and_notify_task,
        "record_failure": workflow.record_failure,
    }
    try:
        return workflow, functions[stage]
    except KeyError as exc:
        raise ValueError(f"Unknown Airflow stage: {stage}") from exc


def run(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a stage and classify its failure for Airflow retry policy."""
    try:
        workflow, function = _stage_function(str(payload["stage"]))
        dag_run = SimpleNamespace(
            run_id=str(payload.get("dag_run_id", "")),
            conf=dict(payload.get("conf") or {}),
            run_type=SimpleNamespace(value=str(payload.get("run_type", "manual"))),
        )
        task_instance = XComValues(
            dict(payload.get("upstream") or {}),
            payload.get("run_context"),
        )
        context: dict[str, Any] = {"dag_run": dag_run, "ti": task_instance}
        if payload["stage"] == "record_failure":
            context["exception"] = RuntimeError(str(payload.get("error", "Task failed.")))
        result = function(context)
        output: dict[str, Any] = {"ok": True, "result": result}
        if payload["stage"] == "check_trigger_and_cooldown":
            output["run_context"] = task_instance.run_context
        return output
    except Exception as exc:
        retryable = False
        if "workflow" in locals():
            if not isinstance(exc, workflow.NonRetryableOutcome):
                retryable = workflow.is_transient_error(exc)
        return {
            "ok": False,
            "retryable": retryable,
            "error_type": type(exc).__name__,
            "message": str(exc) or type(exc).__name__,
        }


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        result = run(payload)
    except Exception as exc:
        result = {
            "ok": False,
            "retryable": False,
            "error_type": type(exc).__name__,
            "message": str(exc) or type(exc).__name__,
        }
    print(json.dumps(result, default=str, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
