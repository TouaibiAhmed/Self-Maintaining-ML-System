"""Scheduled and alert-triggered, guarded model retraining workflow."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
from datetime import datetime, timedelta, timezone
from typing import Any

from airflow import DAG
from airflow.exceptions import AirflowException, AirflowFailException
from airflow.operators.python import PythonOperator, ShortCircuitOperator

logger = logging.getLogger(__name__)
APP_PYTHON = "/opt/project-venv/bin/python"
APP_TASK_RUNNER = "app.training.airflow_task_runner"
TASK_TIMEOUTS = {
    "check_trigger_and_cooldown": timedelta(minutes=2),
    "fetch_eligible_labeled_data": timedelta(minutes=10),
    "validate_data": timedelta(minutes=10),
    "create_dataset_snapshot": timedelta(minutes=10),
    "train_candidate": timedelta(minutes=45),
    "evaluate_candidate_vs_champion": timedelta(minutes=20),
    "apply_quality_gates": timedelta(minutes=10),
    "register_candidate": timedelta(minutes=20),
    "promote_if_approved": timedelta(minutes=10),
    "smoke_test_serving": timedelta(minutes=5),
    "record_result_and_notify": timedelta(minutes=5),
}
UPSTREAM_TASKS = tuple(TASK_TIMEOUTS)


def _xcom_outputs(task_instance: Any) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for task_id in UPSTREAM_TASKS:
        value = task_instance.xcom_pull(task_ids=task_id)
        if value is not None:
            values[task_id] = value
    return values


def _stop_child(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
        else:
            process.kill()
        process.wait()


def _execute_app_task(payload: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    process = subprocess.Popen(
        [APP_PYTHON, "-m", APP_TASK_RUNNER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name == "posix"),
        cwd="/opt/project",
    )
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminate_child(_signum: int, _frame: Any) -> None:
        _stop_child(process)
        raise AirflowException("Airflow task was terminated; application worker stopped.")

    signal.signal(signal.SIGTERM, terminate_child)
    try:
        try:
            stdout, stderr = process.communicate(
                json.dumps(payload),
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            _stop_child(process)
            raise AirflowFailException("Application stage exceeded its task timeout.") from exc
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    output_lines = [line for line in stdout.splitlines() if line.strip()]
    if not output_lines:
        logger.error("Application stage produced no result: %s", stderr[-2000:])
        raise AirflowFailException("Application task worker returned no structured result.")
    try:
        result = json.loads(output_lines[-1])
    except json.JSONDecodeError as exc:
        logger.error("Application stage returned invalid JSON: %s", stderr[-2000:])
        raise AirflowFailException("Application task worker returned invalid output.") from exc
    if process.returncode != 0 or not result.get("ok"):
        message = str(result.get("message", "Application task failed."))
        logger.error(
            "airflow_application_task_failed",
            extra={
                "stage": payload["stage"],
                "error_type": result.get("error_type"),
                "stderr": stderr[-2000:],
            },
        )
        if result.get("retryable"):
            raise AirflowException(message)
        raise AirflowFailException(message)
    return result


def _run_external_stage(stage: str, **context: Any) -> Any:
    dag_run = context.get("dag_run")
    task_instance = context["ti"]
    timeout = int(TASK_TIMEOUTS[stage].total_seconds()) - 5
    payload = {
        "stage": stage,
        "dag_run_id": str(getattr(dag_run, "run_id", "")),
        "run_type": str(
            getattr(getattr(dag_run, "run_type", None), "value", "manual")
        ),
        "conf": dict(getattr(dag_run, "conf", None) or {}),
        "upstream": _xcom_outputs(task_instance),
        "run_context": task_instance.xcom_pull(
            task_ids="check_trigger_and_cooldown",
            key="run_context",
        ),
    }
    result = _execute_app_task(payload, timeout)
    if stage == "check_trigger_and_cooldown":
        task_instance.xcom_push(
            key="run_context",
            value=result["run_context"],
        )
    return result["result"]


def _failure_callback(context: dict[str, Any]) -> None:
    dag_run = context.get("dag_run")
    task_instance = context.get("ti")
    error = context.get("exception")
    payload = {
        "stage": "record_failure",
        "dag_run_id": str(getattr(dag_run, "run_id", "")),
        "run_type": str(
            getattr(getattr(dag_run, "run_type", None), "value", "manual")
        ),
        "conf": dict(getattr(dag_run, "conf", None) or {}),
        "upstream": _xcom_outputs(task_instance) if task_instance is not None else {},
        "run_context": (
            task_instance.xcom_pull(
                task_ids="check_trigger_and_cooldown",
                key="run_context",
            )
            if task_instance is not None
            else None
        ),
        "error": (
            f"{type(error).__name__}: {error}" if error is not None else "Task failed."
        ),
    }
    _execute_app_task(payload, timeout_seconds=55)


with DAG(
    dag_id="retraining_dag",
    description="Guarded customer churn retraining from alerts or scheduled data checks.",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=os.getenv("RETRAIN_SCHEDULE_CRON", "0 2 * * *"),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={
        "owner": "mlops",
        "retries": 3,
        "retry_delay": timedelta(seconds=30),
        "retry_exponential_backoff": True,
        "max_retry_delay": timedelta(minutes=5),
        "on_failure_callback": _failure_callback,
    },
    tags=["mlops", "retraining"],
) as dag:
    trigger_check = ShortCircuitOperator(
        task_id="check_trigger_and_cooldown",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "check_trigger_and_cooldown"},
        execution_timeout=TASK_TIMEOUTS["check_trigger_and_cooldown"],
    )
    fetch_data = PythonOperator(
        task_id="fetch_eligible_labeled_data",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "fetch_eligible_labeled_data"},
        execution_timeout=TASK_TIMEOUTS["fetch_eligible_labeled_data"],
    )
    validate_data = PythonOperator(
        task_id="validate_data",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "validate_data"},
        execution_timeout=TASK_TIMEOUTS["validate_data"],
    )
    snapshot = PythonOperator(
        task_id="create_dataset_snapshot",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "create_dataset_snapshot"},
        execution_timeout=TASK_TIMEOUTS["create_dataset_snapshot"],
    )
    train_candidate = PythonOperator(
        task_id="train_candidate",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "train_candidate"},
        execution_timeout=TASK_TIMEOUTS["train_candidate"],
    )
    evaluate_candidate = PythonOperator(
        task_id="evaluate_candidate_vs_champion",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "evaluate_candidate_vs_champion"},
        execution_timeout=TASK_TIMEOUTS["evaluate_candidate_vs_champion"],
    )
    quality_gates = PythonOperator(
        task_id="apply_quality_gates",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "apply_quality_gates"},
        execution_timeout=TASK_TIMEOUTS["apply_quality_gates"],
    )
    register_candidate = PythonOperator(
        task_id="register_candidate",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "register_candidate"},
        execution_timeout=TASK_TIMEOUTS["register_candidate"],
    )
    promote_candidate = PythonOperator(
        task_id="promote_if_approved",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "promote_if_approved"},
        execution_timeout=TASK_TIMEOUTS["promote_if_approved"],
    )
    serving_smoke_test = PythonOperator(
        task_id="smoke_test_serving",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "smoke_test_serving"},
        execution_timeout=TASK_TIMEOUTS["smoke_test_serving"],
    )
    record_result = PythonOperator(
        task_id="record_result_and_notify",
        python_callable=_run_external_stage,
        op_kwargs={"stage": "record_result_and_notify"},
        execution_timeout=TASK_TIMEOUTS["record_result_and_notify"],
    )

    (
        trigger_check
        >> fetch_data
        >> validate_data
        >> snapshot
        >> train_candidate
        >> evaluate_candidate
        >> quality_gates
        >> register_candidate
        >> promote_candidate
        >> serving_smoke_test
        >> record_result
    )
