"""The Prefect flow runs stages in order, records failures, and retries only transient errors."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

prefect = pytest.importorskip("prefect")

from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from app.training.retraining_workflow import NonRetryableOutcome  # noqa: E402
from workflows import retraining_flow as orchestration  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def stages(monkeypatch):
    """Replace every stage with a recorder; a test can make one stage raise."""
    calls: list[str] = []
    failures: dict[str, Exception] = {}
    recorded: list[Exception] = []

    def make(name: str):
        def stage(context):
            calls.append(name)
            if name in failures:
                raise failures[name]
            if name == "check_trigger_and_cooldown":
                return {
                    "run_id": "r1",
                    "allowed": context.trigger_source != "blocked",
                    "reason": "x",
                }
            return {"stage": name, "seen": sorted(context.results)}

        return stage

    tasks = [
        (name, orchestration._stage_task(name, make(name), 60))
        for name, _function, _timeout in orchestration.STAGES
    ]
    monkeypatch.setattr(orchestration, "STAGE_TASKS", tasks)
    monkeypatch.setattr(
        orchestration.workflow, "record_failure", lambda context, error: recorded.append(error)
    )
    return SimpleNamespace(calls=calls, failures=failures, recorded=recorded)


def test_all_stages_run_in_order_and_see_earlier_results(stages) -> None:
    result = orchestration.retraining_flow(trigger_source="manual")

    assert stages.calls == [name for name, _function, _timeout in orchestration.STAGES]
    assert result["stage"] == "record_result_and_notify"
    assert "train_candidate" in result["seen"]
    assert stages.recorded == []


def test_blocked_trigger_stops_before_any_work(stages) -> None:
    result = orchestration.retraining_flow(trigger_source="blocked")

    assert result == {"started": False, "reason": "x"}
    assert stages.calls == ["check_trigger_and_cooldown"]


def test_data_rejection_is_a_recorded_decision_not_a_crash(stages) -> None:
    stages.failures["validate_data"] = NonRetryableOutcome("too few labels")

    result = orchestration.retraining_flow()

    assert result["decision"] == "rejected"
    assert stages.calls[-1] == "validate_data"
    assert [str(error) for error in stages.recorded] == ["too few labels"]


def test_unexpected_failure_is_recorded_then_raised(stages) -> None:
    stages.failures["train_candidate"] = ValueError("bad artifact")

    with pytest.raises(ValueError, match="bad artifact"):
        orchestration.retraining_flow()

    assert stages.calls[-1] == "train_candidate"
    assert isinstance(stages.recorded[0], ValueError)


def _state(name: str, error: Exception | None):
    def result():
        if error is not None:
            raise error

    return SimpleNamespace(name=name, result=result)


@pytest.mark.parametrize(
    ("state", "retry"),
    [
        (_state("Failed", ConnectionError("network down")), True),
        (_state("Failed", NonRetryableOutcome("rejected")), False),
        (_state("Failed", ValueError("bad input")), False),
        (_state("TimedOut", TimeoutError("too slow")), False),
    ],
)
def test_only_transient_errors_are_retried(state, retry) -> None:
    assert orchestration.retry_only_transient_errors(None, None, state) is retry


def test_schedule_marks_runs_as_scheduled(monkeypatch) -> None:
    served = {}
    monkeypatch.setattr(
        orchestration.retraining_flow, "serve", lambda **kwargs: served.update(kwargs)
    )
    monkeypatch.setenv("RETRAIN_SCHEDULE_CRON", "0 3 * * *")

    orchestration.serve()

    (schedule,) = served["schedules"]
    assert served["name"] == "retraining" and served["limit"] == 1
    assert schedule.cron == "0 3 * * *"
    assert schedule.parameters == {"trigger_source": "scheduled"}
