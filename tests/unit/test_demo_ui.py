from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pandas as pd
import pytest

from services.demo_ui import helpers
from services.demo_ui.content import (
    EXPERIMENTS,
    F1_FLOOR,
    GATES,
    SCENARIOS,
    describe_drift,
    describe_model,
    describe_performance,
    describe_retraining,
    friendly_feature,
    friendly_state,
    suggest_next_step,
)
from services.demo_ui.helpers import (
    FEATURE_PRESETS,
    check_services,
    parse_prometheus_snapshot,
    service_endpoints,
)


def test_feature_presets_match_expected_schema_keys() -> None:
    assert len(FEATURE_PRESETS) >= 2
    for preset in FEATURE_PRESETS.values():
        assert preset["tenure"] >= 0
        assert preset["MonthlyCharges"] >= 0
        assert preset["Contract"] in {"Month-to-month", "One year", "Two year"}


def test_parse_prometheus_snapshot_aggregates_counters_and_gauges() -> None:
    sample = """
# HELP api_requests_total Total API requests
# TYPE api_requests_total counter
api_requests_total{endpoint="/predict",status="200"} 12.0
api_requests_total{endpoint="/health",status="200"} 3.0
# TYPE drift_detected gauge
drift_detected 1.0
# TYPE drift_share gauge
drift_share 0.42
"""
    parsed = parse_prometheus_snapshot(sample)
    assert parsed["api_requests_total"] == 15.0
    assert parsed["drift_detected"] == 1.0
    assert parsed["drift_share"] == 0.42


def test_check_services_handles_unreachable_endpoints_gracefully(monkeypatch) -> None:
    def _raise(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.Client, "get", _raise)
    checks = check_services(timeout=0.1)
    assert len(checks) == len(service_endpoints())
    assert all(not item.healthy for item in checks)
    assert all(item.detail == "ConnectError" for item in checks)


def test_streamlit_entrypoint_does_not_shadow_app_package() -> None:
    import ast
    from pathlib import Path

    demo_dir = Path(__file__).resolve().parents[2] / "services" / "demo_ui"
    assert not (demo_dir / "app.py").exists()
    entrypoint = demo_dir / "streamlit_app.py"
    assert entrypoint.is_file()
    ast.parse(entrypoint.read_text(encoding="utf-8"))


def _latest(**overrides) -> dict:
    latest = {
        "status": "ok",
        "sample_count": 1000,
        "labeled_count": 0,
        "drift_share": 0.1,
        "drift_detected": True,
        "error": None,
        "summary": {
            "features": {
                "Contract": {"score": 0.18, "threshold": 0.1, "drifted": True},
                "MonthlyCharges": {"score": 0.6, "threshold": 0.1, "drifted": True},
                "gender": {"score": 0.01, "threshold": 0.1, "drifted": False},
            },
            "performance": {"status": "unknown", "f1": None, "recall": None, "sample_count": 0},
        },
    }
    latest.update(overrides)
    return latest


def test_drift_description_names_changes_without_blaming_the_model() -> None:
    status = describe_drift(_latest())

    assert status.level == "attention"
    assert "Monthly charges, Contract" in status.detail
    assert "does not mean the model is worse" in status.detail


@pytest.mark.parametrize(
    ("latest", "level"),
    [
        (None, "unknown"),
        (_latest(status="insufficient_data", drift_detected=None), "unknown"),
        (_latest(status="failed", drift_detected=None, error="boom"), "problem"),
        (_latest(drift_detected=False), "good"),
    ],
)
def test_unmeasured_drift_is_never_shown_as_good(latest, level) -> None:
    assert describe_drift(latest).level == level


def test_performance_without_enough_outcomes_is_unknown() -> None:
    status = describe_performance(_latest(labeled_count=12), 100, 0.6)

    assert status.level == "unknown"
    assert "12 real outcomes" in status.detail
    assert describe_performance(None, 100, 0.6).level == "unknown"


def _measured(f1: float, recall: float) -> dict:
    performance = {"status": "ok", "f1": f1, "recall": recall, "sample_count": 998}
    return _latest(summary={"performance": performance})


@pytest.mark.parametrize(
    ("f1", "recall", "level"),
    [(0.58, 0.46, "problem"), (0.65, 0.5, "attention"), (0.65, 0.7, "good")],
)
def test_measured_performance_is_rated_against_the_system_limits(f1, recall, level) -> None:
    status = describe_performance(_measured(f1, recall), 100, 0.6)

    assert status.level == level
    assert f"F1 {f1:.2f}" in status.headline
    assert "998 customers" in status.detail


def test_f1_floor_matches_the_alert_rule() -> None:
    rules = (helpers.PROJECT_ROOT / "monitoring" / "alert_rules.yml").read_text(encoding="utf-8")

    assert f"labeled_f1 < {F1_FLOOR:.2f}" in rules


def test_model_description_covers_missing_and_backup_models() -> None:
    assert describe_model(None).level == "problem"
    info = {"version": "3", "threshold": 0.7, "source": "registry"}
    assert "70%" in describe_model(info).detail
    assert describe_model({**info, "source": "local_fallback"}).level == "attention"


def test_retraining_states_are_translated() -> None:
    assert describe_retraining(None).level == "unknown"
    assert describe_retraining("cooldown_blocked").headline.startswith("Skipped")
    assert describe_retraining("FAILED_TRAINING").level == "problem"
    assert describe_retraining("TRAINING").level == "unknown"
    assert friendly_state("SOMETHING_NEW") == "Something new"


def test_next_step_follows_the_workflow() -> None:
    def step(latest, predictions, labels):
        counts = {"prediction_events": predictions, "outcome_labels": labels}
        return suggest_next_step(latest, counts, 100)

    assert "step 1" in step(None, 0, 0).link_label
    assert "step 3" in step(None, 10, 10).link_label
    assert "step 2" in step(_latest(), 10, 0).link_label
    assert step(_measured(0.58, 0.46), 10, 10).page == "improve"
    stable = step(_measured(0.7, 0.7), 10, 10)
    assert stable.page == "simulate" and "no retraining" in stable.message


def test_next_step_agrees_with_the_accuracy_card() -> None:
    """Regression: a measured F1 was shown next to 'no real outcomes are known yet'."""
    advice = suggest_next_step(_measured(0.58, 0.46), {"prediction_events": 5}, 100)

    assert "No real outcomes" not in advice.message


def test_every_scenario_and_gate_has_wording() -> None:
    from app.training.promote import apply_gates
    from simulator.inject_drift import SCENARIOS as SIMULATOR_SCENARIOS

    settings = SimpleNamespace(
        min_new_labels=200,
        min_per_class=30,
        gate_f1_margin=0.01,
        gate_noninferiority_tol=0.005,
        gate_recall_floor=0.6,
        gate_segment_max_drop=0.05,
    )
    names = {gate.name for gate in apply_gates(None, None, None, settings=settings)}
    assert set(SCENARIOS) == set(SIMULATOR_SCENARIOS)
    assert names == set(GATES)


def test_friendly_feature_names() -> None:
    assert friendly_feature("MonthlyCharges") == "Monthly charges"
    assert friendly_feature("StreamingTV") == "Streaming TV"
    assert friendly_feature("tenure") == "Tenure"


def test_bad_candidate_is_rejected_by_the_real_gates(monkeypatch, tmp_path) -> None:
    """Regression: this demo used settings that do not exist and always crashed."""
    from app.core.config import Settings
    from app.training.train import TrainConfig, train

    reference = pd.read_parquet(helpers.PROJECT_ROOT / "data" / "reference" / "reference.parquet")
    frame = reference.dropna().sample(900, random_state=1).reset_index(drop=True)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    frame["prediction_id"] = [str(uuid4()) for _ in range(len(frame))]
    frame["event_time"] = [start + pd.Timedelta(minutes=i) for i in range(len(frame))]
    frame["label_time"] = frame["event_time"] + pd.Timedelta(days=1)
    baseline = train(
        TrainConfig(
            artifacts_dir=tmp_path / "artifacts",
            production_pool_path=tmp_path / "pool.csv",
            reference_path=tmp_path / "reference.parquet",
        ),
        log_to_mlflow=False,
    )
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setattr(helpers, "fetch_eligible_labeled_data", lambda engine: frame)
    monkeypatch.setattr(helpers, "active_champion_version", lambda _: "champion")
    settings = Settings(model_dir=baseline["artifact_path"])

    outcome = helpers.simulate_bad_candidate_gate_check(None, settings, tmp_path / "bad")

    assert outcome["executed"] is True
    assert outcome["approved"] is False
    failed = {gate["gate"] for gate in outcome["gates"] if not gate["passed"]}
    assert "safety_recall" in failed


@pytest.fixture
def ui_pages(monkeypatch):
    """Replace every service the UI talks to, so pages can be rendered on their own."""
    pytest.importorskip("streamlit")
    from services.demo_ui import streamlit_app as ui

    empty = pd.DataFrame()
    counts = dict.fromkeys(
        [
            "prediction_events",
            "outcome_labels",
            "monitoring_runs",
            "retraining_runs",
            "promotion_events",
            "alert_events",
        ],
        0,
    )
    monkeypatch.setattr(ui, "_get_engine", lambda: None)
    monkeypatch.setattr(ui, "_service_rows", lambda: [("Grafana", "http://x", False, "down")])
    monkeypatch.setattr(ui, "_model_info", lambda: None)
    monkeypatch.setattr(ui, "fetch_latest_monitoring", lambda engine: None)
    monkeypatch.setattr(ui, "fetch_db_counts", lambda engine: counts)
    monkeypatch.setattr(ui, "fetch_recent_predictions", lambda engine, limit: empty)
    monkeypatch.setattr(ui, "fetch_monitoring_runs", lambda engine, limit: empty)
    monkeypatch.setattr(
        ui, "fetch_retraining_and_promotions", lambda engine, limit: (empty, empty, empty)
    )
    monkeypatch.setattr(ui, "fetch_prometheus_metrics", lambda url: {"labeled_f1": float("nan")})
    monkeypatch.setattr(
        ui, "fetch_mlflow_overview", lambda: {"versions": empty.copy(), "runs": empty.copy()}
    )
    monkeypatch.setattr(ui, "fetch_experiment_runs", lambda: empty.copy())
    return ui


def _render(page: str):
    from streamlit.testing.v1 import AppTest

    if page == "overview":

        def script():
            from services.demo_ui import streamlit_app as ui

            ui.main()

        return AppTest.from_function(script, default_timeout=60).run()

    source = f"from services.demo_ui import streamlit_app as ui\nui.{page}_page()\n"
    return AppTest.from_string(source, default_timeout=60).run()


@pytest.mark.parametrize(
    "page", ["overview", "predict", "simulate", "improve", "models", "results"]
)
def test_pages_render_with_no_data_and_services_down(ui_pages, page: str) -> None:
    rendered = _render(page)

    assert not rendered.exception
    assert rendered.title
    if page != "overview":
        assert any("What to do" in block.value for block in rendered.markdown)
        assert any("How to read it" in block.value for block in rendered.markdown)


def test_retraining_button_shows_the_real_result(ui_pages, monkeypatch) -> None:
    """Regression: the button read settings and result fields that do not exist."""
    from app.training.run_retraining import RetrainingResult

    gate = {"name": "safety_recall", "passed": False, "reason": "Too few leavers caught."}
    result = RetrainingResult("run", "REJECTED_QUALITY", (gate,), "v1")
    monkeypatch.setattr(ui_pages, "run_retraining", lambda *args, **kwargs: result)
    rendered = _render("improve")

    button = next(item for item in rendered.button if item.label == "Train a candidate")
    rendered = button.click().run()

    assert not rendered.exception
    assert any("failed a quality check" in item.value for item in rendered.warning)


def test_rollback_needs_confirmation(ui_pages) -> None:
    rendered = _render("improve")

    assert next(item for item in rendered.button if item.label == "Go back").disabled
    rendered = rendered.checkbox[0].check().run()
    assert not next(item for item in rendered.button if item.label == "Go back").disabled


def test_prediction_is_explained_in_words(ui_pages, monkeypatch) -> None:
    answer = {
        "prediction_id": "p1",
        "predicted_class": 1,
        "probability": 0.84,
        "model_version": "1",
    }
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return httpx.Response(200, json=answer, request=httpx.Request("POST", url))

    monkeypatch.setattr(ui_pages, "_model_info", lambda: {"version": "1", "threshold": 0.7})
    monkeypatch.setattr(ui_pages.httpx, "post", fake_post)
    rendered = _render("predict")

    rendered = next(item for item in rendered.button if item.label == "Predict").click().run()

    assert not rendered.exception
    assert len(sent) == 19
    assert rendered.metric[0].value == "84%"
    assert any("Likely to leave" in block.value for block in rendered.markdown)
    assert any("at or above the model's 70% limit" in block.value for block in rendered.markdown)


def test_every_report_experiment_is_explained() -> None:
    from scripts.make_report import SCENARIOS as REPORT_SCENARIOS
    from scripts.run_experiment import SCENARIOS as RUNNER_SCENARIOS

    assert set(EXPERIMENTS) == set(REPORT_SCENARIOS) == set(RUNNER_SCENARIOS)


def test_results_page_lists_experiment_runs(ui_pages, monkeypatch) -> None:
    runs = pd.DataFrame(
        [
            {
                "experiment": "B",
                "scenario": "feature_drift",
                "seed": "42",
                "status": "completed",
                "final_decision": "INVESTIGATE_DRIFT_ONLY",
                "drift_detected": 1.0,
                "f1_before": 0.61,
                "f1_during": 0.6,
                "seconds_to_detect": 40.0,
                "retraining_attempts": 0.0,
                "started_at": pd.Timestamp("2026-12-17", tz="UTC"),
            }
        ]
    )
    monkeypatch.setattr(ui_pages, "fetch_experiment_runs", lambda: runs)

    rendered = _render("results")

    assert not rendered.exception
    table = rendered.dataframe[-1].value
    assert table.iloc[0]["experiment"] == "B. Customer data changes"
    assert table.iloc[0]["final_decision"] == "Investigate drift only"
    assert table.iloc[0]["drift_detected"] == "Yes"
