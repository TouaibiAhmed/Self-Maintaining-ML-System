"""Streamlit demo UI: a guided, plain-language tour of the self-maintaining churn system.

Each page is one function and only the open page runs. Every page starts with the same short
introduction (what it is, what to do, how to read it); wording lives in ``content.py``.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.monitoring.drift_report import DEFAULT_REFERENCE_PATH  # noqa: E402
from app.monitoring.run_monitor import (  # noqa: E402
    MonitorConfig,
    _active_model_predictor,
    run_once,
)
from app.training.promote import rollback  # noqa: E402
from app.training.run_retraining import RunRetrainingConfig, run_retraining  # noqa: E402
from scripts.dvc_pipeline import load_params, run_evaluate, run_prepare, run_train  # noqa: E402
from scripts.experiment_tracking import (  # noqa: E402
    EXPERIMENT_NAME,
    fetch_experiment_runs,
    log_saved_results,
)
from scripts.make_report import FIGURE_FILES, generate_report  # noqa: E402
from services.demo_ui.content import (  # noqa: E402
    EXPERIMENTS,
    GATES,
    GLOSSARY,
    SCENARIOS,
    Status,
    describe_drift,
    describe_model,
    describe_performance,
    describe_retraining,
    friendly_feature,
    friendly_gate,
    friendly_state,
    suggest_next_step,
)
from services.demo_ui.helpers import (  # noqa: E402
    FEATURE_PRESETS,
    PROJECT_ROOT,
    check_services,
    fetch_db_counts,
    fetch_latest_monitoring,
    fetch_mlflow_overview,
    fetch_monitoring_runs,
    fetch_prometheus_metrics,
    fetch_recent_predictions,
    fetch_retraining_and_promotions,
    simulate_bad_candidate_gate_check,
)
from simulator.deliver_labels import deliver_labels  # noqa: E402
from simulator.pending_labels import DEFAULT_PENDING_LABELS_PATH  # noqa: E402
from simulator.replay import DEFAULT_POOL_PATH, build_traffic, load_pool, replay  # noqa: E402

API_URL = os.getenv("DEMO_API_URL", "http://api:8000").rstrip("/")
MONITOR_METRICS_URL = os.getenv("DEMO_MONITOR_URL", "http://monitor:8001").rstrip("/") + "/metrics"
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "No"]
PAYMENTS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
SERVICE_PURPOSES = {
    "Prediction API": "answers predictions",
    "Monitor Metrics": "raw health-check numbers",
    "MLflow Registry": "stores every model version",
    "Prometheus": "collects measurements",
    "Grafana": "live charts",
    "Alertmanager": "sends alerts",
    "Alert Receiver": "records alerts",
    "Prefect": "runs and schedules retraining",
}
LEVEL_STYLE = {
    "good": ("green", ":material/check_circle:", "OK"),
    "attention": ("orange", ":material/warning:", "Worth a look"),
    "problem": ("red", ":material/error:", "Problem"),
    "unknown": ("gray", ":material/help:", "Not known yet"),
}
PAGES: dict[str, Any] = {}


# --- Shared building blocks -------------------------------------------------------------------


@st.cache_resource
def _get_engine():
    return create_db_engine(Settings())


@st.cache_data(ttl=15, show_spinner=False)
def _service_rows() -> list[tuple[str, str, bool, str]]:
    return [(c.name, c.public_url, c.healthy, c.detail) for c in check_services()]


def _model_info() -> dict[str, Any] | None:
    try:
        response = httpx.get(f"{API_URL}/model-info", timeout=3.0)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def _intro(title: str, what: str, do: str, read: str) -> None:
    """The same short introduction on every page."""
    st.title(title)
    st.markdown(what)
    with st.container(border=True):
        do_col, read_col = st.columns(2, gap="large")
        do_col.markdown(f":material/touch_app: **What to do**\n\n{do}")
        read_col.markdown(f":material/visibility: **How to read it**\n\n{read}")


def _section(title: str, explanation: str) -> None:
    st.subheader(title)
    st.caption(explanation)


def _status_card(title: str, status: Status) -> None:
    color, icon, word = LEVEL_STYLE[status.level]
    with st.container(border=True, height="stretch"):
        st.caption(title)
        st.markdown(f"#### {status.headline}")
        st.badge(word, icon=icon, color=color)
        st.markdown(status.detail)


def _table(df: pd.DataFrame, columns: dict[str, Any], empty: str) -> None:
    """Show only the useful columns, with readable headings, or say why there is nothing."""
    if df.empty:
        st.info(empty, icon=":material/inbox:")
        return
    st.dataframe(
        df[[name for name in columns if name in df.columns]],
        column_config=columns,
        hide_index=True,
    )


def _time(label: str = "When (UTC)"):
    return st.column_config.DatetimeColumn(label, format="D MMM YYYY, HH:mm")


def _run_action(action: Callable[[], Any], spinner: str, failure: str) -> Any | None:
    """Run a button's work; on failure explain it instead of showing a stack trace."""
    try:
        with st.spinner(spinner):
            return action()
    except Exception as exc:  # the demo page must stay usable whatever a job raises
        st.error(f"{failure}\n\n`{type(exc).__name__}: {exc}`", icon=":material/error:")
        return None


def _gate_table(gates: list[dict[str, Any]]) -> None:
    rows = []
    for gate in gates:
        name, question = friendly_gate(str(gate.get("name") or gate.get("gate")))
        rows.append(
            {
                "check": name,
                "question": question,
                "result": "✅ Passed" if gate["passed"] else "❌ Failed",
                "reason": gate["reason"],
            }
        )
    _table(
        pd.DataFrame(rows),
        {"check": "Check", "question": "Question", "result": "Result", "reason": "Reason"},
        "No quality checks were run.",
    )


# --- Pages ------------------------------------------------------------------------------------


def overview_page() -> None:
    engine, settings = _get_engine(), Settings()
    st.title("A churn model that looks after itself")
    st.markdown(
        "This system predicts which telecom customers are likely to leave. It also **watches its "
        "own quality**, trains a replacement when needed, and only switches to a new model that "
        "proves it is better."
    )

    latest = fetch_latest_monitoring(engine)
    counts = fetch_db_counts(engine)
    retraining, _, _ = fetch_retraining_and_promotions(engine, limit=1)
    last_state = None if retraining.empty else retraining.iloc[0]["state"]

    _section("How is it doing?", "The four things that matter, from the most recent results.")
    cards = [
        ("Live model", describe_model(_model_info())),
        ("Customer data", describe_drift(latest)),
        (
            "Model accuracy",
            describe_performance(latest, settings.min_labels, settings.gate_recall_floor),
        ),
        ("Last retraining", describe_retraining(last_state)),
    ]
    for column, (title, status) in zip(st.columns(4), cards, strict=True):
        with column:
            _status_card(title, status)
    if latest is not None:
        st.caption(f"Last health check: {latest['started_at']:%d %b %Y, %H:%M} UTC")

    step = suggest_next_step(latest, counts, settings.min_labels)
    with st.container(border=True):
        st.markdown(f":material/lightbulb: **Suggested next step.** {step.message}")
        st.page_link(PAGES[step.page], label=step.link_label, icon=":material/arrow_forward:")

    _section("How it works", "One loop, repeated for as long as the system runs.")
    steps = [
        ("1. Predict", "Each customer gets a risk of leaving. Every answer is saved."),
        ("2. Learn the truth", "Later, we find out who really left."),
        ("3. Check", "Has the data changed? Is the model still accurate?"),
        ("4. Retrain", "If needed, a candidate model is trained on newer customers."),
        ("5. Decide", "It goes live only if it passes all seven checks."),
    ]
    for column, (title, text) in zip(st.columns(5), steps, strict=True):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)

    _section("Activity so far", "Everything recorded in the database since it was created.")
    totals = [
        ("Predictions", "prediction_events", "Customers scored by the model."),
        ("Real outcomes", "outcome_labels", "Customers whose true outcome is known."),
        ("Health checks", "monitoring_runs", "Times the model was checked."),
        ("Retrainings", "retraining_runs", "Includes skipped and rejected attempts."),
        ("Decisions", "promotion_events", "Candidates accepted, refused or rolled back."),
        ("Alerts", "alert_events", "Warnings sent by the monitoring tools."),
    ]
    for column, (label, key, explanation) in zip(st.columns(6), totals, strict=True):
        column.metric(label, f"{counts[key]:,}", help=explanation)

    with st.expander("What do these words mean?", icon=":material/menu_book:"):
        for word, meaning in GLOSSARY.items():
            st.markdown(f"**{word}:** {meaning}")
    st.info(
        "**This is a demonstration.** Customers come from a public dataset, and the changes and "
        "outcomes are simulated. The results say nothing about a real business.",
        icon=":material/science:",
    )


def predict_page() -> None:
    _intro(
        "Make a prediction",
        "Describe one customer and ask the live model how likely they are to leave.",
        "Pick an example customer, change any detail you like, then press **Predict**.",
        "The result is a risk from 0% to 100%. At or above the model's limit, the customer is "
        "flagged as likely to leave.",
    )
    info = _model_info()
    if info is None:
        st.error(
            "The prediction service is not answering. Check **Services** in the side menu.",
            icon=":material/error:",
        )

    _section("Describe the customer", "These six details usually matter most.")
    preset_name = st.selectbox("Start from an example", list(FEATURE_PRESETS))
    preset = FEATURE_PRESETS[preset_name]
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        payload = {
            **preset,
            "Contract": c1.selectbox(
                "Contract", CONTRACTS, index=CONTRACTS.index(preset["Contract"])
            ),
            "InternetService": c2.selectbox(
                "Internet service", INTERNET, index=INTERNET.index(preset["InternetService"])
            ),
            "PaymentMethod": c3.selectbox(
                "Payment method", PAYMENTS, index=PAYMENTS.index(preset["PaymentMethod"])
            ),
            "tenure": c1.slider("Months as a customer", 0, 72, int(preset["tenure"])),
            "MonthlyCharges": c2.number_input(
                "Monthly bill ($)", 0.0, 200.0, float(preset["MonthlyCharges"])
            ),
            "TotalCharges": c3.number_input(
                "Total paid so far ($)",
                0.0,
                10000.0,
                float(preset["TotalCharges"]),
                help="Usually close to the monthly bill multiplied by the number of months.",
            ),
        }
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/search:")
    with st.expander("The other 13 details (taken from the example)"):
        edited = {
            "Contract",
            "InternetService",
            "PaymentMethod",
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
        }
        others = [
            {"detail": friendly_feature(key), "value": str(value)}
            for key, value in preset.items()
            if key not in edited
        ]
        _table(pd.DataFrame(others), {"detail": "Detail", "value": "Value"}, "None.")

    if submitted:

        def _predict() -> dict[str, Any]:
            response = httpx.post(f"{API_URL}/predict", json=payload, timeout=5.0)
            response.raise_for_status()
            return response.json()

        result = _run_action(_predict, "Asking the model...", "The prediction did not work.")
        if result is not None:
            _prediction_result(result, info)

    _section(
        "Latest predictions",
        "Every prediction is saved. The real outcome stays empty until it becomes known.",
    )
    recent = fetch_recent_predictions(_get_engine(), limit=10)
    if not recent.empty:
        outcome = {0: "Stayed", 1: "Left"}
        recent["prediction"] = recent["predicted_class"].map({0: "Will stay", 1: "Will leave"})
        recent["actual"] = recent["observed_label"].map(outcome).fillna("Not known yet")
        recent["predicted_probability"] = recent["predicted_probability"] * 100
    _table(
        recent,
        {
            "event_time": _time(),
            "prediction": "Prediction",
            "predicted_probability": st.column_config.ProgressColumn(
                "Risk of leaving", min_value=0, max_value=100, format="%.0f%%"
            ),
            "actual": "Real outcome",
            "model_version": "Model version",
            "prediction_id": "Prediction ID",
        },
        "No predictions yet. Make one above.",
    )


def _prediction_result(result: dict[str, Any], info: dict[str, Any] | None) -> None:
    leaving = result["predicted_class"] == 1
    risk = float(result["probability"])
    with st.container(border=True):
        number, words = st.columns([1, 3], vertical_alignment="center")
        number.metric("Risk of leaving", f"{risk:.0%}")
        with words:
            st.markdown("#### " + ("Likely to leave" if leaving else "Likely to stay"))
            if info is not None:
                limit = float(info["threshold"])
                side = "at or above" if leaving else "below"
                st.markdown(f"The risk is {side} the model's {limit:.0%} limit.")
            st.progress(min(max(risk, 0.0), 1.0))
        st.caption(
            f"Saved as prediction {result['prediction_id']} (model version "
            f"{result['model_version']})."
        )


def simulate_page() -> None:
    engine, settings = _get_engine(), Settings()
    _intro(
        "Simulate and check",
        "Recreate what happens over weeks in a few clicks: customers arrive, their real outcome "
        "becomes known, and the model's health is checked.",
        "Follow the three steps **in order**. Start with *Normal customers*, then repeat with "
        "*Customer data changes* and compare.",
        "Two separate questions are answered: **has the data changed?** and **is the model still "
        "accurate?** The first can be yes while the model is still fine.",
    )
    _send_customers_step()
    _reveal_outcomes_step(engine)
    _health_check_step(engine, settings)
    _latest_check(engine, settings)


def _send_customers_step() -> None:
    with st.container(border=True):
        _section(
            "Step 1. Send customers",
            "Sends simulated customers to the live model, as if they arrived today.",
        )
        c1, c2 = st.columns(2)
        scenario = c1.selectbox(
            "What kind of customers?", list(SCENARIOS), format_func=lambda key: SCENARIOS[key][0]
        )
        n_rows = c2.slider(
            "How many?",
            100,
            1500,
            1000,
            step=100,
            help="A health check compares the most recent customers, so send enough to fill it.",
        )
        st.markdown(f":material/info: {SCENARIOS[scenario][1]}")
        with st.expander("Advanced"):
            seed = st.number_input(
                "Random seed",
                min_value=0,
                value=42,
                step=1,
                help="The same number always picks the same customers.",
            )
        if st.button("Send customers", type="primary", icon=":material/send:"):

            def _send():
                traffic = build_traffic(
                    load_pool(DEFAULT_POOL_PATH), scenario, n_rows, np.random.default_rng(int(seed))
                )
                with httpx.Client(base_url=API_URL, timeout=10.0) as client:
                    return replay(traffic, scenario, client, rate=200.0)

            summary = _run_action(_send, f"Sending {n_rows} customers...", "Sending failed.")
            if summary is not None and summary.failed:
                st.warning(f"{summary.sent} customers sent, {summary.failed} failed.")
            elif summary is not None:
                st.success(f"{summary.sent} customers sent. Continue with step 2.")


def _reveal_outcomes_step(engine) -> None:
    with st.container(border=True):
        _section(
            "Step 2. Reveal real outcomes",
            "In real life you learn weeks later who left. This skips the wait and attaches the "
            "true outcome to every customer sent in step 1.",
        )
        if st.button("Reveal outcomes", icon=":material/fact_check:"):

            def _deliver():
                with engine.begin() as connection:
                    return deliver_labels(
                        connection,
                        pending_labels_path=DEFAULT_PENDING_LABELS_PATH,
                        min_age_minutes=0,
                    )

            result = _run_action(_deliver, "Attaching outcomes...", "Outcomes were not attached.")
            if result is not None and result.delivered:
                st.success(f"{result.delivered} outcomes revealed. Continue with step 3.")
            elif result is not None:
                st.info("Nothing new to reveal. Send customers in step 1 first.")


def _health_check_step(engine, settings: Settings) -> None:
    with st.container(border=True):
        _section(
            "Step 3. Check the model's health",
            f"Compares the latest {settings.monitor_window_size:,} customers with the ones the "
            f"model learned from. Needs at least {settings.monitor_min_rows:,} customers, and "
            f"{settings.min_labels:,} known outcomes to measure accuracy. This also runs "
            f"automatically every {settings.monitor_interval_seconds // 60} minutes.",
        )
        if st.button("Run health check", icon=":material/monitor_heart:"):

            def _check():
                config = MonitorConfig(
                    window_size=settings.monitor_window_size,
                    min_rows=settings.monitor_min_rows,
                    drift_share_threshold=settings.drift_share_threshold,
                    min_labels=settings.min_labels,
                    reference_path=DEFAULT_REFERENCE_PATH,
                    reports_dir=PROJECT_ROOT / "reports" / "monitoring",
                )
                predictor = _active_model_predictor(ARTIFACTS_DIR, Path(settings.model_dir).name)
                return run_once(engine, config, predictor)

            outcome = _run_action(_check, "Checking...", "The health check did not work.")
            if outcome is not None and outcome.status == "failed":
                st.error(f"The health check failed: {outcome.error}")
            elif outcome is not None and outcome.status == "insufficient_data":
                st.warning("Not enough customers yet. Send more in step 1.")
            elif outcome is not None:
                st.success("Health check finished. See the result below.")


def _latest_check(engine, settings: Settings) -> None:
    _section("Latest result", "What the most recent health check found.")
    latest = fetch_latest_monitoring(engine)
    left, right = st.columns(2)
    with left:
        _status_card("Has the data changed?", describe_drift(latest))
    with right:
        _status_card(
            "Is the model still accurate?",
            describe_performance(latest, settings.min_labels, settings.gate_recall_floor),
        )
    features = (latest or {}).get("summary", {}).get("features") or {}
    if features:
        with st.expander("Which customer details changed?", icon=":material/bar_chart:"):
            st.caption(
                "0 means identical to the training customers. Higher means more different. "
                f"The check reports a change when at least {settings.drift_share_threshold:.0%} "
                f"of the details changed; here it is {latest['drift_share']:.0%}."
            )
            rows = [
                {
                    "detail": friendly_feature(name),
                    "score": entry["score"],
                    "limit": entry["threshold"],
                    "changed": "Changed" if entry["drifted"] else "Similar",
                }
                for name, entry in features.items()
            ]
            _table(
                pd.DataFrame(rows).sort_values("score", ascending=False),
                {
                    "detail": "Customer detail",
                    "changed": "Result",
                    "score": st.column_config.NumberColumn("Difference", format="%.3f"),
                    "limit": st.column_config.NumberColumn("Limit", format="%.2f"),
                },
                "No details were compared.",
            )
    report = (latest or {}).get("report_uri")
    if report and (PROJECT_ROOT / report).is_file():
        with st.expander("Full comparison report (detailed charts)", icon=":material/article:"):
            if st.toggle("Load the report", help="It is large, so it only loads on request."):
                html = (PROJECT_ROOT / report).read_text(encoding="utf-8")
                components.html(html, height=700, scrolling=True)
    with st.expander("Previous health checks", icon=":material/history:"):
        _monitoring_history(engine)
    with st.expander("Raw measurements (technical)", icon=":material/code:"):
        st.caption("The live numbers Prometheus collects from the API and the automatic monitor.")
        for column, (name, url) in zip(
            st.columns(2),
            [("API", f"{API_URL}/metrics"), ("Monitor", MONITOR_METRICS_URL)],
            strict=True,
        ):
            with column:
                _raw_metrics(name, url)


def _monitoring_history(engine) -> None:
    runs = fetch_monitoring_runs(engine, limit=10)
    if not runs.empty:
        runs["change"] = [
            "Not measured" if pd.isna(value) else ("Changed" if value else "Stable")
            for value in runs["drift_detected"]
        ]
        runs["status"] = runs["status"].map(
            {"ok": "Completed", "insufficient_data": "Not enough data", "failed": "Failed"}
        )
    _table(
        runs,
        {
            "started_at": _time(),
            "status": "Check",
            "change": "Customer data",
            "sample_count": "Customers compared",
            "labeled_count": "Known outcomes",
        },
        "No health check has run yet.",
    )


def _raw_metrics(name: str, url: str) -> None:
    try:
        metrics = fetch_prometheus_metrics(url)
    except Exception as exc:  # a missing metrics page must not hide the rest of the page
        st.warning(f"{name}: not available ({type(exc).__name__}).")
        return
    st.markdown(f"**{name}**")
    st.json({k: v if math.isfinite(v) else "not measured" for k, v in metrics.items()})


def improve_page() -> None:
    engine, settings = _get_engine(), Settings()
    _intro(
        "Improve the model",
        "Train a candidate on recent customers and let it compete with the live model.",
        "Press **Train a candidate**. To see the safety rules at work, press **Test a bad model**: "
        "it should be refused.",
        "A candidate goes live only if it passes **all seven checks**. If one fails, or there is "
        "not enough evidence, the live model stays.",
    )

    with st.container(border=True):
        _section(
            "Train a candidate",
            f"Needs at least {settings.min_new_labels:,} new customers with a known outcome "
            f"({settings.min_per_class} who left and {settings.min_per_class} who stayed). After "
            f"a run, there is a {settings.cooldown_hours}-hour waiting period.",
        )
        st.markdown(":material/info: If the candidate wins, it **replaces the live model**.")
        if st.button("Train a candidate", type="primary", icon=":material/model_training:"):

            def _retrain():
                config = RunRetrainingConfig(
                    artifacts_dir=ARTIFACTS_DIR,
                    snapshot_root=PROJECT_ROOT / "data" / "processed" / "snapshots",
                    base_train_path=DEFAULT_REFERENCE_PATH,
                )
                return run_retraining(
                    "manual_demo_ui", settings=settings, engine=engine, config=config
                )

            result = _run_action(
                _retrain,
                "Training and checking the candidate. This can take a few minutes...",
                "Retraining stopped with an error.",
            )
            if result is not None:
                _retraining_result(result)

    with st.container(border=True):
        _section(
            "Test a bad model",
            "Builds a useless model that says every customer will stay, then runs the same checks "
            "on it. This is only a test: it can never go live.",
        )
        if st.button("Test a bad model", icon=":material/shield:"):

            def _bad_candidate():
                with tempfile.TemporaryDirectory() as folder:
                    return simulate_bad_candidate_gate_check(engine, settings, Path(folder))

            outcome = _run_action(_bad_candidate, "Testing...", "The test did not work.")
            if outcome is not None and not outcome["executed"]:
                st.warning(
                    "Not enough customers with a known outcome yet. Do steps 1 and 2 on "
                    "**Simulate and check** first."
                )
                with st.expander("Technical details"):
                    st.write(outcome["reason"])
            elif outcome is not None:
                if outcome["approved"]:
                    st.error("The bad model passed every check. The safety rules need a review.")
                else:
                    st.success("The bad model was refused, as it should be. Nothing changed.")
                _gate_table(outcome["gates"])

    with st.container(border=True):
        _section(
            "Go back to the previous model",
            "Use this if a newly promoted model misbehaves. It restores the last one that worked.",
        )
        confirmed = st.checkbox("Yes, replace the live model with the previous one")
        if st.button("Go back", icon=":material/undo:", disabled=not confirmed):
            restored = _run_action(
                lambda: rollback("Manual rollback from Streamlit Demo UI"),
                "Restoring...",
                "Nothing was restored. This is normal if no model has been promoted yet.",
            )
            if restored is not None:
                st.success(f"Version {restored} is live again.")

    _section("The seven checks", "Every candidate must pass all of them.")
    _table(
        pd.DataFrame([{"check": name, "question": text} for name, text in GATES.values()]),
        {"check": "Check", "question": "Question it answers"},
        "",
    )
    _improve_history(engine)


def _retraining_result(result) -> None:
    if result.skipped:
        st.info(
            "Skipped: a recent run means the waiting period is still active. "
            f"Version {result.active_champion} stays live."
        )
        return
    message = f"**{friendly_state(result.final_state)}.** Live model: {result.active_champion}."
    if result.final_state == "SUCCEEDED":
        st.success(message)
    else:
        st.warning(message)
    if result.gates:
        _gate_table(list(result.gates))


def _improve_history(engine) -> None:
    retraining, promotions, alerts = fetch_retraining_and_promotions(engine, limit=10)
    _section("History", "The ten most recent entries of each kind.")
    attempts_tab, decisions_tab, alerts_tab = st.tabs(
        ["Retraining attempts", "Promotion decisions", "Alerts"]
    )
    with attempts_tab:
        st.caption("Each time retraining was started, and how it ended.")
        if not retraining.empty:
            retraining["state"] = retraining["state"].map(friendly_state)
            retraining["trigger_source"] = retraining["trigger_source"].str.replace("_", " ")
        _table(
            retraining,
            {
                "started_at": _time(),
                "state": "Result",
                "trigger_source": "Started by",
                "candidate_version": "Candidate",
                "failure_reason": "Error",
            },
            "No retraining attempt yet.",
        )
    with decisions_tab:
        st.caption("Each time a candidate was accepted, refused, or rolled back.")
        if not promotions.empty:
            promotions["decision"] = promotions["decision"].map(friendly_state)
        _table(
            promotions,
            {
                "created_at": _time(),
                "decision": "Decision",
                "candidate_version": "Candidate",
                "champion_before": "Live model before",
            },
            "No promotion decision yet. One appears after a candidate has been trained.",
        )
        if not promotions.empty and promotions.iloc[0]["gate_results"]:
            with st.expander("Check results of the latest decision (technical)"):
                st.json(promotions.iloc[0]["gate_results"])
    with alerts_tab:
        st.caption(
            "Warnings from the monitoring tools. An alert can start a retraining flow in Prefect, "
            "but never puts a model live by itself."
        )
        if not alerts.empty:
            alerts["alertname"] = alerts["alertname"].map(friendly_feature)
        _table(
            alerts,
            {
                "received_at": _time(),
                "alertname": "Alert",
                "severity": "Severity",
                "status": "State",
                "delivery_status": "Retraining flow",
                "flow_run_id": "Prefect run ID",
            },
            "No alert has been received.",
        )


def models_page() -> None:
    _intro(
        "Model versions",
        "The record of every model ever trained, so any result can be traced and repeated.",
        "Look up which version is live and how the others scored. Optionally rebuild the original "
        "model from scratch.",
        "Higher scores are better (maximum 1). Only compare models tested on the same customers: "
        "that is what the checks on **Improve the model** do.",
    )
    _section("All versions", "Kept in MLflow, the model registry. Refused candidates stay listed.")
    try:
        overview = fetch_mlflow_overview()
    except Exception as exc:  # MLflow being down must not hide the rebuild section
        st.error(f"The model registry is not answering ({type(exc).__name__}).")
        overview = None
    if overview is not None:
        versions, runs = overview["versions"], overview["runs"]
        if not versions.empty:
            versions["live"] = versions["is_champion"].map({True: "🟢 Live", False: "Not live"})
            versions["decision"] = versions["decision"].map(friendly_state)
        _table(
            versions,
            {
                "version": "Version",
                "live": "Status",
                "decision": "Decision",
                "trigger_source": "Started by",
            },
            "No model has been registered yet.",
        )
        if not runs.empty:
            runs["decision"] = runs["decision"].map(friendly_state)
        _section("Training runs", "The scores each model got on its own test customers.")
        score = {
            name: st.column_config.NumberColumn(label, format="%.3f", help=text)
            for name, label, text in [
                ("f1", "F1 score", GLOSSARY["F1 score"]),
                ("recall", "Recall", GLOSSARY["Recall"]),
                ("roc_auc", "ROC AUC", "How well it ranks leavers above stayers. 0.5 is chance."),
            ]
        }
        _table(
            runs,
            {"run_name": "Run", "decision": "Decision", **score},
            "No training run has been recorded yet.",
        )

    _section(
        "Rebuild the original model",
        "Repeats the first training from the raw data to show the result can be reproduced. It "
        "does **not** change the live model.",
    )
    params_path = PROJECT_ROOT / "params.yaml"
    if not params_path.is_file():
        st.info("The pipeline settings file (params.yaml) is missing.")
        return
    params = load_params(params_path)
    if st.button("Rebuild it", icon=":material/replay:"):

        def _pipeline():
            run_prepare(params)
            run_train(params)
            return run_evaluate(params)

        if _run_action(_pipeline, "Prepare, train, evaluate...", "The rebuild failed.") is not None:
            st.success("Rebuild finished. The scores are below.")
    metrics_path = PROJECT_ROOT / params["evaluate"]["metrics_path"]
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        shown = [("F1 score", "f1"), ("Recall", "recall"), ("Precision", "precision")]
        for column, (label, key) in zip(st.columns(3), shown, strict=True):
            value = metrics.get(key)
            text = f"{value:.3f}" if isinstance(value, (int, float)) else "Not measured"
            column.metric(label, text, help=GLOSSARY[label])
        with st.expander("All scores (technical)"):
            st.json(metrics)
    else:
        st.caption("No rebuild has been run yet, so there are no scores to show.")
    with st.expander("Pipeline settings (technical)"):
        st.code(params_path.read_text(encoding="utf-8"), language="yaml")


def results_page() -> None:
    _intro(
        "Experiment results",
        "Seven planned experiments test whether the system notices problems and refuses bad "
        "models. Every run is saved as a file and in MLflow.",
        "Run experiments from a terminal (see below), then press **Update the report**.",
        "**Not measured** means there was no evidence. It never means zero, and never means it "
        "passed.",
    )
    _section("The seven experiments", "What each one checks.")
    _table(
        pd.DataFrame(
            [
                {"code": code, "name": name, "checks": text}
                for code, (name, text) in EXPERIMENTS.items()
            ]
        ),
        {"code": "Code", "name": "Experiment", "checks": "What it checks"},
        "",
    )
    with st.expander("How to run them", icon=":material/terminal:"):
        st.code(
            "docker compose exec -e COOLDOWN_HOURS=0 -e EXPERIMENT_API_URL=http://api:8000 \\\n"
            "    demo-ui python scripts/docker_entrypoint.py \\\n"
            "    scripts/run_experiment.py --experiment all --seed 42 --repetitions 3",
            language="bash",
        )
        st.caption(
            "Each run sends simulated customers to the live system, so it changes the database, "
            "and it may retrain and promote a model if all seven checks pass. "
            "COOLDOWN_HOURS=0 turns the 24-hour retraining cooldown off for this command only, "
            "so the retraining experiments can run back to back; each result records it."
        )
    _experiment_runs()

    _section("Written report", "A summary of every saved run, with charts.")
    if st.button("Update the report", icon=":material/refresh:"):
        if _run_action(generate_report, "Writing the report...", "The update failed.") is not None:
            st.success("The report and its charts are up to date.")
    report = PROJECT_ROOT / "docs" / "experiment-results.md"
    if report.is_file():
        with st.expander("Read the report", icon=":material/article:"):
            st.markdown(report.read_text(encoding="utf-8"))
    figures = [PROJECT_ROOT / "docs" / "figures" / name for name in FIGURE_FILES]
    available = [path for path in figures if path.is_file()]
    if available:
        with st.expander("Charts", icon=":material/bar_chart:"):
            columns = st.columns(2)
            for index, path in enumerate(available):
                caption = path.stem.replace("-", " ").capitalize()
                columns[index % 2].image(str(path), caption=caption)


def _experiment_runs() -> None:
    _section(
        "Every run",
        f"Read from the MLflow experiment '{EXPERIMENT_NAME}', newest first. Open MLflow from "
        "the side menu for all measurements and the full result file of each run.",
    )
    try:
        runs = fetch_experiment_runs()
    except Exception as exc:  # MLflow being down must not hide the written report
        st.error(f"MLflow is not answering ({type(exc).__name__}).")
        return
    saved = len(list((PROJECT_ROOT / "docs" / "results").glob("*.json")))
    if saved > len(runs):
        st.info(f"{saved - len(runs)} saved result files are not in MLflow yet.")
        if st.button("Copy them to MLflow", icon=":material/cloud_upload:"):
            if _run_action(log_saved_results, "Copying...", "Copying failed.") is not None:
                st.rerun()
    if runs.empty:
        st.info("No experiment has been run yet.", icon=":material/science:")
        return
    totals = runs.groupby("experiment").size()
    for column, code in zip(st.columns(len(EXPERIMENTS)), EXPERIMENTS, strict=True):
        column.metric(code, int(totals.get(code, 0)), help=f"Runs of: {EXPERIMENTS[code][0]}")
    runs["experiment"] = runs["experiment"].map(
        lambda code: f"{code}. {EXPERIMENTS.get(code, (code,))[0]}"
    )
    runs["final_decision"] = runs["final_decision"].str.replace("_", " ").str.capitalize()
    runs["drift_detected"] = runs["drift_detected"].map({1.0: "Yes", 0.0: "No"})
    runs = runs.fillna({"drift_detected": "Not measured"})
    score = {"format": "%.3f", "help": GLOSSARY["F1 score"]}
    _table(
        runs,
        {
            "started_at": _time(),
            "experiment": "Experiment",
            "seed": "Seed",
            "status": "Run",
            "final_decision": "Outcome",
            "drift_detected": "Data change found",
            "f1_before": st.column_config.NumberColumn("F1 before", **score),
            "f1_during": st.column_config.NumberColumn("F1 during", **score),
            "seconds_to_detect": st.column_config.NumberColumn("Seconds to detect", format="%.0f"),
            "retraining_attempts": st.column_config.NumberColumn("Retrainings", format="%d"),
        },
        "No experiment has been run yet.",
    )


# --- App shell --------------------------------------------------------------------------------


def _services_panel() -> None:
    rows = _service_rows()
    running = sum(1 for _, _, healthy, _ in rows if healthy)
    all_running = running == len(rows)
    with st.sidebar.expander(
        f"Services: {running} of {len(rows)} running",
        expanded=not all_running,
        icon=":material/check_circle:" if all_running else ":material/error:",
    ):
        st.caption("The tools behind this demo. Click a name to open it.")
        for name, url, healthy, detail in rows:
            mark = "🟢" if healthy else "🔴"
            problem = "" if healthy else f" (not answering: {detail})"
            st.markdown(f"{mark} [{name}]({url})  \n{SERVICE_PURPOSES.get(name, '')}{problem}")
        if st.button("Check again"):
            _service_rows.clear()
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Self-Maintaining Churn Model", page_icon=":material/autorenew:", layout="wide"
    )
    definitions = [
        ("overview", overview_page, "Overview", ":material/home:"),
        ("predict", predict_page, "Make a prediction", ":material/person_search:"),
        ("simulate", simulate_page, "Simulate and check", ":material/monitor_heart:"),
        ("improve", improve_page, "Improve the model", ":material/model_training:"),
        ("models", models_page, "Model versions", ":material/inventory_2:"),
        ("results", results_page, "Experiment results", ":material/lab_profile:"),
    ]
    for key, function, title, icon in definitions:
        PAGES[key] = st.Page(
            function, title=title, icon=icon, url_path=key, default=key == "overview"
        )
    page = st.navigation(list(PAGES.values()))
    _services_panel()
    try:
        page.run()
    except SQLAlchemyError as exc:
        st.error(
            "The database is not answering, so this page cannot be shown. Start the stack, then "
            f"reload.\n\n`{type(exc).__name__}`",
            icon=":material/error:",
        )


if __name__ == "__main__":
    main()
