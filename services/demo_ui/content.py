"""Plain-language wording for the demo UI (no Streamlit import, so it is easy to test).

The ``describe_*`` functions turn stored results into one headline and one explanation. They
never present missing evidence as good news: not measured is always reported as "unknown".
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

Level = Literal["good", "attention", "problem", "unknown"]

# The same floor as the PerformanceDegradation alert in monitoring/alert_rules.yml.
F1_FLOOR = 0.60


@dataclass(frozen=True)
class Status:
    """One status card: how it looks, what it says, and why."""

    level: Level
    headline: str
    detail: str


@dataclass(frozen=True)
class NextStep:
    """The most useful thing to do now, and the page where it is done."""

    message: str
    page: str
    link_label: str


SCENARIOS: dict[str, tuple[str, str]] = {
    "baseline": (
        "Normal customers",
        "Customers like the ones the model learned from. Expect no data change.",
    ),
    "feature_drift": (
        "Customer data changes",
        "Monthly charges rise by 30% and more customers pay month to month. "
        "Expect a data change to be detected.",
    ),
    "concept_drift": (
        "Customer behaviour changes",
        "The data looks the same, but some customers now leave or stay for different reasons. "
        "Only real outcomes (step 2) can reveal this.",
    ),
    "prevalence_shift": (
        "More customers leave",
        "About 45% of the customers sent are leavers, well above the usual share.",
    ),
}

EXPERIMENTS: dict[str, tuple[str, str]] = {
    "A": ("Baseline stability", "Normal customers. A healthy system raises no data-change alarm."),
    "B": (
        "Customer data changes",
        "The data shifts but outcomes do not. The change is reported, and retraining starts only "
        "if accuracy really drops.",
    ),
    "C": (
        "Customer behaviour changes",
        "Customers leave for new reasons. Retraining is tried only when measured accuracy falls.",
    ),
    "D": (
        "Retraining and recovery",
        "A normal retraining run: does a better model go live, and how fast is it serving?",
    ),
    "E": (
        "Bad model is refused",
        "A model that says every customer stays must fail the quality checks.",
    ),
    "F": (
        "Failures are safe",
        "A training crash, registry outage, broken model file and bad data must each fail "
        "safely, keeping the live model.",
    ),
    "G": (
        "API incident",
        "Invalid requests: errors must be counted and alerted without touching the model.",
    ),
}

GATES: dict[str, tuple[str, str]] = {
    "data_validity": ("Clean data", "Is the training data complete and valid?"),
    "minimum_data": ("Enough data", "Are there enough new customers with a known outcome?"),
    "primary_metric": ("Better than today", "Does it beat the live model on the same customers?"),
    "safety_recall": ("Catches leavers", "Does it find a large enough share of real leavers?"),
    "segment_check": ("Fair to every group", "Does it hold up for every contract type?"),
    "artifact_smoke_test": ("Loads and runs", "Does the saved model load and give predictions?"),
    "reproducibility_metadata": ("Traceable", "Do we know exactly how it was made?"),
}

RUN_STATES: dict[str, str] = {
    "SUCCEEDED": "New model promoted",
    "REJECTED_DATA": "Stopped: not enough valid data",
    "REJECTED_QUALITY": "Rejected: failed a quality check",
    "REJECTED_ARTIFACT": "Rejected: model file problem",
    "FAILED_TRAINING": "Failed during training",
    "ROLLBACK": "Rolled back to the previous model",
    "COOLDOWN_BLOCKED": "Skipped: waiting period still active",
    "IDLE": "Not started",
}

GLOSSARY: dict[str, str] = {
    "Churn": "A customer leaving the company. The model estimates how likely this is.",
    "Live model (champion)": "The model answering predictions right now.",
    "Candidate (challenger)": "A newly trained model that wants to replace the live one.",
    "Real outcome (label)": "What the customer actually did. It is only known later.",
    "Data change (drift)": (
        "Recent customers look different from the ones the model learned from. "
        "This is a warning, not proof that the model got worse."
    ),
    "F1 score": "One number from 0 to 1 that balances catching leavers and avoiding false alarms.",
    "Recall": "Of the customers who really left, the share the model caught.",
    "Precision": "Of the customers the model flagged, the share who really left.",
    "Quality checks (gates)": "Rules a candidate must pass, all of them, before it goes live.",
    "Rollback": "Going back to the previous model that worked.",
}


def friendly_feature(name: str) -> str:
    """Turn ``MonthlyCharges`` into ``Monthly charges``."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).split()
    if not words:
        return name
    rest = [word if word.isupper() else word.lower() for word in words[1:]]
    return " ".join([words[0][:1].upper() + words[0][1:], *rest])


def friendly_state(state: str | None) -> str:
    """Translate a stored retraining state; unknown states are shown readably, not hidden."""
    if not state:
        return "Unknown"
    return RUN_STATES.get(state.upper(), state.replace("_", " ").capitalize())


def friendly_gate(name: str) -> tuple[str, str]:
    """Return (short name, the question the gate answers)."""
    return GATES.get(name, (name.replace("_", " ").capitalize(), ""))


def drifted_features(latest: Mapping[str, Any]) -> list[str]:
    """Names of the features that changed in a monitoring run, strongest first."""
    features = (latest.get("summary") or {}).get("features") or {}
    changed = [(entry["score"], name) for name, entry in features.items() if entry["drifted"]]
    return [friendly_feature(name) for _, name in sorted(changed, reverse=True)]


def describe_drift(latest: Mapping[str, Any] | None) -> Status:
    """Explain the data-change result of the latest health check."""
    if latest is None:
        return Status("unknown", "Not checked yet", "No health check has run so far.")
    if latest["status"] == "failed":
        return Status("problem", "Check failed", latest.get("error") or "No error was recorded.")
    if latest["drift_detected"] is None:
        return Status(
            "unknown",
            "Not enough customers",
            f"Only {latest['sample_count']} recent customers were available to compare.",
        )
    if latest["drift_detected"]:
        names = drifted_features(latest)
        changed = ", ".join(names) if names else "Some customer details"
        return Status(
            "attention",
            "Change detected",
            f"Changed: {changed}. This alone does not mean the model is worse.",
        )
    return Status("good", "Stable", "Recent customers look like the ones the model learned from.")


def _performance(latest: Mapping[str, Any] | None) -> dict[str, Any]:
    """The accuracy block of a health check, or {} when accuracy was not measured."""
    performance = ((latest or {}).get("summary") or {}).get("performance") or {}
    return performance if performance.get("status") == "ok" and performance.get("f1") else {}


def describe_performance(
    latest: Mapping[str, Any] | None, min_labels: int, recall_floor: float
) -> Status:
    """Rate measured accuracy against the system's own limits, or say it is unknown."""
    if latest is None:
        return Status("unknown", "Unknown", "No health check has run so far.")
    performance = _performance(latest)
    if not performance:
        known = latest.get("labeled_count") or 0
        return Status(
            "unknown",
            "Unknown",
            f"{known} real outcomes known in the last check; at least {min_labels} are needed.",
        )
    f1, recall = performance["f1"], performance.get("recall")
    evidence = f"Measured on {performance['sample_count']} customers with a known outcome."
    if recall is not None:
        evidence += f" It caught {recall:.0%} of real leavers (target: {recall_floor:.0%})."
    if f1 < F1_FLOOR:
        return Status(
            "problem",
            f"F1 {f1:.2f}: too low",
            f"Below the {F1_FLOOR:.2f} minimum, which raises an alert. {evidence}",
        )
    if recall is not None and recall < recall_floor:
        return Status("attention", f"F1 {f1:.2f}", f"Misses too many leavers. {evidence}")
    return Status("good", f"F1 {f1:.2f}", f"At or above the {F1_FLOOR:.2f} minimum. {evidence}")


def describe_model(info: Mapping[str, Any] | None) -> Status:
    """Explain which model is answering predictions."""
    if not info or "version" not in info:
        return Status("problem", "Not available", "The prediction service did not answer.")
    if info.get("source") == "local_fallback":
        return Status(
            "attention",
            f"Version {info['version']} (backup)",
            "The model registry is unreachable, so the saved backup copy is used.",
        )
    return Status(
        "good",
        f"Version {info['version']}",
        f"Flags a customer when the risk of leaving reaches {float(info['threshold']):.0%}.",
    )


def describe_retraining(state: str | None) -> Status:
    """Explain the latest retraining attempt."""
    if not state:
        return Status("unknown", "Never run", "No new model has been trained yet.")
    key = state.upper()
    headline = friendly_state(state)
    if key == "SUCCEEDED":
        return Status("good", headline, "The candidate passed every quality check.")
    if key in {"FAILED_TRAINING", "FAILED"}:
        return Status("problem", headline, "The live model was kept.")
    if key == "COOLDOWN_BLOCKED":
        return Status("good", headline, "Limits how often retraining can run. Nothing is wrong.")
    if key.startswith("REJECTED") or key == "ROLLBACK":
        return Status("attention", headline, "The safety rules kept a working model live.")
    return Status("unknown", headline, "No final result has been recorded for this attempt.")


def suggest_next_step(
    latest: Mapping[str, Any] | None, counts: Mapping[str, int], min_labels: int
) -> NextStep:
    """Pick the most useful next action from the same evidence the status cards show."""
    if counts.get("prediction_events", 0) == 0:
        return NextStep(
            "There are no predictions yet. Send some example customers.",
            "simulate",
            "Go to step 1: Send customers",
        )
    if latest is None or latest["status"] != "ok":
        return NextStep(
            "The last health check gave no usable result. Run a new one.",
            "simulate",
            "Go to step 3: Check the model's health",
        )
    performance = _performance(latest)
    if not performance and counts.get("outcome_labels", 0) == 0:
        return NextStep(
            "No real outcomes are known yet, so accuracy cannot be measured.",
            "simulate",
            "Go to step 2: Reveal real outcomes",
        )
    if not performance:
        return NextStep(
            f"The last check had fewer than {min_labels} real outcomes. Reveal more outcomes, "
            "then check again.",
            "simulate",
            "Go to Simulate and check",
        )
    if performance["f1"] < F1_FLOOR:
        return NextStep(
            f"Accuracy is below the {F1_FLOOR:.2f} minimum. Train a candidate on the newer "
            "customers; it goes live only if it does better.",
            "improve",
            "Go to Improve the model",
        )
    if latest["drift_detected"]:
        return NextStep(
            "Customer data changed, but accuracy is still above the minimum, so no retraining "
            "is needed. Keep revealing outcomes and checking.",
            "simulate",
            "Go to Simulate and check",
        )
    return NextStep(
        "Everything looks stable. Simulate a change to see how the system reacts.",
        "simulate",
        "Go to Simulate and check",
    )
