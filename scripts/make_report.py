"""Build a Markdown experiment report and plots from docs/results JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "docs" / "results"
REPORT_PATH = ROOT / "docs" / "experiment-results.md"
FIGURES_DIR = ROOT / "docs" / "figures"
SCENARIOS = {
    "A": "Baseline stability",
    "B": "Feature drift only",
    "C": "Concept drift and degradation",
    "D": "Retraining and recovery",
    "E": "Bad-candidate rejection",
    "F": "Failure injection",
    "G": "Operational incident",
}
SCENARIO_CODES = tuple(SCENARIOS)
FIGURE_FILES = (
    "f1-by-scenario.png",
    "timings-by-scenario.png",
    "coverage-and-latency.png",
    "safety-rates.png",
)


class ReportGenerationError(Exception):
    """An input or output error prevented a trustworthy report."""


@dataclass(frozen=True)
class Result:
    path: Path
    data: dict[str, Any]
    sha256: str


def _read_results(directory: Path) -> list[Result]:
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise ReportGenerationError(f"Results path is not a directory: {directory}")

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON number {value}")

    results = []
    for path in sorted(directory.glob("*.json")):
        try:
            raw = path.read_bytes()
            data = json.loads(raw, parse_constant=reject_constant)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            where = (
                f"line {exc.lineno}, column {exc.colno}"
                if isinstance(exc, json.JSONDecodeError)
                else str(exc)
            )
            raise ReportGenerationError(f"Cannot read {path.name}: {where}") from exc
        if not isinstance(data, dict):
            raise ReportGenerationError(f"Result root must be an object: {path.name}")
        experiment = data.get("experiment")
        if not isinstance(experiment, str) or experiment not in SCENARIOS:
            raise ReportGenerationError(f"Unknown experiment in {path.name}: {experiment!r}")
        results.append(Result(path, data, hashlib.sha256(raw).hexdigest()))
    return results


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _get(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _fmt(value: Any, digits: int = 3) -> str:
    number = _number(value)
    return f"{number:.{digits}f}" if number is not None else "not measured"


def _percent(value: Any) -> str:
    number = _number(value)
    return f"{number:.1%}" if number is not None else "not measured"


def _elapsed(value: Any) -> str:
    number = _number(value)
    return f"{number:.2f} s" if number is not None else "not measured"


def _latency(value: Any) -> str:
    number = _number(value)
    return f"{number:.2f} ms" if number is not None else "not measured"


def _f1_cell(value: Any, count: Any) -> str:
    f1 = _number(value)
    sample_count = _count(count)
    if f1 is None:
        return f"not measured (n={sample_count})" if sample_count is not None else "not measured"
    suffix = f"n={sample_count}" if sample_count is not None else "n=not measured"
    return f"{f1:.3f} ({suffix})"


def _metrics_cell(metrics: Any, count: Any) -> str:
    if not isinstance(metrics, dict):
        return "not measured"
    labels = (("precision", "P"), ("recall", "R"), ("f1", "F1"), ("roc_auc", "ROC-AUC"))
    values = [
        f"{label} {_fmt(metrics[key])}"
        for key, label in labels
        if _number(metrics.get(key)) is not None
    ]
    sample_count = _count(count)
    if not values:
        return f"not measured (n={sample_count})" if sample_count is not None else "not measured"
    suffix = f"n={sample_count}" if sample_count is not None else "n=not measured"
    return ", ".join(values) + f"; {suffix}"


def _recovery_f1(record: dict[str, Any]) -> list[tuple[float, int | None]]:
    recoveries = record.get("recovery_performance")
    points = []
    if not isinstance(recoveries, list):
        return points
    for recovery in recoveries:
        if not isinstance(recovery, dict) or recovery.get("final_state") != "SUCCEEDED":
            continue
        version = recovery.get("candidate_version")
        rows = recovery.get("evaluation_rows")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if (
                isinstance(row, dict)
                and row.get("metric_name") == "f1"
                and (version is None or row.get("model_version") == version)
                and _number(row.get("value")) is not None
            ):
                points.append((_number(row["value"]), _count(row.get("sample_count"))))
                break
    return points


def _stage_f1(record: dict[str, Any], stage: str) -> list[tuple[float, int | None]]:
    if stage == "after":
        return _recovery_f1(record)
    value = _get(record, "performance", f"{stage}_shift", "f1")
    if _number(value) is None:
        return []
    count = _count(_get(record, "performance", "comparable_sample_count"))
    return [(_number(value), count)]


def _table(headers: tuple[str, ...], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines.extend(
        "| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", " ") for cell in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _run_rows(results: list[Result]) -> list[list[str]]:
    if not results:
        return [[f"{key}: {name}", *(["not measured"] * 5)] for key, name in SCENARIOS.items()]
    rows = []
    for result in results:
        data = result.data
        experiment = data["experiment"]
        drift = _get(data, "monitoring", "drift_detected")
        drift_text = (
            "Detected" if drift is True else "Not detected" if drift is False else "not measured"
        )
        before = _get(data, "champion_before", "served_version")
        after = _get(data, "champion_after", "served_version")
        outcome = (
            f"{data.get('status', 'not measured')}; champion {before} -> {after}"
            if before is not None and after is not None
            else f"{data.get('status', 'not measured')}; champion outcome not measured"
        )
        rows.append(
            [
                f"{experiment}: {SCENARIOS[experiment]}",
                str(data.get("run_id") or result.path.stem),
                drift_text,
                _metrics_cell(
                    _get(data, "performance", "during_shift"),
                    _get(data, "performance", "comparable_sample_count"),
                ),
                str(data.get("final_decision") or "not measured"),
                outcome,
            ]
        )
    return rows


def _baseline_rate(results: list[Result]) -> tuple[int, int, int]:
    alerts = monitored = measured_runs = 0
    for result in results:
        data = result.data
        if data["experiment"] != "A":
            continue
        n_alerts = _count(data.get("baseline_false_drift_alerts"))
        n_runs = _count(data.get("baseline_monitoring_runs"))
        if n_alerts is not None and n_runs is not None and n_alerts <= n_runs and n_runs:
            alerts += n_alerts
            monitored += n_runs
            measured_runs += 1
        elif isinstance(_get(data, "monitoring", "drift_detected"), bool):
            alerts += int(_get(data, "monitoring", "drift_detected"))
            monitored += 1
            measured_runs += 1
    return alerts, monitored, measured_runs


def _rejection_rate(results: list[Result]) -> tuple[float, int, int]:
    rejected = 0.0
    attempts_measured = measured_runs = 0
    for result in results:
        data = result.data
        if data["experiment"] != "E":
            continue
        before = attempts_measured
        found_attempt = False
        attempts = data.get("retraining_attempts")
        if isinstance(attempts, list):
            for attempt in attempts:
                if not isinstance(attempt, dict) or attempt.get("injection") != "bad_candidate":
                    continue
                found_attempt = True
                verified = attempt.get("failure_injection_verified")
                if isinstance(verified, bool) and not attempt.get("skipped", False):
                    attempts_measured += 1
                    rejected += int(verified)
        if not found_attempt:
            rate = _number(data.get("correct_rejection_rate"))
            if rate is not None and 0 <= rate <= 1:
                attempts_measured += 1
                rejected += rate
        if attempts_measured > before:
            measured_runs += 1
    return rejected, attempts_measured, measured_runs


def _promotion_errors(results: list[Result]) -> tuple[int | None, int, int]:
    measured = [
        _count(result.data.get("promotion_error_count"))
        for result in results
        if _count(result.data.get("promotion_error_count")) is not None
    ]
    return (
        (sum(measured), len(measured), len(results) - len(measured))
        if measured
        else (None, 0, len(results))
    )


def _summary_rate(numerator: float, denominator: int, runs: int, total_runs: int) -> str:
    if denominator == 0:
        return "not measured"
    missing = f"; {total_runs - runs} run(s) not measured" if runs < total_runs else ""
    return f"{numerator / denominator:.1%} ({numerator:g}/{denominator} attempts){missing}"


def _latencies(data: dict[str, Any]) -> tuple[Any, Any]:
    metrics = data.get("api_latency_ms")
    if isinstance(metrics, dict):
        return metrics.get("p50"), metrics.get("p95")
    incident = data.get("operational_incident")
    if isinstance(incident, dict):
        return incident.get("client_latency_ms_p50"), incident.get("client_latency_ms_p95")
    return None, None


def _failure_rates(data: dict[str, Any]) -> str:
    attempts = data.get("retraining_attempts")
    if not isinstance(attempts, list):
        return "not measured"
    groups: dict[str, list[int]] = {}
    for attempt in attempts:
        if not isinstance(attempt, dict) or attempt.get("skipped", False):
            continue
        state = attempt.get("final_state")
        reason = attempt.get("injection")
        if not reason:
            reason = (
                attempt.get("failure_reason") or "candidate run"
                if state == "FAILED_TRAINING"
                else "candidate run"
            )
        counts = groups.setdefault(str(reason), [0, 0])
        counts[0] += int(state == "FAILED_TRAINING")
        counts[1] += 1
    return (
        "; ".join(
            f"{reason}: {failed}/{total} ({failed / total:.1%})"
            for reason, (failed, total) in sorted(groups.items())
        )
        if groups
        else "not measured"
    )


def _operational_rows(results: list[Result]) -> list[list[str]]:
    if not results:
        return [[f"{key}: {name}", *(["not measured"] * 5)] for key, name in SCENARIOS.items()]
    rows = []
    for result in results:
        data = result.data
        p50, p95 = _latencies(data)
        rows.append(
            [
                f"{data['experiment']}: {SCENARIOS[data['experiment']]}",
                str(data.get("run_id") or result.path.stem),
                _percent(data.get("label_coverage")),
                _latency(p50),
                _latency(p95),
                _failure_rates(data),
            ]
        )
    return rows


def _timing_rows(results: list[Result]) -> list[list[str]]:
    if not results:
        return [[f"{key}: {name}", *(["not measured"] * 4)] for key, name in SCENARIOS.items()]
    return [
        [
            f"{result.data['experiment']}: {SCENARIOS[result.data['experiment']]}",
            str(result.data.get("run_id") or result.path.stem),
            _elapsed(result.data.get("time_to_detect_drift_seconds")),
            _elapsed(result.data.get("time_to_enough_labels_seconds")),
            _elapsed(result.data.get("time_to_serving_recovery_seconds")),
        ]
        for result in results
    ]


def _f1_rows(results: list[Result]) -> list[list[str]]:
    if not results:
        return [[f"{key}: {name}", *(["not measured"] * 3)] for key, name in SCENARIOS.items()]
    rows = []
    for result in results:
        data = result.data
        count = _get(data, "performance", "comparable_sample_count")
        after = "; ".join(_f1_cell(value, n) for value, n in _recovery_f1(data)) or "not measured"
        rows.append(
            [
                f"{data['experiment']}: {SCENARIOS[data['experiment']]}",
                str(data.get("run_id") or result.path.stem),
                _f1_cell(_get(data, "performance", "before_shift", "f1"), count),
                _f1_cell(_get(data, "performance", "during_shift", "f1"), count),
                after,
            ]
        )
    return rows


def _report(results: list[Result]) -> str:
    alerts, monitored, alert_runs = _baseline_rate(results)
    baseline_total = sum(result.data["experiment"] == "A" for result in results)
    rejection, trials, rejection_runs = _rejection_rate(results)
    bad_candidate_total = sum(result.data["experiment"] == "E" for result in results)
    errors, error_runs, error_missing = _promotion_errors(results)
    alert_text = _summary_rate(alerts, monitored, alert_runs, baseline_total)
    rejection_text = _summary_rate(rejection, trials, rejection_runs, bad_candidate_total)
    if errors is None:
        error_text = "not measured (expected 0)"
    else:
        warning = f"**WARNING: {errors} (expected 0)**" if errors else "0 (expected 0)"
        missing = f"; {error_missing} run(s) not measured" if error_missing else ""
        error_text = f"{warning}; measured in {error_runs}/{len(results)} run(s){missing}"

    sources = [[item.path.name, item.sha256] for item in results] or [
        ["No result JSON files found.", "not measured"]
    ]
    scenario_headers = (
        "Scenario",
        "Run ID",
        "Drift detection",
        "Labeled performance",
        "Decision",
        "Outcome",
    )
    operational_headers = (
        "Scenario",
        "Run ID",
        "Label coverage",
        "API p50",
        "API p95",
        "Retraining failure rate by reason",
    )
    timing_headers = (
        "Scenario",
        "Run ID",
        "Time to detect drift",
        "Time to enough labels / metrics",
        "Time to serving recovery",
    )
    f1_headers = (
        "Scenario",
        "Run ID",
        "Before-shift F1",
        "During-shift F1",
        "After-shift approved candidate F1",
    )
    lines = [
        "# Experiment results",
        "",
        "> **SYNTHETIC DATA WARNING:** Drift scenarios and delivered labels are synthetic. "
        "No real-business improvement is claimed.",
        "",
        f"Result JSON files read: {len(results)}. Only their measured values are reported. "
        "Missing values are `not measured`, never estimated.",
        "",
        "## Summary",
        "",
        _table(
            ("Measure", "Observed result"),
            [
                ["Baseline false-alert rate", alert_text],
                ["Bad-candidate rejection rate", rejection_text],
                ["Promotion error count", error_text],
            ],
        ),
        "",
        "Promotion errors are candidates promoted despite a failed required gate; expected count "
        "is zero. Missing evidence is not treated as zero.",
        "",
        "## Scenario results",
        "",
        _table(scenario_headers, _run_rows(results)),
        "",
        "## Coverage, latency, and retraining failures",
        "",
        _table(operational_headers, _operational_rows(results)),
        "",
        "Failure rates count `FAILED_TRAINING` runs over non-skipped attempts. Reason groups use "
        "the recorded injection mode or failure reason; no attempts is `not measured`.",
        "",
        "## Timing",
        "",
        _table(timing_headers, _timing_rows(results)),
        "",
        "Time to labeled metrics uses the recorded threshold of sufficient ground-truth labels. "
        "Labels are delivered immediately in this simulator; this is not a real-world delay "
        "estimate.",
        "",
        "## Labeled F1 and sample counts",
        "",
        _table(f1_headers, _f1_rows(results)),
        "",
        "Before/during values use comparable labeled samples. After-shift F1 is the approved "
        "candidate's recorded time-aware holdout score, not a new post-promotion sample. If no "
        "candidate was approved, after-shift F1 is `not measured`.",
        "",
        "## Figures",
        "",
        "![Labeled F1 by scenario](figures/f1-by-scenario.png)",
        "",
        "![Experiment timings](figures/timings-by-scenario.png)",
        "",
        "![Label coverage and API latency](figures/coverage-and-latency.png)",
        "",
        "![Safety rates](figures/safety-rates.png)",
        "",
        "## Input provenance",
        "",
        _table(("Input file", "SHA-256"), sources),
        "",
        "Regenerate with `python scripts/make_report.py` from the repository root.",
        "",
    ]
    return "\n".join(lines)


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as pyplot
    except ImportError as exc:
        raise ReportGenerationError(
            "Matplotlib is unavailable; install the pinned requirements.txt dependencies."
        ) from exc
    return pyplot


def _save(plt: Any, figure: Any, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
    try:
        figure.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
        os.replace(temporary, destination)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise ReportGenerationError(
            f"Cannot write figure {destination}: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        plt.close(figure)


def _plot_grouped(
    plt: Any,
    results: list[Result],
    series: list[tuple[str, Any]],
    destination: Path,
    title: str,
    ylabel: str,
    *,
    ylim: tuple[float, float] | None = None,
    show_sample_sizes: bool = False,
) -> None:
    figure, axis = plt.subplots(figsize=(11, 5))
    positions = list(range(len(SCENARIOS)))
    width = 0.8 / len(series)
    measured = False
    max_mean = 0.0
    for index, (label, extractor) in enumerate(series):
        labeled = False
        for x, experiment in enumerate(SCENARIOS):
            points = [
                (value, count)
                for result in results
                if result.data["experiment"] == experiment
                for value, count in extractor(result.data)
                if _number(value) is not None
            ]
            if not points:
                continue
            measured = True
            mean = fmean(value for value, _ in points)
            max_mean = max(max_mean, mean)
            bar_x = x + (index - (len(series) - 1) / 2) * width
            axis.bar(bar_x, mean, width, label=label if not labeled else None)
            labeled = True
            if show_sample_sizes:
                counts = [c for _, c in points if _count(c) is not None]
                bar_text = f"n={sum(counts)}" if len(counts) == len(points) else f"r={len(points)}"
            else:
                bar_text = f"n={len(points)}"
            axis.text(bar_x, mean, bar_text, ha="center", va="bottom", fontsize=8)
    if measured:
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
        if ylim is None:
            axis.set_ylim(0, max(max_mean * 1.15, 0.1))
    else:
        axis.text(
            0.5,
            0.5,
            f"{ylabel} not measured",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_yticks([])
    axis.set_xticks(positions, SCENARIO_CODES)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    if ylim:
        axis.set_ylim(*ylim)
    count_meaning = (
        "n is labeled sample count across measured runs"
        if show_sample_sizes
        else "n is measured run count"
    )
    figure.text(
        0.01,
        0.02,
        "A baseline; B feature drift; C concept drift; D recovery; E bad candidate; "
        f"F failures; G incident. Synthetic scenarios; {count_meaning}.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    _save(plt, figure, destination)


def _plot_operations(plt: Any, results: list[Result], destination: Path) -> None:
    figure, (coverage_axis, latency_axis) = plt.subplots(1, 2, figsize=(11, 5))
    positions = list(range(len(SCENARIOS)))
    coverage_means = []
    for experiment in SCENARIOS:
        values = [
            value
            for result in results
            if result.data["experiment"] == experiment
            if (value := _number(result.data.get("label_coverage"))) is not None
        ]
        coverage_means.append((fmean(values), len(values)) if values else None)
    if any(value is not None for value in coverage_means):
        for x, value in enumerate(coverage_means):
            if value is not None:
                mean, count = value
                coverage_axis.bar(x, mean, color="#4c78a8")
                coverage_axis.text(x, mean, f"n={count}", ha="center", va="bottom", fontsize=8)
        coverage_axis.set_ylim(0, 1.15)
        coverage_axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    else:
        coverage_axis.text(
            0.5,
            0.5,
            "Label coverage not measured",
            ha="center",
            va="center",
            transform=coverage_axis.transAxes,
        )
        coverage_axis.set_yticks([])
    coverage_axis.set_title("Label coverage")
    coverage_axis.set_ylabel("Labeled / eligible events")

    latency_measured = False
    max_latency = 0.0
    for field, label in (("p50", "p50"), ("p95", "p95")):
        positions_measured = []
        means = []
        for x, experiment in enumerate(SCENARIOS):
            values = []
            for result in results:
                if result.data["experiment"] != experiment:
                    continue
                p50, p95 = _latencies(result.data)
                value = _number(p50 if field == "p50" else p95)
                if value is not None:
                    values.append(value)
            if values:
                positions_measured.append(x)
                mean_latency = fmean(values)
                max_latency = max(max_latency, mean_latency)
                means.append(mean_latency)
        if positions_measured:
            latency_measured = True
            latency_axis.plot(positions_measured, means, marker="o", label=label)
    if latency_measured:
        latency_axis.set_ylim(0, max(max_latency * 1.15, 1.0))
        latency_axis.legend()
        latency_axis.grid(axis="y", alpha=0.25)
    else:
        latency_axis.text(
            0.5,
            0.5,
            "API latency not measured",
            ha="center",
            va="center",
            transform=latency_axis.transAxes,
        )
        latency_axis.set_yticks([])
    latency_axis.set_title("API latency")
    latency_axis.set_ylabel("Milliseconds")
    for axis in (coverage_axis, latency_axis):
        axis.set_xticks(positions, SCENARIO_CODES)
    figure.suptitle("Coverage and API latency (means of measured runs)")
    figure.text(
        0.01,
        0.02,
        "A baseline; B feature drift; C concept drift; D recovery; E bad candidate; "
        "F failures; G incident. Synthetic scenarios; missing values are not measured.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.92))
    _save(plt, figure, destination)


def _plot_safety(plt: Any, results: list[Result], destination: Path) -> None:
    figure, (rate_axis, error_axis) = plt.subplots(1, 2, figsize=(11, 5))
    alerts, monitored, _ = _baseline_rate(results)
    rejected, attempts, _ = _rejection_rate(results)
    rates = [
        ("Baseline false-alert", alerts / monitored if monitored else None),
        ("Bad-candidate rejection", rejected / attempts if attempts else None),
    ]
    observed = [(name, value) for name, value in rates if value is not None]
    if observed:
        names = [name for name, _ in observed]
        values = [value for _, value in observed]
        colors = ["#e45756" if name.startswith("Baseline") else "#54a24b" for name in names]
        bars = rate_axis.bar(names, values, color=colors)
        rate_axis.set_ylim(0, 1.15)
        rate_axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        rate_axis.tick_params(axis="x", labelrotation=15)
        for bar, value in zip(bars, values, strict=True):
            rate_axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.1%}",
                ha="center",
            )
    else:
        rate_axis.text(
            0.5,
            0.5,
            "Safety rates not measured",
            ha="center",
            va="center",
            transform=rate_axis.transAxes,
        )
        rate_axis.set_xticks([])
        rate_axis.set_yticks([])
    rate_axis.set_title("Measured rates")
    rate_axis.set_ylabel("Rate")

    errors_by_scenario: dict[str, list[int]] = {key: [] for key in SCENARIOS}
    for result in results:
        errors = _count(result.data.get("promotion_error_count"))
        if errors is not None:
            errors_by_scenario[result.data["experiment"]].append(errors)
    observed_errors = {key: sum(values) for key, values in errors_by_scenario.items() if values}
    if observed_errors:
        keys = list(observed_errors)
        bars = error_axis.bar(keys, [observed_errors[key] for key in keys], color="#e45756")
        error_axis.set_ylim(0, max(1, max(observed_errors.values())) * 1.15)
        for bar, key in zip(bars, keys, strict=True):
            error_axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(observed_errors[key]),
                ha="center",
                va="bottom",
            )
    else:
        error_axis.text(
            0.5,
            0.5,
            "Promotion errors not measured",
            ha="center",
            va="center",
            transform=error_axis.transAxes,
        )
        error_axis.set_xticks([])
        error_axis.set_yticks([])
    error_axis.set_title("Promotion errors (expected 0)")
    error_axis.set_ylabel("Count")
    figure.suptitle("Promotion safety (synthetic experiments)")
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    _save(plt, figure, destination)


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ReportGenerationError(f"Cannot write report {path}: {exc}") from exc


def generate_report(
    results_dir: Path = RESULTS_DIR,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[Path, list[Path]]:
    results = _read_results(Path(results_dir))
    pyplot = _pyplot()
    try:
        Path(figures_dir).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportGenerationError(
            f"Cannot create figures directory {figures_dir}: {exc}"
        ) from exc

    figure_paths = [Path(figures_dir) / name for name in FIGURE_FILES]
    actions = (
        lambda path: _plot_grouped(
            pyplot,
            results,
            [
                ("Before", lambda record: _stage_f1(record, "before")),
                ("During", lambda record: _stage_f1(record, "during")),
                ("Approved candidate", lambda record: _stage_f1(record, "after")),
            ],
            path,
            "Labeled F1 by scenario",
            "F1",
            ylim=(0, 1.15),
            show_sample_sizes=True,
        ),
        lambda path: _plot_grouped(
            pyplot,
            results,
            [
                (
                    label,
                    lambda record, key=key: (
                        [(value, None)] if (value := _number(record.get(key))) is not None else []
                    ),
                )
                for key, label in (
                    ("time_to_detect_drift_seconds", "Drift detection"),
                    ("time_to_enough_labels_seconds", "Enough labels"),
                    ("time_to_serving_recovery_seconds", "Serving recovery"),
                )
            ],
            path,
            "Measured experiment timing",
            "Elapsed seconds",
        ),
        lambda path: _plot_operations(pyplot, results, path),
        lambda path: _plot_safety(pyplot, results, path),
    )
    for action, path in zip(actions, figure_paths, strict=True):
        try:
            action(path)
        except ReportGenerationError:
            raise
        except Exception as exc:
            raise ReportGenerationError(
                f"Cannot generate figure {path}: {type(exc).__name__}: {exc}"
            ) from exc
    _write_text(Path(report_path), _report(results))
    return Path(report_path), figure_paths


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report, figures = generate_report(args.results_dir, args.report, args.figures_dir)
    except ReportGenerationError as exc:
        print(f"Report generation failed: {exc}", file=sys.stderr)
        return 1
    print("Report generated from available result JSON files.")
    print(f"Report: {report}")
    for figure in figures:
        print(f"Figure: {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
