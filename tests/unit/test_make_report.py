import json
from pathlib import Path

import pytest

from scripts.make_report import FIGURE_FILES, ReportGenerationError, generate_report, main


def _result(experiment: str = "A") -> dict:
    return {
        "run_id": "run-example",
        "experiment": experiment,
        "status": "completed",
        "final_decision": "BASELINE_STABLE",
        "monitoring": {"drift_detected": False},
        "performance": {
            "comparable_sample_count": 120,
            "before_shift": {"precision": 0.8, "recall": 0.7, "f1": 0.747, "roc_auc": 0.82},
            "during_shift": {"precision": 0.75, "recall": 0.65, "f1": 0.697, "roc_auc": 0.78},
        },
        "champion_before": {"served_version": "1"},
        "champion_after": {"served_version": "1"},
        "label_coverage": 0.9,
        "api_latency_ms": {"p50": 12.5, "p95": 30.0},
        "retraining_attempts": [],
        "retraining_failure_rate": None,
        "promotion_error_count": 0,
        "baseline_false_drift_alerts": 0,
        "baseline_monitoring_runs": 1,
        "baseline_false_drift_alert_rate": 0.0,
        "time_to_detect_drift_seconds": None,
        "time_to_enough_labels_seconds": 18.0,
        "time_to_serving_recovery_seconds": None,
        "recovery_performance": [],
    }


def test_empty_results_produce_explicit_not_measured_report_and_figures(
    tmp_path: Path,
) -> None:
    report, figures = generate_report(
        results_dir=tmp_path / "empty",
        report_path=tmp_path / "report.md",
        figures_dir=tmp_path / "figures",
    )

    text = report.read_text(encoding="utf-8")
    assert "SYNTHETIC DATA WARNING" in text
    assert "No result JSON files found." in text
    assert "not measured" in text
    assert "0 (expected 0)" not in text
    assert len(figures) == len(FIGURE_FILES)
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures)


def test_report_uses_json_measurements_and_highlights_promotion_errors(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    result = _result()
    result["promotion_error_count"] = 1
    result["retraining_attempts"] = [
        {
            "injection": "training_crash",
            "skipped": False,
            "final_state": "FAILED_TRAINING",
            "failure_reason": "controlled failure",
        }
    ]
    result["recovery_performance"] = [
        {
            "final_state": "SUCCEEDED",
            "candidate_version": "2",
            "evaluation_rows": [
                {
                    "model_version": "2",
                    "metric_name": "f1",
                    "split_id": "time_aware_holdout",
                    "sample_count": 80,
                    "value": 0.81,
                }
            ],
        }
    ]
    (results_dir / "one.json").write_text(json.dumps(result), encoding="utf-8")
    bad_candidate = _result("E")
    bad_candidate["run_id"] = "run-bad-candidate"
    bad_candidate["final_decision"] = "REJECTED_QUALITY"
    bad_candidate["retraining_attempts"] = [
        {
            "injection": "bad_candidate",
            "skipped": False,
            "candidate_version": "experiment-bad-1",
            "failure_injection_verified": True,
            "final_state": "REJECTED_QUALITY",
        }
    ]
    bad_candidate["correct_rejection_rate"] = 1.0
    (results_dir / "two.json").write_text(json.dumps(bad_candidate), encoding="utf-8")

    report, _ = generate_report(
        results_dir=results_dir,
        report_path=tmp_path / "report.md",
        figures_dir=tmp_path / "figures",
    )

    text = report.read_text(encoding="utf-8")
    assert "12.50 ms" in text
    assert "90.0%" in text
    assert "F1 0.697, ROC-AUC 0.780; n=120" in text
    assert "0.810 (n=80)" in text
    assert "1/1 (100.0%)" in text
    assert "training_crash: 1/1 (100.0%)" in text
    assert "**WARNING: 1 (expected 0)**" in text
    assert "not measured" in text


def test_invalid_result_json_reports_filename_and_returns_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "broken.json").write_text("{", encoding="utf-8")

    with pytest.raises(ReportGenerationError, match="broken.json"):
        generate_report(
            results_dir=results_dir,
            report_path=tmp_path / "report.md",
            figures_dir=tmp_path / "figures",
        )

    assert (
        main(
            [
                "--results-dir",
                str(results_dir),
                "--report",
                str(tmp_path / "report.md"),
                "--figures-dir",
                str(tmp_path / "figures"),
            ]
        )
        == 1
    )
    assert "Report generation failed:" in capsys.readouterr().err


def test_rejects_nonfinite_json_and_unknown_experiment(tmp_path: Path) -> None:
    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    (nan_dir / "nan.json").write_text(
        '{"experiment": "A", "label_coverage": NaN}', encoding="utf-8"
    )
    with pytest.raises(ReportGenerationError, match="nan.json"):
        generate_report(
            results_dir=nan_dir,
            report_path=tmp_path / "report.md",
            figures_dir=tmp_path / "figures",
        )

    unknown_dir = tmp_path / "unknown"
    unknown_dir.mkdir()
    (unknown_dir / "bad.json").write_text('{"experiment": "Z"}', encoding="utf-8")
    with pytest.raises(ReportGenerationError, match="bad.json"):
        generate_report(
            results_dir=unknown_dir,
            report_path=tmp_path / "report.md",
            figures_dir=tmp_path / "figures",
        )


def test_zero_promotion_errors_and_skipped_attempts_reported_honestly(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    baseline = _result("A")
    baseline["run_id"] = "run-baseline"
    (results_dir / "a.json").write_text(json.dumps(baseline), encoding="utf-8")

    skipped_bad = _result("E")
    skipped_bad["run_id"] = "run-skipped-e"
    skipped_bad["final_decision"] = "SKIPPED_COOLDOWN"
    skipped_bad["retraining_attempts"] = [
        {"injection": "bad_candidate", "skipped": True, "final_state": "SKIPPED_COOLDOWN"}
    ]
    (results_dir / "e.json").write_text(json.dumps(skipped_bad), encoding="utf-8")

    report, figures = generate_report(
        results_dir=results_dir,
        report_path=tmp_path / "report.md",
        figures_dir=tmp_path / "figures",
    )

    text = report.read_text(encoding="utf-8")
    assert "0 (expected 0); measured in 2/2 run(s)" in text
    assert "| Baseline false-alert rate | 0.0% (0/1 attempts) |" in text
    assert "| Bad-candidate rejection rate | not measured |" in text
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures)
