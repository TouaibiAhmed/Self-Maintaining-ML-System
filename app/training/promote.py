"""Quality-gate evaluation and idempotent champion-pointer promotion."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy import Engine, select, text

from app.core.config import Settings
from app.db.models import PromotionEvent
from app.db.session import create_db_engine
from app.training.data_validation import TrainingFrameReport

DEFAULT_ARTIFACTS_DIR = Path("artifacts")
_PROMOTION_LOCK_ID = 739104226
_REQUIRED_LIBRARY_VERSIONS = ("numpy", "pandas", "scikit-learn", "joblib")
_SMOKE_FEATURES = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 0,
    "PhoneService": "Yes",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 0.0,
    "TotalCharges": 0.0,
}


@dataclass(frozen=True)
class GateResult:
    """Outcome and evidence for one candidate quality gate."""

    name: str
    passed: bool
    value: Any
    threshold: Any
    reason: str


def smoke_test_candidate(
    candidate_artifact: Path,
    *,
    timeout_seconds: int = 30,
) -> tuple[bool, str]:
    """Load the artifact and predict a synthetic row in a fresh Python process."""
    project_root = Path(__file__).resolve().parents[2]
    script = (
        "import json, sys\n"
        "from app.core.model_loader import ModelStore\n"
        "features = json.loads(sys.argv[2])\n"
        "predicted_class, probability = ModelStore(sys.argv[1]).predict(features)\n"
        "assert predicted_class in (0, 1)\n"
        "assert 0.0 <= probability <= 1.0\n"
        "print('smoke-ok')\n"
    )
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(Path(candidate_artifact).resolve()),
                json.dumps(_SMOKE_FEATURES),
            ],
            cwd=project_root,
            capture_output=True,
            check=False,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Fresh-process artifact smoke test could not complete: {type(exc).__name__}."
    if completed.returncode != 0 or completed.stdout.strip() != "smoke-ok":
        return False, "Fresh-process artifact load or probability prediction failed."
    return True, "Candidate loaded and returned a valid probability in a fresh process."


def _gate(
    name: str,
    passed: bool,
    value: Any,
    threshold: Any,
    reason: str,
) -> GateResult:
    return GateResult(name, bool(passed), value, threshold, reason)


def apply_gates(
    data_report: TrainingFrameReport | None,
    evaluation: Mapping[str, Any] | None,
    candidate_artifact: Path | None,
    *,
    settings: Settings | None = None,
    expected_seed: int | None = None,
    dataset_hash: str | None = None,
    artifact_smoke_test: bool | None = None,
) -> list[GateResult]:
    """Return all required gates; absent or inconclusive evidence fails closed."""
    policy = settings or Settings()
    errors = list(data_report.data_errors) if data_report is not None else ["No validation report."]
    gates: list[GateResult] = [
        _gate(
            "data_validity",
            data_report is not None and not errors,
            {"errors": errors, "row_count": data_report.row_count if data_report else None},
            "required columns/types/ranges valid; no missing values or duplicate IDs",
            "Input validation passed." if data_report is not None and not errors else (
                "; ".join(errors) or "No validation report."
            ),
        )
    ]

    class_counts = data_report.class_counts if data_report is not None else {}
    row_count = data_report.row_count if data_report is not None else 0
    minimum_passed = (
        row_count >= policy.min_new_labels
        and all(class_counts.get(label, 0) >= policy.min_per_class for label in (0, 1))
    )
    gates.append(
        _gate(
            "minimum_data",
            minimum_passed,
            {
                "row_count": row_count,
                "class_counts": {str(label): class_counts.get(label, 0) for label in (0, 1)},
            },
            {
                "min_new_labels": policy.min_new_labels,
                "min_per_class": policy.min_per_class,
            },
            "Minimum total and per-class label counts passed."
            if minimum_passed
            else "Insufficient labeled rows or class balance.",
        )
    )

    champion_metrics = evaluation.get("champion") if evaluation else None
    candidate_metrics = evaluation.get("candidate") if evaluation else None
    confidence_interval = evaluation.get("bootstrap_ci") if evaluation else None
    if not isinstance(champion_metrics, Mapping) or not isinstance(candidate_metrics, Mapping):
        primary_value: dict[str, Any] | None = None
        primary_passed = False
        primary_reason = "Champion/candidate holdout metrics are missing."
    elif not isinstance(confidence_interval, Mapping) or not isinstance(
        confidence_interval.get("high"), int | float
    ):
        primary_value = None
        primary_passed = False
        primary_reason = "Paired bootstrap confidence interval is missing or inconclusive."
    else:
        champion_f1 = champion_metrics.get("f1")
        candidate_f1 = candidate_metrics.get("f1")
        champion_recall = champion_metrics.get("recall")
        candidate_recall = candidate_metrics.get("recall")
        low = confidence_interval.get("low")
        high = confidence_interval.get("high")
        evidence = (champion_f1, candidate_f1, champion_recall, candidate_recall, low, high)
        if any(not isinstance(value, int | float) for value in evidence):
            primary_value = None
            primary_passed = False
            primary_reason = "Primary metric evidence is incomplete."
        else:
            difference = float(candidate_f1 - champion_f1)
            margin_path = difference >= policy.gate_f1_margin
            noninferiority_path = (
                difference >= -policy.gate_noninferiority_tol
                and candidate_recall > champion_recall
            )
            interval_passed = float(high) >= 0
            primary_passed = (margin_path or noninferiority_path) and interval_passed
            primary_value = {
                "champion_f1": float(champion_f1),
                "candidate_f1": float(candidate_f1),
                "difference": difference,
                "ci_low": float(low),
                "ci_high": float(high),
                "recall_improved": candidate_recall > champion_recall,
            }
            primary_reason = (
                "F1 policy and paired bootstrap gate passed."
                if primary_passed
                else "F1 policy or paired bootstrap confidence gate failed."
            )
    gates.append(
        _gate(
            "primary_metric",
            primary_passed,
            primary_value,
            {
                "f1_margin": policy.gate_f1_margin,
                "noninferiority_tolerance": policy.gate_noninferiority_tol,
                "bootstrap_ci_high_minimum": 0,
            },
            primary_reason,
        )
    )

    candidate_recall = (
        candidate_metrics.get("recall")
        if isinstance(candidate_metrics, Mapping)
        else None
    )
    recall_passed = isinstance(candidate_recall, int | float) and (
        candidate_recall >= policy.gate_recall_floor
    )
    gates.append(
        _gate(
            "safety_recall",
            recall_passed,
            candidate_recall,
            policy.gate_recall_floor,
            "Candidate recall meets the safety floor."
            if recall_passed
            else "Candidate recall is missing or below the safety floor.",
        )
    )

    champion_segments = evaluation.get("segment_f1", {}).get("champion", {}) if evaluation else {}
    candidate_segments = evaluation.get("segment_f1", {}).get("candidate", {}) if evaluation else {}
    segment_results: dict[str, dict[str, float | bool]] = {}
    segments_present = bool(champion_segments) and set(champion_segments) == set(candidate_segments)
    if segments_present:
        for segment in sorted(champion_segments):
            champion_f1 = champion_segments[segment]
            candidate_f1 = candidate_segments[segment]
            if not isinstance(champion_f1, int | float) or not isinstance(
                candidate_f1, int | float
            ):
                segments_present = False
                continue
            difference = float(candidate_f1 - champion_f1)
            segment_results[str(segment)] = {
                "champion_f1": float(champion_f1),
                "candidate_f1": float(candidate_f1),
                "difference": difference,
                "passed": difference >= -policy.gate_segment_max_drop,
            }
    segment_passed = segments_present and all(
        result["passed"] for result in segment_results.values()
    )
    gates.append(
        _gate(
            "segment_check",
            segment_passed,
            segment_results or None,
            {"maximum_f1_drop": policy.gate_segment_max_drop},
            "Every Contract segment meets the F1 non-regression limit."
            if segment_passed
            else "Segment evidence is missing or at least one Contract segment regressed too far.",
        )
    )

    smoke_passed = artifact_smoke_test
    smoke_reason = "Fresh-process artifact smoke test passed."
    if smoke_passed is None and candidate_artifact is not None:
        smoke_passed, smoke_reason = smoke_test_candidate(candidate_artifact)
    elif smoke_passed is None:
        smoke_passed = False
        smoke_reason = "Candidate artifact is missing."
    elif not smoke_passed:
        smoke_reason = "Fresh-process artifact smoke test failed."
    gates.append(
        _gate(
            "artifact_smoke_test",
            smoke_passed,
            str(candidate_artifact) if candidate_artifact is not None else None,
            "fresh process loads model and predicts class 0/1 with probability in [0, 1]",
            smoke_reason,
        )
    )

    metadata: dict[str, Any] = {}
    metadata_errors: list[str] = []
    if candidate_artifact is not None:
        metadata_path = Path(candidate_artifact) / "run_metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata_errors.append("Candidate run_metadata.json is missing or invalid.")
    else:
        metadata_errors.append("Candidate artifact metadata is unavailable.")
    if not isinstance(metadata.get("seed"), int) or (
        expected_seed is not None and metadata.get("seed") != expected_seed
    ):
        metadata_errors.append("Candidate seed is missing or does not match the run seed.")
    if not isinstance(metadata.get("dataset_sha256"), str) or (
        dataset_hash is not None and metadata.get("dataset_sha256") != dataset_hash
    ):
        metadata_errors.append("Candidate dataset hash is missing or does not match the snapshot.")
    if not isinstance(metadata.get("git_commit"), str) or not metadata.get("git_commit"):
        metadata_errors.append("Candidate git commit is missing.")
    if not isinstance(metadata.get("python_version"), str) or not metadata.get(
        "python_version"
    ):
        metadata_errors.append("Candidate Python version is missing.")
    libraries = metadata.get("library_versions")
    if not isinstance(libraries, Mapping) or any(
        not isinstance(libraries.get(name), str) or not libraries.get(name)
        for name in _REQUIRED_LIBRARY_VERSIONS
    ):
        metadata_errors.append("Candidate library version metadata is incomplete.")
    gates.append(
        _gate(
            "reproducibility_metadata",
            not metadata_errors,
            {
                "seed": metadata.get("seed"),
                "dataset_sha256": metadata.get("dataset_sha256"),
                "git_commit": metadata.get("git_commit"),
                "python_version": metadata.get("python_version"),
                "library_versions": libraries,
            },
            {
                "seed": expected_seed,
                "dataset_sha256": dataset_hash,
                "required_libraries": list(_REQUIRED_LIBRARY_VERSIONS),
            },
            "Reproducibility metadata is complete and matches this run."
            if not metadata_errors
            else "; ".join(metadata_errors),
        )
    )
    return gates


def all_gates_pass(gates: Sequence[GateResult]) -> bool:
    """Return true only when every required quality gate passes."""
    return bool(gates) and all(gate.passed for gate in gates)


def _serialize_gates(gates: Sequence[GateResult]) -> list[dict[str, Any]]:
    return [asdict(gate) for gate in gates]


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _pointer_for_version(version: str, artifacts_dir: Path, now: datetime) -> dict[str, Any]:
    metadata_path = artifacts_dir / version / "run_metadata.json"
    promoted_at = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}
        promoted_at = metadata.get("timestamp_utc")
    return {
        "version": version,
        "promoted_at": promoted_at or now.isoformat(),
    }


def _read_pointer(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("version"), str):
        raise ValueError(f"Invalid model pointer file: {path}")
    return payload


def active_champion_version(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    fallback_version: str | None = None,
) -> str:
    """Return champion.json's version, falling back to the configured model."""
    root = Path(artifacts_dir)
    pointer = _read_pointer(root / "champion.json")
    version = pointer["version"] if pointer is not None else fallback_version
    if not version:
        raise ValueError("No champion pointer or configured model version is available.")
    if not (root / version).is_dir():
        raise FileNotFoundError(f"Champion artifact does not exist: {root / version}")
    return version


def _restore_files(backups: Mapping[Path, bytes | None]) -> None:
    for path, content in backups.items():
        if content is None:
            if path.exists():
                path.unlink()
        else:
            _atomic_write(path, content)


def promote(
    run_id: uuid.UUID,
    candidate_version: str,
    champion_version: str,
    gates: Sequence[GateResult],
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    engine: Engine | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Record the decision and atomically update pointers when every gate passes."""
    root = Path(artifacts_dir)
    root.mkdir(parents=True, exist_ok=True)
    pointer_path = root / "champion.json"
    last_known_good_path = root / "last_known_good.json"
    promotion_time = now or datetime.now(timezone.utc)
    decision = "promoted" if all_gates_pass(gates) else "rejected"
    serialized_gates = _serialize_gates(gates)
    db_engine = engine or create_db_engine(Settings())
    owns_engine = engine is None
    backups: dict[Path, bytes | None] = {}
    try:
        with db_engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"),
                {"lock_id": _PROMOTION_LOCK_ID},
            )
            existing = connection.execute(
                select(PromotionEvent.__table__).where(PromotionEvent.run_id == run_id)
            ).mappings().first()
            if existing is not None:
                if existing["candidate_version"] != candidate_version:
                    raise ValueError(
                        "This run_id already has a decision for a different candidate."
                    )
                active = _read_pointer(pointer_path)
                return {
                    "decision": existing["decision"],
                    "promoted": existing["decision"] == "promoted",
                    "candidate_version": existing["candidate_version"],
                    "active_champion": active["version"] if active else champion_version,
                    "idempotent": True,
                }

            if decision == "promoted":
                candidate_dir = root / candidate_version
                if not candidate_dir.is_dir():
                    raise FileNotFoundError(f"Candidate artifact is missing: {candidate_dir}")
                current = _read_pointer(pointer_path)
                if current is None:
                    current = _pointer_for_version(champion_version, root, promotion_time)
                if current["version"] != champion_version:
                    raise RuntimeError(
                        "Champion pointer changed during evaluation; refusing promotion."
                    )

                backups = {
                    pointer_path: pointer_path.read_bytes() if pointer_path.exists() else None,
                    last_known_good_path: (
                        last_known_good_path.read_bytes()
                        if last_known_good_path.exists()
                        else None
                    ),
                }
                _atomic_write(
                    last_known_good_path,
                    (json.dumps(current, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                )
                new_pointer = {
                    "version": candidate_version,
                    "promoted_at": promotion_time.isoformat(),
                }
                _atomic_write(
                    pointer_path,
                    (json.dumps(new_pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                )

            connection.execute(
                PromotionEvent.__table__.insert().values(
                    run_id=run_id,
                    candidate_version=candidate_version or "not-created",
                    champion_before=champion_version,
                    decision=decision,
                    gate_results=serialized_gates,
                    created_at=promotion_time,
                )
            )
    except Exception:
        if backups:
            _restore_files(backups)
        raise
    finally:
        if owns_engine:
            db_engine.dispose()

    return {
        "decision": decision,
        "promoted": decision == "promoted",
        "candidate_version": candidate_version,
        "active_champion": candidate_version if decision == "promoted" else champion_version,
        "idempotent": False,
    }


def restore_last_known_good(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> str:
    """Restore champion.json from the preserved last-known-good pointer."""
    root = Path(artifacts_dir)
    pointer = _read_pointer(root / "last_known_good.json")
    if pointer is None:
        raise FileNotFoundError(f"No last-known-good pointer exists under {root}")
    _atomic_write(
        root / "champion.json",
        (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return pointer["version"]


def rollback_promotion(
    run_id: uuid.UUID,
    candidate_version: str,
    *,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    engine: Engine | None = None,
    reason: str,
) -> str:
    """Restore the prior pointer and mark its promotion event as rolled back."""
    root = Path(artifacts_dir)
    champion_path = root / "champion.json"
    last_known_good_path = root / "last_known_good.json"
    db_engine = engine or create_db_engine(Settings())
    owns_engine = engine is None
    previous_pointer: bytes | None = None
    try:
        with db_engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"),
                {"lock_id": _PROMOTION_LOCK_ID},
            )
            current = _read_pointer(champion_path)
            if current is None or current["version"] != candidate_version:
                raise RuntimeError("Champion pointer changed; refusing unsafe rollback.")
            previous_pointer = champion_path.read_bytes()
            previous = _read_pointer(last_known_good_path)
            if previous is None:
                raise FileNotFoundError("Cannot roll back without last_known_good.json.")
            event = connection.execute(
                select(PromotionEvent.__table__)
                .where(PromotionEvent.run_id == run_id)
                .with_for_update()
            ).mappings().one()
            if (
                event["decision"] != "promoted"
                or event["candidate_version"] != candidate_version
            ):
                raise ValueError("Promotion event does not match the candidate being rolled back.")

            _atomic_write(
                champion_path,
                (json.dumps(previous, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            )
            gates = list(event["gate_results"])
            gates.append(
                {
                    "name": "serving_smoke_test",
                    "passed": False,
                    "value": None,
                    "threshold": "healthy candidate serving",
                    "reason": reason,
                }
            )
            connection.execute(
                PromotionEvent.__table__.update()
                .where(PromotionEvent.run_id == run_id)
                .values(decision="rollback", gate_results=gates)
            )
    except Exception:
        if previous_pointer is not None:
            _restore_files({champion_path: previous_pointer})
        raise
    finally:
        if owns_engine:
            db_engine.dispose()
    return previous["version"]
