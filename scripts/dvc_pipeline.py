"""Reproducible DVC pipeline stages (prepare -> train -> evaluate) driven by params.yaml."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, EXPECTED_FEATURE_DTYPES  # noqa: E402
from app.training.data_prep import clean, load_raw  # noqa: E402
from app.training.data_validation import validate_cleaned  # noqa: E402
from app.training.train import _make_pipeline, _metrics, _write_json  # noqa: E402


def load_params(params_path: Path = Path("params.yaml")) -> dict[str, Any]:
    """Load and validate params.yaml configuration."""
    payload = yaml.safe_load(Path(params_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {params_path}")
    for section in ("data", "train", "evaluate"):
        if not isinstance(payload.get(section), dict):
            raise ValueError(f"Missing required '{section}' section in {params_path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_prepare(params: dict[str, Any]) -> dict[str, Path]:
    """Clean, validate, and split raw data deterministically for DVC training."""
    data_cfg = params["data"]
    raw_path = Path(data_cfg["raw_path"])
    work_dir = Path(data_cfg["work_dir"])
    production_pool_path = Path(data_cfg["production_pool_path"])
    reference_path = Path(data_cfg["reference_path"])
    seed = int(data_cfg["seed"])

    raw = load_raw(raw_path)
    cleaned = clean(raw)
    validate_cleaned(cleaned)
    cleaned.insert(0, "row_id", np.arange(len(cleaned), dtype=np.int64))

    pool_ratio = float(data_cfg["production_pool_ratio"])
    holdout_ratio = float(data_cfg["holdout_ratio"])
    test_ratio = float(data_cfg["test_ratio_of_holdout"])

    production_pool, remaining = train_test_split(
        cleaned,
        test_size=1.0 - pool_ratio,
        stratify=cleaned["Churn"],
        random_state=seed,
    )
    train_df, holdout_df = train_test_split(
        remaining,
        test_size=holdout_ratio,
        stratify=remaining["Churn"],
        random_state=seed,
    )
    validation_df, test_df = train_test_split(
        holdout_df,
        test_size=test_ratio,
        stratify=holdout_df["Churn"],
        random_state=seed,
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    train_path = work_dir / "train.parquet"
    validation_path = work_dir / "validation.parquet"
    test_path = work_dir / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    validation_df.to_parquet(validation_path, index=False)
    test_df.to_parquet(test_path, index=False)

    production_pool_path.parent.mkdir(parents=True, exist_ok=True)
    production_pool.to_csv(production_pool_path, index=False)

    if not reference_path.exists():
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(reference_path, index=False)

    return {
        "train": train_path,
        "validation": validation_path,
        "test": test_path,
    }


def run_train(params: dict[str, Any]) -> Path:
    """Fit pipeline, run StratifiedKFold CV on train, tune threshold on validation."""
    data_cfg = params["data"]
    train_cfg = params["train"]
    work_dir = Path(data_cfg["work_dir"])
    artifact_dir = Path(train_cfg["artifact_dir"])
    seed = int(data_cfg["seed"])

    train_df = pd.read_parquet(work_dir / "train.parquet")
    validation_df = pd.read_parquet(work_dir / "validation.parquet")

    numeric_columns = [col for col, dtype in EXPECTED_FEATURE_DTYPES.items() if dtype != "object"]
    categorical_columns = [col for col in EXPECTED_FEATURE_COLUMNS if col not in numeric_columns]

    pipeline = _make_pipeline(numeric_columns, categorical_columns, seed=seed)
    pipeline.set_params(
        classifier__C=float(train_cfg.get("c_value", 1.0)),
        classifier__class_weight=train_cfg.get("class_weight", "balanced"),
        classifier__max_iter=int(train_cfg.get("max_iter", 1000)),
    )

    cv_folds = int(train_cfg.get("cv_folds", 5))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_scores = cross_validate(
        pipeline,
        train_df[EXPECTED_FEATURE_COLUMNS],
        train_df["Churn"],
        cv=cv,
        scoring=("f1", "recall", "roc_auc"),
        n_jobs=1,
    )

    pipeline.fit(train_df[EXPECTED_FEATURE_COLUMNS], train_df["Churn"])
    val_probs = pipeline.predict_proba(validation_df[EXPECTED_FEATURE_COLUMNS])[:, 1]
    threshold_grid = [float(val) for val in train_cfg["threshold_grid"]]
    threshold = max(
        threshold_grid,
        key=lambda candidate: (
            f1_score(validation_df["Churn"], val_probs >= candidate, zero_division=0),
            -candidate,
        ),
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "model.joblib")
    _write_json(
        artifact_dir / "feature_schema.json",
        {"columns": EXPECTED_FEATURE_COLUMNS, "dtypes": EXPECTED_FEATURE_DTYPES},
    )
    _write_json(
        artifact_dir / "run_metadata.json",
        {
            "seed": seed,
            "threshold": threshold,
            "cv_folds": cv_folds,
            "cv_summary": {
                "f1_mean": float(np.mean(cv_scores["test_f1"])),
                "f1_std": float(np.std(cv_scores["test_f1"])),
                "recall_mean": float(np.mean(cv_scores["test_recall"])),
                "roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
            },
            "raw_sha256": _sha256(Path(data_cfg["raw_path"]))
            if Path(data_cfg["raw_path"]).is_file()
            else None,
            "python_version": platform.python_version(),
            "library_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": package_version("joblib"),
            },
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return artifact_dir


def run_evaluate(params: dict[str, Any]) -> Path:
    """Evaluate trained pipeline once on the held-out test split."""
    data_cfg = params["data"]
    train_cfg = params["train"]
    eval_cfg = params["evaluate"]

    work_dir = Path(data_cfg["work_dir"])
    artifact_dir = Path(train_cfg["artifact_dir"])
    metrics_path = Path(eval_cfg["metrics_path"])

    test_df = pd.read_parquet(work_dir / "test.parquet")
    pipeline = joblib.load(artifact_dir / "model.joblib")
    metadata = json.loads((artifact_dir / "run_metadata.json").read_text(encoding="utf-8"))
    threshold = float(metadata["threshold"])

    probabilities = pipeline.predict_proba(test_df[EXPECTED_FEATURE_COLUMNS])[:, 1]
    metrics = _metrics(test_df["Churn"], probabilities, threshold)
    metrics["cv_summary"] = metadata.get("cv_summary", {})
    metrics["seed"] = int(data_cfg["seed"])

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(metrics_path, metrics)
    return metrics_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    params = load_params(args.params)
    if args.stage == "prepare":
        outputs = run_prepare(params)
        print(f"Prepared splits: { {k: str(v) for k, v in outputs.items()} }")
    elif args.stage == "train":
        artifact_dir = run_train(params)
        print(f"Trained DVC baseline artifact at {artifact_dir}")
    else:
        metrics_path = run_evaluate(params)
        print(f"Evaluated DVC baseline metrics at {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
