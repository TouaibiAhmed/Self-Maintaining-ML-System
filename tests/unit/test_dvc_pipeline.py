from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
import yaml

from scripts.dvc_pipeline import load_params, run_evaluate, run_prepare, run_train
from tests.fixtures.create_synthetic_raw import create_synthetic_raw

ROOT = Path(__file__).resolve().parents[2]


def test_dvc_yaml_and_params_yaml_define_three_stage_pipeline() -> None:
    params = load_params(ROOT / "params.yaml")
    dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))

    assert set(dvc["stages"]) == {"prepare", "train", "evaluate"}
    assert params["train"]["cv_folds"] >= 2
    assert (ROOT / ".dvc" / "config").is_file()


def test_notebooks_are_valid_nbformat_v4() -> None:
    notebooks_dir = ROOT / "notebooks"
    notebooks = sorted(notebooks_dir.glob("*.ipynb"))
    assert len(notebooks) == 2
    for nb_path in notebooks:
        payload = json.loads(nb_path.read_text(encoding="utf-8"))
        assert payload["nbformat"] == 4
        assert len(payload["cells"]) >= 3


def test_load_params_rejects_missing_section(tmp_path: Path) -> None:
    bad_params = tmp_path / "params.yaml"
    bad_params.write_text("data:\n  seed: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required 'train' section"):
        load_params(bad_params)


def test_dvc_pipeline_stages_run_end_to_end(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.csv"
    create_synthetic_raw(raw_path)

    params = {
        "data": {
            "raw_path": str(raw_path),
            "production_pool_path": str(tmp_path / "production_pool.csv"),
            "reference_path": str(tmp_path / "reference.parquet"),
            "work_dir": str(tmp_path / "work"),
            "production_pool_ratio": 0.30,
            "holdout_ratio": 0.30,
            "test_ratio_of_holdout": 0.50,
            "seed": 42,
        },
        "train": {
            "classifier": "LogisticRegression",
            "class_weight": "balanced",
            "max_iter": 1000,
            "c_value": 1.0,
            "threshold_grid": [0.3, 0.5, 0.7],
            "cv_folds": 3,
            "artifact_dir": str(tmp_path / "artifact"),
        },
        "evaluate": {
            "metrics_path": str(tmp_path / "metrics.json"),
        },
    }

    splits = run_prepare(params)
    assert all(path.is_file() for path in splits.values())

    artifact_dir = run_train(params)
    assert (artifact_dir / "model.joblib").is_file()
    assert (artifact_dir / "feature_schema.json").is_file()
    metadata = json.loads((artifact_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert "f1_mean" in metadata["cv_summary"]
    assert joblib.load(artifact_dir / "model.joblib") is not None

    metrics_path = run_evaluate(params)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert 0.0 <= metrics["f1"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["sample_count"] > 0
