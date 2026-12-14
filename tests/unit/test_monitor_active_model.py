from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS
from app.monitoring import run_monitor


class _FakePipeline:
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.tile(np.array([[0.25, 0.75]]), (len(features), 1))


class _FakeModelStore:
    loaded_versions: list[str] = []

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.active_model = _FakePipeline()
        self.loaded_versions.append(model_dir.name)


def _write_champion(artifacts_dir: Path, version: str) -> None:
    (artifacts_dir / version).mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "champion.json").write_text(
        json.dumps({"version": version}),
        encoding="utf-8",
    )


def test_monitor_predictor_reloads_when_champion_pointer_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeModelStore.loaded_versions = []
    _write_champion(tmp_path, "version-one")
    monkeypatch.setattr(run_monitor, "ModelStore", _FakeModelStore)
    predictor = run_monitor._active_model_predictor(tmp_path, "last_known_good")
    features = pd.DataFrame([{}], columns=EXPECTED_FEATURE_COLUMNS)

    assert predictor(features).tolist() == [0.75]
    _write_champion(tmp_path, "version-two")
    assert predictor(features).tolist() == [0.75]
    assert _FakeModelStore.loaded_versions == ["version-one", "version-two"]


def test_monitor_predictor_rejects_missing_champion_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "champion.json").write_text(
        json.dumps({"version": "missing-version"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_monitor, "ModelStore", _FakeModelStore)
    predictor = run_monitor._active_model_predictor(tmp_path, "last_known_good")

    with pytest.raises(FileNotFoundError, match="Champion artifact"):
        predictor(pd.DataFrame([{}], columns=EXPECTED_FEATURE_COLUMNS))
