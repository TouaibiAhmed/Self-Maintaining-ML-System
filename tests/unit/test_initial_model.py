from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import train_initial_model


def test_existing_champion_skips_baseline_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    version_dir = artifacts_dir / "v1"
    fallback_dir = artifacts_dir / "last_known_good"
    version_dir.mkdir(parents=True)
    fallback_dir.mkdir()
    for directory in (version_dir, fallback_dir):
        for filename in ("model.joblib", "feature_schema.json", "metrics.json"):
            (directory / filename).write_text("{}", encoding="utf-8")
    (artifacts_dir / "champion.json").write_text(
        json.dumps({"version": "v1"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("LAST_KNOWN_GOOD_DIR", str(fallback_dir))
    monkeypatch.setattr(train_initial_model, "_existing_champion_version", lambda _: "7")
    monkeypatch.setattr(
        train_initial_model,
        "train",
        lambda **_: pytest.fail("baseline training must be skipped when a champion exists"),
    )

    train_initial_model.main()


def test_registry_failure_does_not_start_baseline_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_check_registry(_settings: object) -> None:
        raise ConnectionError("registry unavailable")

    monkeypatch.setattr(
        train_initial_model,
        "_existing_champion_version",
        fail_to_check_registry,
    )
    monkeypatch.setattr(
        train_initial_model,
        "train",
        lambda **_: pytest.fail("training must not run when registry state is unknown"),
    )

    with pytest.raises(ConnectionError, match="registry unavailable"):
        train_initial_model.main()
