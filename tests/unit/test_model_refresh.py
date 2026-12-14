from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.api import main as api_main
from app.core.config import Settings
from app.core.model_loader import ModelStore, ModelStoreRef


def _settings(tmp_path: Path) -> Settings:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    return Settings(
        model_dir=model_dir,
        last_known_good_dir=tmp_path / "last-known-good",
        model_poll_seconds=3600,
        log_level="INFO",
        max_body_bytes=1024,
        database_url="postgresql://test:test@localhost/test",
    )


def test_registration_without_alias_change_does_not_swap_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = SimpleNamespace(model_version="1", source="registry")
    model_ref = ModelStoreRef(active)  # type: ignore[arg-type]
    monkeypatch.setattr(api_main, "get_champion_alias_version", lambda *_: "1")
    monkeypatch.setattr(
        api_main,
        "load_registry_model",
        lambda *_args, **_kwargs: pytest.fail("unchanged alias must not load a model"),
    )
    application = SimpleNamespace(state=SimpleNamespace(model_ref=model_ref))

    asyncio.run(api_main._refresh_model_once(application, _settings(tmp_path)))

    assert model_ref.get() is active


@pytest.mark.parametrize("failure", ["broken_artifact", "wrong_schema"])
def test_failed_registry_load_keeps_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    active = SimpleNamespace(model_version="1", source="registry")
    model_ref = ModelStoreRef(active)  # type: ignore[arg-type]
    monkeypatch.setattr(api_main, "get_champion_alias_version", lambda *_: "2")
    if failure == "broken_artifact":
        def broken_artifact(*_args: Any, **_kwargs: Any) -> ModelStore:
            raise FileNotFoundError("broken model artifact")

        monkeypatch.setattr(
            api_main,
            "load_registry_model",
            broken_artifact,
        )
    else:
        invalid_dir = tmp_path / "invalid"
        invalid_dir.mkdir()
        (invalid_dir / "feature_schema.json").write_text(
            '{"columns":["wrong"],"dtypes":{}}',
            encoding="utf-8",
        )
        (invalid_dir / "model.joblib").write_bytes(b"not-a-model")
        (invalid_dir / "metrics.json").write_text('{"threshold":0.5}', encoding="utf-8")
        monkeypatch.setattr(
            api_main,
            "load_registry_model",
            lambda *_args, **_kwargs: ModelStore(invalid_dir),
        )
    application = SimpleNamespace(state=SimpleNamespace(model_ref=model_ref))

    with pytest.raises((FileNotFoundError, ValueError)):
        asyncio.run(api_main._refresh_model_once(application, _settings(tmp_path)))

    assert model_ref.get() is active


def test_valid_registry_model_is_swapped_after_dependency_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = SimpleNamespace(model_version="1", source="registry")
    candidate = SimpleNamespace(model_version="2", source="registry")
    model_ref = ModelStoreRef(active)  # type: ignore[arg-type]
    monkeypatch.setattr(api_main, "get_champion_alias_version", lambda *_: "2")
    monkeypatch.setattr(
        api_main,
        "load_registry_model",
        lambda *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(api_main, "smoke_test_model", lambda *_: None)
    monkeypatch.setattr(api_main, "_check_serving_dependencies", lambda *_: None)
    monkeypatch.setattr(api_main, "_approved_promotion_run_id", lambda *_: None)
    application = SimpleNamespace(
        state=SimpleNamespace(model_ref=model_ref, db_engine=object())
    )

    asyncio.run(api_main._refresh_model_once(application, _settings(tmp_path)))

    assert model_ref.get() is candidate
