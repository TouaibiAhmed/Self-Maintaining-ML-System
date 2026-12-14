from __future__ import annotations

import os
import sys

import pytest
from sqlalchemy.engine import make_url

from scripts.docker_entrypoint import database_url_from_environment, main


def test_database_url_escapes_password_characters() -> None:
    url = database_url_from_environment(
        {
            "POSTGRES_USER": "mlops",
            "POSTGRES_PASSWORD": "safe@word:/with?symbols",
            "POSTGRES_DB": "mlops",
            "DATABASE_HOST": "postgres",
            "DATABASE_PORT": "5432",
        }
    )

    parsed = make_url(url)
    assert parsed.host == "postgres"
    assert parsed.port == 5432
    assert parsed.database == "mlops"
    assert parsed.password == "safe@word:/with?symbols"


def test_database_url_rejects_missing_credentials() -> None:
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        database_url_from_environment(
            {"POSTGRES_USER": "mlops", "POSTGRES_DB": "mlops"}
        )


def test_main_sets_database_url_before_replacing_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "mlops")
    monkeypatch.setenv("POSTGRES_PASSWORD", "local-only")
    monkeypatch.setenv("POSTGRES_DB", "mlops")
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(os, "execv", lambda executable, args: calls.append((executable, args)))

    main(["scripts/initialize_db.py"])

    assert os.environ["DATABASE_URL"] == (
        "postgresql+psycopg://mlops:local-only@postgres:5432/mlops"
    )
    assert calls == [
        (sys.executable, [sys.executable, "scripts/initialize_db.py"])
    ]
