"""Build a PostgreSQL URL from container settings and launch the requested process."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

from sqlalchemy.engine import URL


def database_url_from_environment(
    environment: Mapping[str, str] | None = None,
) -> str:
    """Create a correctly escaped URL from PostgreSQL environment variables."""
    values = environment if environment is not None else os.environ
    required = ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB")
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise RuntimeError(f"Missing required PostgreSQL settings: {', '.join(missing)}")

    try:
        port = int(values.get("DATABASE_PORT", "5432"))
    except ValueError as exc:
        raise ValueError("DATABASE_PORT must be an integer.") from exc

    return URL.create(
        drivername="postgresql+psycopg",
        username=values["POSTGRES_USER"],
        password=values["POSTGRES_PASSWORD"],
        host=values.get("DATABASE_HOST", "postgres"),
        port=port,
        database=values["POSTGRES_DB"],
    ).render_as_string(hide_password=False)


def main(argv: list[str] | None = None) -> None:
    """Set DATABASE_URL, then replace this process with the requested command."""
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        raise RuntimeError("A container command is required.")

    os.environ["DATABASE_URL"] = database_url_from_environment()
    os.execv(sys.executable, [sys.executable, *command])


if __name__ == "__main__":
    main()
