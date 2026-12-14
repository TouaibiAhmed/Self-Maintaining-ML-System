"""Restore the last-known-good local artifact and MLflow champion alias."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.training.promote import rollback  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roll back the current model champion.")
    parser.add_argument(
        "--reason",
        required=True,
        help="Why the current champion is being rolled back.",
    )
    arguments = parser.parse_args(argv)
    restored_version = rollback(arguments.reason)
    print(f"Restored champion version: {restored_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
