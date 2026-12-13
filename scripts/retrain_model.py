"""Run one manual labeled-data retraining and quality-gate evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings  # noqa: E402
from app.db.session import create_db_engine  # noqa: E402
from app.training.retrain import run_retraining  # noqa: E402


def main() -> int:
    settings = Settings()
    engine = create_db_engine(settings)
    try:
        result = run_retraining(settings=settings, engine=engine)
    finally:
        engine.dispose()

    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
