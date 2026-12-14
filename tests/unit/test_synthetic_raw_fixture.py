import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).parents[1] / "fixtures" / "create_synthetic_raw.py"


def test_synthetic_fixture_has_expected_schema_and_both_labels(tmp_path: Path) -> None:
    output = tmp_path / "synthetic.csv"

    subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )

    frame = pd.read_csv(output)
    assert len(frame) == 4000
    assert {"customerID", "gender", "Contract", "MonthlyCharges", "TotalCharges", "Churn"} <= set(
        frame.columns
    )
    assert set(frame["Churn"]) == {"Yes", "No"}


def test_synthetic_fixture_refuses_to_overwrite_existing_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.csv"
    output.write_text("keep this data", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Refusing to overwrite existing dataset" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep this data"
