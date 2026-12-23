from pathlib import Path

import pandas as pd
import pytest

from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_employee_attrition_csv,
    validate_dataset_schema,
)
from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


@pytest.fixture
def minimal_csv(tmp_path: Path) -> Path:
    columns = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    row = {column: 1 for column in FEATURE_COLUMNS}
    row.update({TARGET_COLUMN: "No"})
    row["MonthlyIncome"] = 5000
    row["OverTime"] = "Yes"
    row["BusinessTravel"] = "Travel_Rarely"
    frame = pd.DataFrame([row, row])
    path = tmp_path / "mini_attrition.csv"
    frame.to_csv(path, index=False)
    return path


def test_load_employee_attrition_csv_reads_file(minimal_csv: Path) -> None:
    frame = load_employee_attrition_csv(minimal_csv)
    assert len(frame) == 2
    assert TARGET_COLUMN in frame.columns


def test_validate_dataset_schema_passes_for_required_columns() -> None:
    columns = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    frame = pd.DataFrame({column: [1] for column in columns})
    validate_dataset_schema(frame, required_columns=columns)


def test_validate_dataset_schema_raises_when_column_missing() -> None:
    frame = pd.DataFrame({TARGET_COLUMN: ["No"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset_schema(frame, required_columns=[TARGET_COLUMN, "MonthlyIncome"])


def test_load_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_employee_attrition_csv(tmp_path / "missing.csv")