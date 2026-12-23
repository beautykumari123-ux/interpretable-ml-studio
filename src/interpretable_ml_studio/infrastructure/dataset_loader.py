"""Load and validate the employee attrition CSV (pandas boundary)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from interpretable_ml_studio.problems.employee_attrition.constants import (
    REQUIRED_COLUMNS,
)


def load_employee_attrition_csv(path: str | Path) -> pd.DataFrame:
    """Read the IBM HR attrition dataset from a CSV file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path.resolve()}")

    return pd.read_csv(file_path)


def validate_dataset_schema(
    frame: pd.DataFrame,
    required_columns: tuple[str, ...] | list[str] = REQUIRED_COLUMNS,
    expected_row_count: int | None = None,
) -> None:
    """Raise ValueError if the frame does not match the expected schema."""
    if frame.empty:
        raise ValueError("Dataset is empty.")

    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )

    if expected_row_count is not None and len(frame) != expected_row_count:
        raise ValueError(
            f"Expected {expected_row_count} rows, got {len(frame)}."
        )


def load_and_validate_employee_attrition_csv(
    path: str | Path,
    required_columns: tuple[str, ...] | list[str] = REQUIRED_COLUMNS,
    expected_row_count: int | None = None,
) -> pd.DataFrame:
    """Load CSV and run schema validation."""
    frame = load_employee_attrition_csv(path)
    validate_dataset_schema(
        frame,
        required_columns=required_columns,
        expected_row_count=expected_row_count,
    )
    return frame