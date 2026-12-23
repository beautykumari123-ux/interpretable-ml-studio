"""Smoke entrypoint: load dataset and print basic summary."""

from __future__ import annotations

from pathlib import Path

from interpretable_ml_studio.core.target_encoding import encode_attrition
from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_and_validate_employee_attrition_csv,
)
from interpretable_ml_studio.problems.employee_attrition.constants import (
    DATASET_FILENAME,
    EXPECTED_ROW_COUNT,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


def default_dataset_path() -> Path:
    """Project root is three levels above this file: src/package/interfaces/."""
    project_root = Path(__file__).resolve().parents[3]
    return project_root / "data" / "raw" / DATASET_FILENAME


def run(dataset_path: Path | None = None) -> None:
    path = dataset_path or default_dataset_path()
    frame = load_and_validate_employee_attrition_csv(
        path,
        required_columns=REQUIRED_COLUMNS,
        expected_row_count=EXPECTED_ROW_COUNT,
    )
    labels = encode_attrition(frame[TARGET_COLUMN].tolist())

    print(f"Loaded: {path}")
    print(f"Shape: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print("Attrition counts:")
    print(frame[TARGET_COLUMN].value_counts().to_string())
    print(f"Encoded target: min={labels.min()}, max={labels.max()}, n={len(labels)}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()