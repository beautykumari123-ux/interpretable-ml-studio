"""Smoke entrypoint: load dataset and print basic summary."""

from __future__ import annotations

from pathlib import Path

from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_and_validate_employee_attrition_csv,
)
from interpretable_ml_studio.problems.employee_attrition.constants import (
    DATASET_FILENAME,
    EXPECTED_ROW_COUNT,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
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
    # Smoke only: fit on full data. Training modules must fit on train split only.
    features, labels = AttritionPreprocessor().fit_transform(frame)

    print(f"Loaded: {path}")
    print(f"Shape: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print("Attrition counts:")
    print(frame[TARGET_COLUMN].value_counts().to_string())
    print(f"Feature matrix X: {features.shape}, dtype={features.dtype}")
    print(f"Labels y: n={len(labels)}, positives={int(labels.sum())}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()