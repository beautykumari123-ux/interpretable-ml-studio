"""Smoke entrypoint: load dataset and print basic summary."""

from __future__ import annotations

from pathlib import Path

from interpretable_ml_studio.core.metrics import classification_metrics
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.core.splits import train_test_split_indices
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
    train_idx, test_idx = train_test_split_indices(
        n_samples=len(frame), test_ratio=0.2, random_seed=42
    )
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)

    preprocessor = AttritionPreprocessor()
    preprocessor.fit(train_frame)
    x_train, y_train = preprocessor.transform(train_frame)
    x_test, y_test = preprocessor.transform(test_frame)

    print(f"Loaded: {path}")
    print(f"Shape: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print("Attrition counts:")
    print(frame[TARGET_COLUMN].value_counts().to_string())
    print(f"Train rows: {len(train_idx)}, test rows: {len(test_idx)}")
    print(f"X_train: {x_train.shape}, X_test: {x_test.shape}")
    print(
        f"y_train positives: {int(y_train.sum())}, "
        f"y_test positives: {int(y_test.sum())}"
    )

    model = LogisticRegression(learning_rate=0.1, max_iterations=3_000)
    model.fit(x_train, y_train)
    test_predictions = model.predict(x_test)
    metrics = classification_metrics(y_test, test_predictions)
    print("Logistic regression (test set):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def main() -> None:
    run()


if __name__ == "__main__":
    main()