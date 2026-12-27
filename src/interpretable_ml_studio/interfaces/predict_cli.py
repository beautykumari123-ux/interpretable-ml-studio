"""CLI: predict Attrition Yes/No for one employee from the dataset or a JSON row."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interpretable_ml_studio.application.attrition_prediction import (
    predict_attrition_from_feature_dict,
    predict_attrition_from_features,
)
from interpretable_ml_studio.application.holdout_training import (
    train_decision_tree_holdout,
    train_logistic_regression_holdout,
)
from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_and_validate_employee_attrition_csv,
)
from interpretable_ml_studio.interfaces.main import default_dataset_path
from interpretable_ml_studio.problems.employee_attrition.constants import (
    EXPECTED_ROW_COUNT,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


def main(argv: list[str] | None = None) -> None:
    arguments = _parse_arguments(argv)
    frame = load_and_validate_employee_attrition_csv(
        arguments.dataset,
        required_columns=REQUIRED_COLUMNS,
        expected_row_count=EXPECTED_ROW_COUNT,
    )
    feature_rows = _load_feature_rows(arguments, frame)

    if arguments.algorithm == "logistic_regression":
        preprocessor, model, _, _ = train_logistic_regression_holdout(frame)
    else:
        preprocessor, model, _, _ = train_decision_tree_holdout(frame)

    predictions = predict_attrition_from_features(feature_rows, preprocessor, model)
    _print_predictions(feature_rows, predictions, show_actual=arguments.show_actual)


def predict_single_employee(
    features: dict[str, object],
    algorithm: str = "logistic_regression",
    dataset_path: Path | None = None,
):
    """Train on the standard holdout split and predict one employee."""
    frame = load_and_validate_employee_attrition_csv(
        dataset_path or default_dataset_path(),
        required_columns=REQUIRED_COLUMNS,
        expected_row_count=EXPECTED_ROW_COUNT,
    )
    if algorithm == "logistic_regression":
        preprocessor, model, _, _ = train_logistic_regression_holdout(frame)
    else:
        preprocessor, model, _, _ = train_decision_tree_holdout(frame)
    return predict_attrition_from_feature_dict(features, preprocessor, model)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict employee attrition (Yes/No) from feature inputs.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_dataset_path(),
        help="Path to the IBM HR CSV.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("logistic_regression", "decision_tree"),
        default="logistic_regression",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--row-index",
        type=int,
        help="Predict using one row from the CSV by zero-based index.",
    )
    source.add_argument(
        "--features-json",
        type=Path,
        help="JSON file with one object containing the 18 feature fields.",
    )
    parser.add_argument(
        "--show-actual",
        action="store_true",
        help="Print actual Attrition when --row-index is used.",
    )
    return parser.parse_args(argv)


def _load_feature_rows(
    arguments: argparse.Namespace,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if arguments.row_index is not None:
        if arguments.row_index < 0 or arguments.row_index >= len(frame):
            raise ValueError(f"row-index must be between 0 and {len(frame) - 1}.")
        row = frame.iloc[[arguments.row_index]].copy()
        if not arguments.show_actual:
            row = row[list(FEATURE_COLUMNS)]
        return row.reset_index(drop=True)

    payload = json.loads(arguments.features_json.read_text(encoding="utf-8"))
    return pd.DataFrame([payload])


def _print_predictions(
    feature_rows: pd.DataFrame,
    predictions,
    *,
    show_actual: bool,
) -> None:
    for index, prediction in enumerate(predictions):
        print(f"Row {index}")
        print(f"  Prediction: {prediction.label}")
        print(f"  P(Yes): {prediction.probability_yes:.4f}")
        print(f"  P(No):  {prediction.probability_no:.4f}")
        if show_actual and TARGET_COLUMN in feature_rows.columns:
            actual = feature_rows.iloc[index][TARGET_COLUMN]
            print(f"  Actual:     {actual}")


if __name__ == "__main__":
    main()