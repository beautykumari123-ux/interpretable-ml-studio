"""CLI: predict Attrition Yes/No for one employee from the dataset or a JSON row."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from interpretable_ml_studio.application.attrition_predict_workflow import (
    predict_attrition_holdout,
)
from interpretable_ml_studio.application.attrition_prediction import (
    predict_attrition_from_feature_dict,
)
from interpretable_ml_studio.application.employee_feature_input import (
    feature_rows_from_interactive_prompt,
    feature_rows_from_json_file,
    feature_rows_from_row_index,
    validate_feature_dict,
)
from interpretable_ml_studio.application.holdout_training import (
    holdout_test_row_indices,
    train_holdout_classifier,
)
from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_and_validate_employee_attrition_csv,
)
from interpretable_ml_studio.interfaces.main import default_dataset_path
from interpretable_ml_studio.problems.employee_attrition.constants import (
    EXPECTED_ROW_COUNT,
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
    feature_rows = _resolve_feature_rows(arguments, frame)
    predictions = predict_attrition_holdout(
        frame, feature_rows, arguments.algorithm
    )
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
    preprocessor, model = train_holdout_classifier(frame, algorithm)
    validated = validate_feature_dict(features)
    return predict_attrition_from_feature_dict(validated, preprocessor, model)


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
        help=(
            "Predict using one holdout-test CSV row (zero-based original index). "
            "Training-split indices are rejected so --show-actual stays fair."
        ),
    )
    source.add_argument(
        "--features-json",
        type=Path,
        help="JSON file with one object containing the 18 feature fields.",
    )
    source.add_argument(
        "--interactive",
        action="store_true",
        help="Type the 18 feature values at prompts (uses CSV for allowed categories).",
    )
    parser.add_argument(
        "--show-actual",
        action="store_true",
        help="Print actual Attrition when --row-index is used.",
    )
    return parser.parse_args(argv)


def _resolve_feature_rows(
    arguments: argparse.Namespace,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    if arguments.row_index is not None:
        return feature_rows_from_row_index(
            frame,
            arguments.row_index,
            include_target=arguments.show_actual,
            allowed_indices=holdout_test_row_indices(frame),
        )
    if arguments.features_json is not None:
        return feature_rows_from_json_file(arguments.features_json)
    if arguments.interactive:
        return feature_rows_from_interactive_prompt(frame)
    raise RuntimeError("No feature input source selected.")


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
