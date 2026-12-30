"""Training CLI: holdout evaluation, stratified CV, MySQL persistence, reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from interpretable_ml_studio.application.cross_validation import k_fold_mean_metrics
from interpretable_ml_studio.application.experiment_persistence import (
    save_attrition_experiments,
)
from interpretable_ml_studio.application.experiment_report import build_experiment_report
from interpretable_ml_studio.application.holdout_training import train_attrition_holdout
from interpretable_ml_studio.core.metrics import classification_metrics
from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.infrastructure.dataset_loader import (
    load_and_validate_employee_attrition_csv,
)
from interpretable_ml_studio.infrastructure.report_writers.experiment_report_writer import (
    write_experiment_reports,
)
from interpretable_ml_studio.infrastructure.repositories.experiment_repository import (
    create_experiment_repository,
)
from interpretable_ml_studio.problems.employee_attrition.constants import (
    DATASET_FILENAME,
    EXPECTED_ROW_COUNT,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.hyperparameters import (
    DECISION_TREE_HYPERPARAMETERS,
    EVALUATION_HYPERPARAMETERS,
    LOGISTIC_HYPERPARAMETERS,
)


def _print_test_metrics(
    model_name: str,
    y_true,
    y_pred,
) -> None:
    metrics = classification_metrics(y_true, y_pred)
    print(f"{model_name} (test set):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def _print_mean_metrics(model_name: str, metrics: dict[str, float], fold_count: int) -> None:
    print(f"{model_name} ({fold_count}-fold CV mean):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def _top_feature_importances(
    feature_names: list[str],
    importances,
    limit: int,
) -> list[tuple[str, float]]:
    pairs = list(zip(feature_names, importances, strict=True))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs[:limit]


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
    holdout = train_attrition_holdout(frame)
    x_train, y_train = holdout.preprocessor.transform(holdout.train_frame)
    x_test, y_test = holdout.preprocessor.transform(holdout.test_frame)

    print(f"Loaded: {path}")
    print(f"Shape: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print("Attrition counts:")
    print(frame[TARGET_COLUMN].value_counts().to_string())
    print(
        f"Train rows: {len(holdout.train_indices)}, "
        f"test rows: {len(holdout.test_indices)}"
    )
    print(f"X_train: {x_train.shape}, X_test: {x_test.shape}")
    print(
        f"y_train positives: {int(y_train.sum())}, "
        f"y_test positives: {int(y_test.sum())}"
    )

    logistic_test_predictions = holdout.logistic_model.predict(x_test)
    logistic_holdout_metrics = classification_metrics(y_test, logistic_test_predictions)
    _print_test_metrics("Logistic regression", y_test, logistic_test_predictions)

    tree_test_predictions = holdout.tree_model.predict(x_test)
    tree_holdout_metrics = classification_metrics(y_test, tree_test_predictions)
    _print_test_metrics("Decision tree", y_test, tree_test_predictions)

    top_importances = _top_feature_importances(
        holdout.preprocessor.feature_names,
        holdout.tree_model.feature_importances_,
        limit=5,
    )
    print("Top decision-tree importances:")
    for name, score in top_importances:
        print(f"  {name}: {score:.4f}")

    top_coefficients = _top_feature_importances(
        holdout.preprocessor.feature_names,
        np.abs(holdout.logistic_model.coef_),
        limit=5,
    )
    print("Top logistic regression |coefficients|:")
    for name, score in top_coefficients:
        print(f"  {name}: {score:.4f}")

    fold_count = EVALUATION_HYPERPARAMETERS.fold_count
    logistic_cv = k_fold_mean_metrics(
        holdout.train_frame,
        classifier_factory=lambda: LogisticRegression(
            learning_rate=LOGISTIC_HYPERPARAMETERS.learning_rate,
            max_iterations=LOGISTIC_HYPERPARAMETERS.max_iterations,
        ),
        n_splits=fold_count,
        random_seed=EVALUATION_HYPERPARAMETERS.random_seed,
    )
    tree_cv = k_fold_mean_metrics(
        holdout.train_frame,
        classifier_factory=lambda: DecisionTreeClassifier(
            max_depth=DECISION_TREE_HYPERPARAMETERS.max_depth,
            min_samples_split=DECISION_TREE_HYPERPARAMETERS.min_samples_split,
        ),
        n_splits=fold_count,
        random_seed=EVALUATION_HYPERPARAMETERS.random_seed,
    )
    print()
    _print_mean_metrics("Logistic regression", logistic_cv, fold_count)
    _print_mean_metrics("Decision tree", tree_cv, fold_count)

    experiment_ids = _try_persist_experiments(
        train_size=len(holdout.train_indices),
        test_size=len(holdout.test_indices),
        logistic_holdout_metrics=logistic_holdout_metrics,
        tree_holdout_metrics=tree_holdout_metrics,
        logistic_cv_metrics=logistic_cv,
        tree_cv_metrics=tree_cv,
        logistic_feature_insights=top_coefficients,
        tree_feature_insights=top_importances,
        fold_count=fold_count,
    )

    attrition_counts = frame[TARGET_COLUMN].value_counts()
    report = build_experiment_report(
        dataset_path=str(path),
        dataset_rows=frame.shape[0],
        attrition_yes_count=int(attrition_counts.get("Yes", 0)),
        attrition_no_count=int(attrition_counts.get("No", 0)),
        train_rows=len(holdout.train_indices),
        test_rows=len(holdout.test_indices),
        feature_count=x_train.shape[1],
        fold_count=fold_count,
        logistic_holdout_metrics=logistic_holdout_metrics,
        tree_holdout_metrics=tree_holdout_metrics,
        logistic_cv_metrics=logistic_cv,
        tree_cv_metrics=tree_cv,
        logistic_feature_insights=top_coefficients,
        tree_feature_insights=top_importances,
        mysql_experiment_ids=experiment_ids,
    )
    reports_directory = default_dataset_path().parents[2] / "reports"
    markdown_path, html_path = write_experiment_reports(report, reports_directory)
    print(f"\nReport: {markdown_path}")
    print(f"Report: {html_path}")
    print(f"Report (latest): {reports_directory / 'latest_report.html'}")


def _try_persist_experiments(**kwargs) -> list[int] | None:
    repository = create_experiment_repository()
    if repository is None:
        print(
            "\nMySQL: skipped (set MYSQL_DATABASE in .env — see docs/MYSQL_SETUP.md)."
        )
        return None
    try:
        experiment_ids = save_attrition_experiments(repository, **kwargs)
    except Exception as error:
        print(f"\nMySQL: failed to save experiments ({error}).")
        return None
    print(f"\nMySQL: saved experiments with ids {experiment_ids}.")
    return experiment_ids


def main() -> None:
    run()


if __name__ == "__main__":
    main()
