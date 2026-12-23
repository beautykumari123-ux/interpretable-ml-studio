"""Build and save experiment records from training outputs."""

from __future__ import annotations

from interpretable_ml_studio.application.experiment_record import ExperimentRecord
from interpretable_ml_studio.infrastructure.repositories.experiment_repository import (
    ExperimentRepository,
)

EMPLOYEE_ATTRITION_PROBLEM_ID = "employee_attrition"


def save_attrition_experiments(
    repository: ExperimentRepository,
    *,
    train_size: int,
    test_size: int,
    logistic_holdout_metrics: dict[str, float],
    tree_holdout_metrics: dict[str, float],
    logistic_cv_metrics: dict[str, float],
    tree_cv_metrics: dict[str, float],
    logistic_feature_insights: list[tuple[str, float]],
    tree_feature_insights: list[tuple[str, float]],
    fold_count: int,
) -> list[int]:
    repository.ensure_schema()
    saved_ids: list[int] = []

    saved_ids.append(
        repository.save(
            ExperimentRecord(
                problem_id=EMPLOYEE_ATTRITION_PROBLEM_ID,
                algorithm="logistic_regression",
                evaluation_type="holdout_test",
                hyperparameters={
                    "learning_rate": "0.1",
                    "max_iterations": "3000",
                },
                metrics=logistic_holdout_metrics,
                feature_insights=logistic_feature_insights,
                train_size=train_size,
                test_size=test_size,
            )
        )
    )
    saved_ids.append(
        repository.save(
            ExperimentRecord(
                problem_id=EMPLOYEE_ATTRITION_PROBLEM_ID,
                algorithm="decision_tree",
                evaluation_type="holdout_test",
                hyperparameters={
                    "max_depth": "5",
                    "min_samples_split": "10",
                },
                metrics=tree_holdout_metrics,
                feature_insights=tree_feature_insights,
                train_size=train_size,
                test_size=test_size,
            )
        )
    )
    saved_ids.append(
        repository.save(
            ExperimentRecord(
                problem_id=EMPLOYEE_ATTRITION_PROBLEM_ID,
                algorithm="logistic_regression",
                evaluation_type="k_fold_cv_mean",
                hyperparameters={
                    "learning_rate": "0.1",
                    "max_iterations": "3000",
                },
                metrics=logistic_cv_metrics,
                n_splits=fold_count,
            )
        )
    )
    saved_ids.append(
        repository.save(
            ExperimentRecord(
                problem_id=EMPLOYEE_ATTRITION_PROBLEM_ID,
                algorithm="decision_tree",
                evaluation_type="k_fold_cv_mean",
                hyperparameters={
                    "max_depth": "5",
                    "min_samples_split": "10",
                },
                metrics=tree_cv_metrics,
                n_splits=fold_count,
            )
        )
    )
    return saved_ids