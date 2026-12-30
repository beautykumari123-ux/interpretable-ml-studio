"""Structured content for human-readable experiment exports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from interpretable_ml_studio.problems.employee_attrition.hyperparameters import (
    DECISION_TREE_HYPERPARAMETERS,
    LOGISTIC_HYPERPARAMETERS,
)


@dataclass(frozen=True)
class ModelEvaluationSection:
    algorithm: str
    holdout_metrics: dict[str, float]
    cv_mean_metrics: dict[str, float]
    hyperparameters: dict[str, str]
    top_feature_insights: list[tuple[str, float]]


@dataclass(frozen=True)
class ExperimentReportData:
    generated_at_utc: str
    dataset_path: str
    dataset_rows: int
    attrition_yes_count: int
    attrition_no_count: int
    train_rows: int
    test_rows: int
    feature_count: int
    fold_count: int
    models: tuple[ModelEvaluationSection, ...]
    mysql_experiment_ids: tuple[int, ...]


def build_experiment_report(
    *,
    dataset_path: str,
    dataset_rows: int,
    attrition_yes_count: int,
    attrition_no_count: int,
    train_rows: int,
    test_rows: int,
    feature_count: int,
    fold_count: int,
    logistic_holdout_metrics: dict[str, float],
    tree_holdout_metrics: dict[str, float],
    logistic_cv_metrics: dict[str, float],
    tree_cv_metrics: dict[str, float],
    logistic_feature_insights: list[tuple[str, float]],
    tree_feature_insights: list[tuple[str, float]],
    mysql_experiment_ids: list[int] | None = None,
) -> ExperimentReportData:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return ExperimentReportData(
        generated_at_utc=timestamp,
        dataset_path=dataset_path,
        dataset_rows=dataset_rows,
        attrition_yes_count=attrition_yes_count,
        attrition_no_count=attrition_no_count,
        train_rows=train_rows,
        test_rows=test_rows,
        feature_count=feature_count,
        fold_count=fold_count,
        models=(
            ModelEvaluationSection(
                algorithm="Logistic Regression",
                holdout_metrics=logistic_holdout_metrics,
                cv_mean_metrics=logistic_cv_metrics,
                hyperparameters=LOGISTIC_HYPERPARAMETERS.as_report_dict(),
                top_feature_insights=logistic_feature_insights,
            ),
            ModelEvaluationSection(
                algorithm="Decision Tree",
                holdout_metrics=tree_holdout_metrics,
                cv_mean_metrics=tree_cv_metrics,
                hyperparameters=DECISION_TREE_HYPERPARAMETERS.as_report_dict(),
                top_feature_insights=tree_feature_insights,
            ),
        ),
        mysql_experiment_ids=tuple(mysql_experiment_ids or ()),
    )
