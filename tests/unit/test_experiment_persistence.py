from __future__ import annotations

from interpretable_ml_studio.application.experiment_persistence import (
    EMPLOYEE_ATTRITION_PROBLEM_ID,
    save_attrition_experiments,
)
from interpretable_ml_studio.infrastructure.repositories.experiment_repository import (
    InMemoryExperimentRepository,
)


def _sample_metrics() -> dict[str, float]:
    return {"accuracy": 0.85, "precision": 0.8, "recall": 0.7, "f1": 0.75}


def test_save_attrition_experiments_persists_four_records() -> None:
    repository = InMemoryExperimentRepository()

    saved_ids = save_attrition_experiments(
        repository,
        train_size=100,
        test_size=25,
        logistic_holdout_metrics=_sample_metrics(),
        tree_holdout_metrics=_sample_metrics(),
        logistic_cv_metrics=_sample_metrics(),
        tree_cv_metrics=_sample_metrics(),
        logistic_feature_insights=[("MonthlyIncome", 0.5)],
        tree_feature_insights=[("OverTime_Yes", 0.3)],
        fold_count=5,
    )

    assert saved_ids == [1, 2, 3, 4]
    assert len(repository.records) == 4

    holdout_logistic, holdout_tree, cv_logistic, cv_tree = repository.records

    assert holdout_logistic.problem_id == EMPLOYEE_ATTRITION_PROBLEM_ID
    assert holdout_logistic.algorithm == "logistic_regression"
    assert holdout_logistic.evaluation_type == "holdout_test"
    assert holdout_logistic.train_size == 100
    assert holdout_logistic.test_size == 25
    assert holdout_logistic.n_splits is None

    assert holdout_tree.algorithm == "decision_tree"
    assert holdout_tree.evaluation_type == "holdout_test"

    assert cv_logistic.evaluation_type == "k_fold_cv_mean"
    assert cv_logistic.n_splits == 5
    assert cv_logistic.train_size is None

    assert cv_tree.algorithm == "decision_tree"
    assert cv_tree.evaluation_type == "k_fold_cv_mean"
    assert cv_tree.n_splits == 5