"""Train models on a reproducible stratified holdout split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.core.splits import stratified_train_test_split_indices
from interpretable_ml_studio.problems.employee_attrition.constants import TARGET_COLUMN
from interpretable_ml_studio.problems.employee_attrition.hyperparameters import (
    DECISION_TREE_HYPERPARAMETERS,
    EVALUATION_HYPERPARAMETERS,
    LOGISTIC_HYPERPARAMETERS,
    DecisionTreeHyperparameters,
    EvaluationHyperparameters,
    LogisticHyperparameters,
)
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
)


@dataclass(frozen=True)
class HoldoutTrainingResult:
    preprocessor: AttritionPreprocessor
    logistic_model: LogisticRegression
    tree_model: DecisionTreeClassifier
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    train_indices: np.ndarray
    test_indices: np.ndarray


def split_holdout_frames(
    frame: pd.DataFrame,
    evaluation: EvaluationHyperparameters = EVALUATION_HYPERPARAMETERS,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Return train/test frames and the original-row indices for each split."""
    labels = frame[TARGET_COLUMN].to_numpy()
    train_idx, test_idx = stratified_train_test_split_indices(
        labels,
        test_ratio=evaluation.test_ratio,
        random_seed=evaluation.random_seed,
    )
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)
    return train_frame, test_frame, train_idx, test_idx


def holdout_test_row_indices(
    frame: pd.DataFrame,
    evaluation: EvaluationHyperparameters = EVALUATION_HYPERPARAMETERS,
) -> np.ndarray:
    """Original CSV row indices that belong to the standard holdout test set."""
    _, _, _, test_idx = split_holdout_frames(frame, evaluation)
    return test_idx


def train_attrition_holdout(
    frame: pd.DataFrame,
    *,
    evaluation: EvaluationHyperparameters = EVALUATION_HYPERPARAMETERS,
    logistic: LogisticHyperparameters = LOGISTIC_HYPERPARAMETERS,
    tree: DecisionTreeHyperparameters = DECISION_TREE_HYPERPARAMETERS,
) -> HoldoutTrainingResult:
    """Fit preprocessor and both models once on the shared stratified holdout."""
    train_frame, test_frame, train_idx, test_idx = split_holdout_frames(
        frame, evaluation
    )
    preprocessor = AttritionPreprocessor().fit(train_frame)
    train_features, train_labels = preprocessor.transform(train_frame)

    logistic_model = LogisticRegression(
        learning_rate=logistic.learning_rate,
        max_iterations=logistic.max_iterations,
    )
    logistic_model.fit(train_features, train_labels)

    tree_model = DecisionTreeClassifier(
        max_depth=tree.max_depth,
        min_samples_split=tree.min_samples_split,
    )
    tree_model.fit(train_features, train_labels)

    return HoldoutTrainingResult(
        preprocessor=preprocessor,
        logistic_model=logistic_model,
        tree_model=tree_model,
        train_frame=train_frame,
        test_frame=test_frame,
        train_indices=train_idx,
        test_indices=test_idx,
    )


def train_logistic_regression_holdout(
    frame: pd.DataFrame,
    test_ratio: float | None = None,
    random_seed: int | None = None,
    learning_rate: float | None = None,
    max_iterations: int | None = None,
) -> tuple[AttritionPreprocessor, LogisticRegression, pd.DataFrame, pd.DataFrame]:
    evaluation = _evaluation_override(test_ratio, random_seed)
    logistic = LogisticHyperparameters(
        learning_rate=(
            LOGISTIC_HYPERPARAMETERS.learning_rate
            if learning_rate is None
            else learning_rate
        ),
        max_iterations=(
            LOGISTIC_HYPERPARAMETERS.max_iterations
            if max_iterations is None
            else max_iterations
        ),
    )
    result = train_attrition_holdout(frame, evaluation=evaluation, logistic=logistic)
    return (
        result.preprocessor,
        result.logistic_model,
        result.train_frame,
        result.test_frame,
    )


def train_decision_tree_holdout(
    frame: pd.DataFrame,
    test_ratio: float | None = None,
    random_seed: int | None = None,
    max_depth: int | None = None,
    min_samples_split: int | None = None,
) -> tuple[AttritionPreprocessor, DecisionTreeClassifier, pd.DataFrame, pd.DataFrame]:
    evaluation = _evaluation_override(test_ratio, random_seed)
    tree = DecisionTreeHyperparameters(
        max_depth=(
            DECISION_TREE_HYPERPARAMETERS.max_depth if max_depth is None else max_depth
        ),
        min_samples_split=(
            DECISION_TREE_HYPERPARAMETERS.min_samples_split
            if min_samples_split is None
            else min_samples_split
        ),
    )
    result = train_attrition_holdout(frame, evaluation=evaluation, tree=tree)
    return (
        result.preprocessor,
        result.tree_model,
        result.train_frame,
        result.test_frame,
    )


def train_holdout_classifier(frame: pd.DataFrame, algorithm: str):
    """Return fitted preprocessor and model for the standard attrition holdout."""
    result = train_attrition_holdout(frame)
    if algorithm == "logistic_regression":
        return result.preprocessor, result.logistic_model
    if algorithm == "decision_tree":
        return result.preprocessor, result.tree_model
    raise ValueError(f"Unsupported algorithm: {algorithm!r}")


def _evaluation_override(
    test_ratio: float | None,
    random_seed: int | None,
) -> EvaluationHyperparameters:
    return EvaluationHyperparameters(
        test_ratio=(
            EVALUATION_HYPERPARAMETERS.test_ratio if test_ratio is None else test_ratio
        ),
        random_seed=(
            EVALUATION_HYPERPARAMETERS.random_seed
            if random_seed is None
            else random_seed
        ),
        fold_count=EVALUATION_HYPERPARAMETERS.fold_count,
    )
