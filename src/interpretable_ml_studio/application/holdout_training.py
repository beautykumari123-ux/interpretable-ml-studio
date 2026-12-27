"""Train models on a reproducible holdout split."""

from __future__ import annotations

import pandas as pd

from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.core.splits import train_test_split_indices
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
)

LogisticHoldoutModel = tuple[
    AttritionPreprocessor,
    LogisticRegression,
    pd.DataFrame,
    pd.DataFrame,
]
TreeHoldoutModel = tuple[
    AttritionPreprocessor,
    DecisionTreeClassifier,
    pd.DataFrame,
    pd.DataFrame,
]


def train_logistic_regression_holdout(
    frame: pd.DataFrame,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    learning_rate: float = 0.1,
    max_iterations: int = 3_000,
) -> LogisticHoldoutModel:
    train_frame, test_frame = _holdout_frames(frame, test_ratio, random_seed)
    preprocessor = AttritionPreprocessor().fit(train_frame)
    train_features, train_labels = preprocessor.transform(train_frame)
    model = LogisticRegression(
        learning_rate=learning_rate,
        max_iterations=max_iterations,
    )
    model.fit(train_features, train_labels)
    return preprocessor, model, train_frame, test_frame


def train_decision_tree_holdout(
    frame: pd.DataFrame,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    max_depth: int = 5,
    min_samples_split: int = 10,
) -> TreeHoldoutModel:
    train_frame, test_frame = _holdout_frames(frame, test_ratio, random_seed)
    preprocessor = AttritionPreprocessor().fit(train_frame)
    train_features, train_labels = preprocessor.transform(train_frame)
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
    )
    model.fit(train_features, train_labels)
    return preprocessor, model, train_frame, test_frame


def train_holdout_classifier(frame: pd.DataFrame, algorithm: str):
    """Return fitted preprocessor and model for the standard attrition holdout."""
    if algorithm == "logistic_regression":
        preprocessor, model, _, _ = train_logistic_regression_holdout(frame)
        return preprocessor, model
    if algorithm == "decision_tree":
        preprocessor, model, _, _ = train_decision_tree_holdout(frame)
        return preprocessor, model
    raise ValueError(f"Unsupported algorithm: {algorithm!r}")


def _holdout_frames(
    frame: pd.DataFrame,
    test_ratio: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_idx, test_idx = train_test_split_indices(
        n_samples=len(frame),
        test_ratio=test_ratio,
        random_seed=random_seed,
    )
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)
    return train_frame, test_frame