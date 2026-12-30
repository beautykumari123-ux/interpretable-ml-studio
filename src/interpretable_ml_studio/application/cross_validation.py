"""K-fold evaluation workflows over the attrition dataset."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from interpretable_ml_studio.core.metrics import classification_metrics
from interpretable_ml_studio.core.splits import stratified_k_fold_indices
from interpretable_ml_studio.problems.employee_attrition.constants import TARGET_COLUMN
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
)


class BinaryClassifier(Protocol):
    def fit(self, features: np.ndarray, labels: np.ndarray): ...

    def predict(self, features: np.ndarray) -> np.ndarray: ...


ClassifierFactory = Callable[[], BinaryClassifier]


def k_fold_mean_metrics(
    frame: pd.DataFrame,
    classifier_factory: ClassifierFactory,
    n_splits: int = 5,
    random_seed: int = 42,
) -> dict[str, float]:
    """Run stratified K-fold CV; return mean classification metrics across folds."""
    labels = frame[TARGET_COLUMN].to_numpy()
    folds = stratified_k_fold_indices(
        labels=labels,
        n_splits=n_splits,
        random_seed=random_seed,
    )
    fold_metrics: list[dict[str, float]] = []
    for train_indices, validation_indices in folds:
        fold_metrics.append(
            _evaluate_single_fold(
                frame=frame,
                train_indices=train_indices,
                validation_indices=validation_indices,
                classifier_factory=classifier_factory,
            )
        )
    return _average_metric_dicts(fold_metrics)


def _evaluate_single_fold(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    classifier_factory: ClassifierFactory,
) -> dict[str, float]:
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    validation_frame = frame.iloc[validation_indices].reset_index(drop=True)

    preprocessor = AttritionPreprocessor()
    preprocessor.fit(train_frame)
    train_features, train_labels = preprocessor.transform(train_frame)
    validation_features, validation_labels = preprocessor.transform(validation_frame)

    classifier = classifier_factory()
    classifier.fit(train_features, train_labels)
    validation_predictions = classifier.predict(validation_features)
    return classification_metrics(validation_labels, validation_predictions)


def _average_metric_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot average metrics from zero folds.")
    metric_names = rows[0].keys()
    return {
        name: float(np.mean([row[name] for row in rows]))
        for name in metric_names
    }
