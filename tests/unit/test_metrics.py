import numpy as np

from interpretable_ml_studio.core.metrics import (
    accuracy,
    classification_metrics,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)


def test_confusion_matrix_hand_example() -> None:
    y_true = np.array([1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1])
    matrix = confusion_matrix(y_true, y_pred)
    np.testing.assert_array_equal(matrix, np.array([[1, 1], [1, 2]]))


def test_metrics_hand_example() -> None:
    y_true = np.array([1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1])
    assert accuracy(y_true, y_pred) == 0.6
    assert precision(y_true, y_pred) == 2 / 3
    assert recall(y_true, y_pred) == 2 / 3
    assert f1_score(y_true, y_pred) == 2 / 3


def test_classification_metrics_bundle_keys() -> None:
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    metrics = classification_metrics(y_true, y_pred)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}