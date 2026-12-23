"""Binary classification metrics from scratch."""

from __future__ import annotations

import numpy as np


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Return [[tn, fp], [fn, tp]] for labels in {0, 1}."""
    _validate_label_pair(y_true, y_pred)
    true = np.asarray(y_true, dtype=np.int8)
    predicted = np.asarray(y_pred, dtype=np.int8)

    true_positive = int(np.sum((true == 1) & (predicted == 1)))
    true_negative = int(np.sum((true == 0) & (predicted == 0)))
    false_positive = int(np.sum((true == 0) & (predicted == 1)))
    false_negative = int(np.sum((true == 1) & (predicted == 0)))
    return np.array(
        [[true_negative, false_positive], [false_negative, true_positive]],
        dtype=np.int64,
    )


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    total = int(matrix.sum())
    if total == 0:
        return 0.0
    return float((matrix[0, 0] + matrix[1, 1]) / total)


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    denominator = matrix[1, 1] + matrix[0, 1]
    if denominator == 0:
        return 0.0
    return float(matrix[1, 1] / denominator)


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    denominator = matrix[1, 1] + matrix[1, 0]
    if denominator == 0:
        return 0.0
    return float(matrix[1, 1] / denominator)


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    precision_value = precision(y_true, y_pred)
    recall_value = recall(y_true, y_pred)
    denominator = precision_value + recall_value
    if denominator == 0.0:
        return 0.0
    return float(2.0 * precision_value * recall_value / denominator)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Convenience bundle for experiment logging."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def _validate_label_pair(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if true.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if true.size == 0:
        raise ValueError("label arrays must not be empty.")
    if not np.isin(true, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("labels must be binary (0 or 1).")