"""Binary decision tree classifier with Gini impurity splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_NOT_FITTED_MESSAGE = "Call fit before prediction."


@dataclass
class _TreeNode:
    is_leaf: bool
    majority_class: int
    probability_positive: float
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None


class DecisionTreeClassifier:
    """Recursive binary tree for labels in {0, 1}."""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 10,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

        self._root: _TreeNode | None = None
        self._feature_importances: np.ndarray | None = None
        self._is_fitted = False

    @property
    def feature_importances_(self) -> np.ndarray:
        if not self._is_fitted or self._feature_importances is None:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return self._feature_importances.copy()

    def fit(self, features: np.ndarray, labels: np.ndarray) -> DecisionTreeClassifier:
        matrix, vector = _validate_training_arrays(features, labels)
        self._feature_importances = np.zeros(matrix.shape[1], dtype=np.float64)
        self._root = self._build_tree(
            matrix,
            vector,
            depth=0,
            sample_total=matrix.shape[0],
        )
        if self._feature_importances.sum() > 0.0:
            self._feature_importances /= self._feature_importances.sum()
        self._is_fitted = True
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return (probabilities >= 0.5).astype(np.int8)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = _validate_feature_matrix(features)
        if not self._is_fitted or self._root is None:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return np.array(
            [_predict_row(row, self._root) for row in matrix],
            dtype=np.float64,
        )

    def _build_tree(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        depth: int,
        sample_total: int,
    ) -> _TreeNode:
        positive_rate = float(np.mean(labels))
        majority_class = 1 if positive_rate >= 0.5 else 0

        if _should_make_leaf(labels, depth, self.max_depth, self.min_samples_split):
            return _make_leaf(majority_class, positive_rate)

        split = _find_best_split(features, labels)
        if split is None:
            return _make_leaf(majority_class, positive_rate)

        feature_index, threshold, left_mask = split
        left_labels = labels[left_mask]
        right_labels = labels[~left_mask]

        if left_labels.size == 0 or right_labels.size == 0:
            return _make_leaf(majority_class, positive_rate)

        parent_gini = _gini_impurity(labels)
        weighted_child_gini = (
            (left_labels.size / labels.size) * _gini_impurity(left_labels)
            + (right_labels.size / labels.size) * _gini_impurity(right_labels)
        )
        importance_gain = (
            (labels.size / sample_total) * (parent_gini - weighted_child_gini)
        )
        self._feature_importances[feature_index] += importance_gain

        left_child = self._build_tree(
            features[left_mask],
            left_labels,
            depth + 1,
            sample_total,
        )
        right_child = self._build_tree(
            features[~left_mask],
            right_labels,
            depth + 1,
            sample_total,
        )
        return _TreeNode(
            is_leaf=False,
            majority_class=majority_class,
            probability_positive=positive_rate,
            feature_index=feature_index,
            threshold=threshold,
            left=left_child,
            right=right_child,
        )


def _predict_row(row: np.ndarray, node: _TreeNode) -> float:
    current = node
    while not current.is_leaf:
        if current.feature_index is None or current.threshold is None:
            raise RuntimeError("Internal tree node is missing a split rule.")
        if current.left is None or current.right is None:
            raise RuntimeError("Internal tree node is missing a child.")
        if row[current.feature_index] <= current.threshold:
            current = current.left
        else:
            current = current.right
    return current.probability_positive


def _make_leaf(majority_class: int, probability_positive: float) -> _TreeNode:
    return _TreeNode(
        is_leaf=True,
        majority_class=majority_class,
        probability_positive=probability_positive,
    )


def _should_make_leaf(
    labels: np.ndarray,
    depth: int,
    max_depth: int,
    min_samples_split: int,
) -> bool:
    if depth >= max_depth:
        return True
    if labels.size < min_samples_split:
        return True
    if _gini_impurity(labels) == 0.0:
        return True
    return False


def _gini_impurity(labels: np.ndarray) -> float:
    if labels.size == 0:
        return 0.0
    positive_rate = float(np.mean(labels))
    return 2.0 * positive_rate * (1.0 - positive_rate)


def _find_best_split(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[int, float, np.ndarray] | None:
    sample_count, feature_count = features.shape
    parent_gini = _gini_impurity(labels)
    best_gain = 0.0
    best_split: tuple[int, float, np.ndarray] | None = None

    for feature_index in range(feature_count):
        column = features[:, feature_index]
        unique_values = np.unique(column)
        if unique_values.size == 1:
            continue

        thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0
        for threshold in thresholds:
            left_mask = column <= threshold
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue

            left_gini = _gini_impurity(labels[left_mask])
            right_gini = _gini_impurity(labels[right_mask])
            weighted_gini = (
                left_mask.sum() * left_gini + right_mask.sum() * right_gini
            ) / sample_count
            gain = parent_gini - weighted_gini
            if gain > best_gain:
                best_gain = gain
                best_split = (feature_index, float(threshold), left_mask)

    return best_split


def _validate_training_arrays(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = _validate_feature_matrix(features)
    vector = np.asarray(labels, dtype=np.int8).reshape(-1)
    if matrix.shape[0] != vector.size:
        raise ValueError("features and labels must have the same number of rows.")
    if not np.isin(vector, [0, 1]).all():
        raise ValueError("labels must be binary (0 or 1).")
    return matrix, vector


def _validate_feature_matrix(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("features must be a 2D array.")
    if matrix.shape[0] == 0:
        raise ValueError("features must contain at least one row.")
    return matrix