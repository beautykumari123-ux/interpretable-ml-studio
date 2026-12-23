"""Binary logistic regression trained with batch gradient descent."""

from __future__ import annotations

import numpy as np

_NOT_FITTED_MESSAGE = "Call fit before prediction."


class LogisticRegression:
    """Sigmoid linear model for labels in {0, 1}."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iterations: int = 2_000,
        tolerance: float = 1e-6,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

        self._weights: np.ndarray | None = None
        self._bias: float = 0.0
        self._is_fitted = False

    @property
    def coef_(self) -> np.ndarray:
        if not self._is_fitted or self._weights is None:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return self._weights.copy()

    @property
    def intercept_(self) -> float:
        if not self._is_fitted:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return self._bias

    def fit(self, features: np.ndarray, labels: np.ndarray) -> LogisticRegression:
        matrix, vector = _validate_training_arrays(features, labels)
        sample_count, feature_count = matrix.shape

        weights = np.zeros(feature_count, dtype=np.float64)
        bias = 0.0

        for _ in range(self.max_iterations):
            probabilities = _sigmoid(matrix @ weights + bias)
            error = probabilities - vector

            weight_gradient = (matrix.T @ error) / sample_count
            bias_gradient = float(np.mean(error))

            weights -= self.learning_rate * weight_gradient
            bias -= self.learning_rate * bias_gradient

            gradient_size = float(
                np.linalg.norm(weight_gradient) + abs(bias_gradient)
            )
            if gradient_size < self.tolerance:
                break

        self._weights = weights
        self._bias = bias
        self._is_fitted = True
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = _validate_feature_matrix(features)
        if not self._is_fitted or self._weights is None:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return _sigmoid(matrix @ self._weights + self._bias)

    def predict(self, features: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probabilities = self.predict_proba(features)
        return (probabilities >= threshold).astype(np.int8)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    stable_values = np.clip(values, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-stable_values))


def _validate_training_arrays(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = _validate_feature_matrix(features)
    vector = np.asarray(labels, dtype=np.float64).reshape(-1)
    if matrix.shape[0] != vector.size:
        raise ValueError("features and labels must have the same number of rows.")
    if not np.isin(vector, [0.0, 1.0]).all():
        raise ValueError("labels must be binary (0 or 1).")
    return matrix, vector


def _validate_feature_matrix(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("features must be a 2D array.")
    if matrix.shape[0] == 0:
        raise ValueError("features must contain at least one row.")
    return matrix