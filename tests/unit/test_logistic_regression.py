import numpy as np
import pytest

from interpretable_ml_studio.core.metrics import accuracy
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression


def test_logistic_regression_learns_linearly_separable_data() -> None:
    features = np.array(
        [
            [2.0, 0.5],
            [1.5, 1.0],
            [-1.0, -0.5],
            [-2.0, -1.0],
        ]
    )
    labels = np.array([1, 1, 0, 0], dtype=np.int8)

    model = LogisticRegression(learning_rate=0.25, max_iterations=5_000)
    model.fit(features, labels)
    predictions = model.predict(features)

    assert accuracy(labels, predictions) == 1.0


def test_predict_without_fit_raises() -> None:
    model = LogisticRegression()
    with pytest.raises(RuntimeError, match="Call fit before prediction"):
        model.predict(np.array([[0.0, 1.0]]))


def test_predict_proba_returns_values_between_zero_and_one() -> None:
    features = np.array([[0.0, 0.0], [1.0, -1.0]])
    labels = np.array([0, 1], dtype=np.int8)
    model = LogisticRegression(learning_rate=0.1, max_iterations=500).fit(
        features, labels
    )
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (2,)
    assert np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)