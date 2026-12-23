import numpy as np
import pytest

from interpretable_ml_studio.core.metrics import accuracy
from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier


def test_decision_tree_learns_simple_partition() -> None:
    features = np.array(
        [
            [0.1, 1.0],
            [0.2, 1.0],
            [0.9, 0.0],
            [0.8, 0.0],
        ]
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int8)

    model = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
    model.fit(features, labels)
    predictions = model.predict(features)

    assert accuracy(labels, predictions) == 1.0


def test_feature_importances_sum_to_one_when_tree_splits() -> None:
    features = np.array([[0.0], [0.1], [1.0], [1.1]])
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    model = DecisionTreeClassifier(max_depth=2, min_samples_split=2).fit(
        features, labels
    )
    importances = model.feature_importances_
    assert importances.shape == (1,)
    assert np.isclose(importances.sum(), 1.0)


def test_predict_without_fit_raises() -> None:
    model = DecisionTreeClassifier()
    with pytest.raises(RuntimeError, match="Call fit before prediction"):
        model.predict(np.array([[0.0, 1.0]]))