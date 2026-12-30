from __future__ import annotations

import pytest

from interpretable_ml_studio.application.holdout_training import (
    train_decision_tree_holdout,
    train_holdout_classifier,
    train_logistic_regression_holdout,
)
from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from tests.unit.support.attrition_frames import build_tiny_attrition_frame


def test_logistic_holdout_partitions_rows_and_predicts_on_holdout_test() -> None:
    frame = build_tiny_attrition_frame(row_count=20)
    preprocessor, model, train_frame, test_frame = train_logistic_regression_holdout(
        frame,
        test_ratio=0.2,
        random_seed=42,
        max_iterations=100,
    )

    assert len(train_frame) == 16
    assert len(test_frame) == 4
    assert isinstance(model, LogisticRegression)

    # Preprocessor fit on train only must still encode the held-out rows.
    _, test_labels = preprocessor.transform(test_frame)
    test_features = preprocessor.transform_features(test_frame)
    predictions = model.predict(test_features)
    assert predictions.shape == (len(test_frame),)
    assert test_features.shape[1] == len(preprocessor.feature_names)
    assert len(test_labels) == len(test_frame)


def test_decision_tree_holdout_returns_fitted_model() -> None:
    frame = build_tiny_attrition_frame(row_count=15)
    preprocessor, model, train_frame, test_frame = train_decision_tree_holdout(
        frame,
        test_ratio=0.2,
        random_seed=7,
    )

    assert len(train_frame) + len(test_frame) == len(frame)
    assert isinstance(model, DecisionTreeClassifier)
    test_features, test_labels = preprocessor.transform(test_frame)
    assert model.predict(test_features).shape == test_labels.shape


def test_train_holdout_classifier_supports_both_algorithms() -> None:
    frame = build_tiny_attrition_frame(row_count=12)

    logistic_preprocessor, logistic_model = train_holdout_classifier(
        frame, "logistic_regression"
    )
    tree_preprocessor, tree_model = train_holdout_classifier(frame, "decision_tree")

    assert logistic_preprocessor.feature_names == tree_preprocessor.feature_names
    assert isinstance(logistic_model, LogisticRegression)
    assert isinstance(tree_model, DecisionTreeClassifier)


def test_train_holdout_classifier_rejects_unknown_algorithm() -> None:
    frame = build_tiny_attrition_frame(row_count=10)
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        train_holdout_classifier(frame, "random_forest")