"""Predict Yes/No attrition for feature inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from interpretable_ml_studio.problems.employee_attrition.constants import (
    ATTRITION_NO,
    ATTRITION_YES,
)
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
)


class AttritionClassifier(Protocol):
    def predict(self, features: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class AttritionPrediction:
    label: str
    probability_yes: float

    @property
    def probability_no(self) -> float:
        return 1.0 - self.probability_yes


def predict_attrition_from_features(
    feature_rows: pd.DataFrame,
    preprocessor: AttritionPreprocessor,
    classifier: AttritionClassifier,
    threshold: float = 0.5,
) -> list[AttritionPrediction]:
    """Return Yes/No labels and P(Yes) for each input row."""
    feature_matrix = preprocessor.transform_features(feature_rows)
    probabilities = classifier.predict_proba(feature_matrix)
    if threshold == 0.5:
        predicted_classes = classifier.predict(feature_matrix)
    else:
        predicted_classes = (probabilities >= threshold).astype(np.int8)

    return [
        _to_prediction(
            probability_yes=float(probability),
            predicted_class=int(label),
        )
        for probability, label in zip(probabilities, predicted_classes, strict=True)
    ]


def predict_attrition_from_feature_dict(
    features: dict[str, object],
    preprocessor: AttritionPreprocessor,
    classifier: AttritionClassifier,
    threshold: float = 0.5,
) -> AttritionPrediction:
    """Predict attrition for a single employee described by feature values."""
    frame = pd.DataFrame([features])
    return predict_attrition_from_features(
        frame,
        preprocessor,
        classifier,
        threshold=threshold,
    )[0]


def _to_prediction(
    *,
    probability_yes: float,
    predicted_class: int,
) -> AttritionPrediction:
    label = ATTRITION_YES if predicted_class == 1 else ATTRITION_NO
    return AttritionPrediction(label=label, probability_yes=probability_yes)