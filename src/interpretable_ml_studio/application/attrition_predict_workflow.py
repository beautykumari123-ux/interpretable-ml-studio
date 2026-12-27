"""Train on holdout split and predict attrition for prepared feature rows."""

from __future__ import annotations

import pandas as pd

from interpretable_ml_studio.application.attrition_prediction import (
    AttritionPrediction,
    predict_attrition_from_features,
)
from interpretable_ml_studio.application.holdout_training import train_holdout_classifier


def predict_attrition_holdout(
    dataset_frame: pd.DataFrame,
    feature_rows: pd.DataFrame,
    algorithm: str,
) -> list[AttritionPrediction]:
    preprocessor, model = train_holdout_classifier(dataset_frame, algorithm)
    return predict_attrition_from_features(feature_rows, preprocessor, model)