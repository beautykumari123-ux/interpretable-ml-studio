import pandas as pd

from interpretable_ml_studio.application.attrition_prediction import (
    predict_attrition_from_feature_dict,
    predict_attrition_from_features,
)
from interpretable_ml_studio.core.models.logistic_regression import LogisticRegression
from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    AttritionPreprocessor,
)


def _training_frame() -> pd.DataFrame:
    rows = []
    for index in range(8):
        row = {column: 1 for column in FEATURE_COLUMNS}
        row.update(
            {
                "MonthlyIncome": 4000 + index * 200,
                "OverTime": "Yes" if index % 2 == 0 else "No",
                "BusinessTravel": "Travel_Rarely",
                TARGET_COLUMN: "Yes" if index % 4 == 0 else "No",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_transform_features_does_not_require_target_column() -> None:
    frame = _training_frame()
    preprocessor = AttritionPreprocessor().fit(frame)
    features_only = frame[list(FEATURE_COLUMNS)].iloc[:2]
    matrix = preprocessor.transform_features(features_only)
    assert matrix.shape[0] == 2
    assert matrix.shape[1] == len(preprocessor.feature_names)


def test_predict_attrition_returns_yes_or_no_label() -> None:
    frame = _training_frame()
    preprocessor = AttritionPreprocessor().fit(frame)
    train_x, train_y = preprocessor.transform(frame)
    model = LogisticRegression(learning_rate=0.2, max_iterations=2_000).fit(
        train_x, train_y
    )
    query = frame[list(FEATURE_COLUMNS)].iloc[[0]]
    prediction = predict_attrition_from_features(query, preprocessor, model)[0]
    assert prediction.label in {"Yes", "No"}
    assert 0.0 <= prediction.probability_yes <= 1.0


def test_predict_attrition_from_feature_dict() -> None:
    frame = _training_frame()
    preprocessor = AttritionPreprocessor().fit(frame)
    train_x, train_y = preprocessor.transform(frame)
    model = LogisticRegression(learning_rate=0.2, max_iterations=2_000).fit(
        train_x, train_y
    )
    feature_dict = frame.iloc[0][list(FEATURE_COLUMNS)].to_dict()
    prediction = predict_attrition_from_feature_dict(
        feature_dict,
        preprocessor,
        model,
    )
    assert prediction.label in {"Yes", "No"}