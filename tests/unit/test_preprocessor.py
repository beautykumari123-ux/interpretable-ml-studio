import numpy as np
import pandas as pd
import pytest

from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.preprocessor import (
    UNKNOWN_CATEGORY_LEVEL,
    AttritionPreprocessor,
)


def _minimal_attrition_frame() -> pd.DataFrame:
    row = {column: 1 for column in FEATURE_COLUMNS}
    row.update(
        {
            "MonthlyIncome": 5000,
            "OverTime": "Yes",
            "BusinessTravel": "Travel_Rarely",
            TARGET_COLUMN: "No",
        }
    )
    second = dict(row)
    second[TARGET_COLUMN] = "Yes"
    second["MonthlyIncome"] = 7000
    second["OverTime"] = "No"
    second["BusinessTravel"] = "Non-Travel"
    return pd.DataFrame([row, second])


def test_fit_transform_returns_expected_shapes() -> None:
    frame = _minimal_attrition_frame()
    preprocessor = AttritionPreprocessor()
    features, labels = preprocessor.fit_transform(frame)

    assert features.shape[0] == 2
    assert features.shape[1] == len(preprocessor.feature_names)
    assert features.dtype == np.float64
    np.testing.assert_array_equal(labels, np.array([0, 1], dtype=np.int8))


def test_transform_without_fit_raises() -> None:
    frame = _minimal_attrition_frame()
    preprocessor = AttritionPreprocessor()
    with pytest.raises(RuntimeError, match="Call fit before transform"):
        preprocessor.transform(frame)


def test_transform_maps_unknown_category_to_unknown_bucket() -> None:
    frame = _minimal_attrition_frame()
    preprocessor = AttritionPreprocessor().fit(frame.iloc[:1])

    bad = frame.iloc[:1].copy()
    bad.loc[:, "BusinessTravel"] = "Unknown_Travel"
    features = preprocessor.transform_features(bad)
    unknown_index = preprocessor.feature_names.index(
        f"BusinessTravel_{UNKNOWN_CATEGORY_LEVEL}"
    )
    assert features[0, unknown_index] == 1.0


def test_one_hot_drops_reference_level() -> None:
    frame = _minimal_attrition_frame()
    preprocessor = AttritionPreprocessor().fit(frame)
    # Sorted OverTime levels: No, Yes → drop No, keep Yes + __unknown__
    assert "OverTime_No" not in preprocessor.feature_names
    assert "OverTime_Yes" in preprocessor.feature_names
    assert f"OverTime_{UNKNOWN_CATEGORY_LEVEL}" in preprocessor.feature_names


def test_numeric_columns_are_standardized_on_training_data() -> None:
    frame = _minimal_attrition_frame()
    preprocessor = AttritionPreprocessor()
    features, _ = preprocessor.fit_transform(frame)

    income_index = preprocessor.feature_names.index("MonthlyIncome")
    income_values = features[:, income_index]
    assert np.isclose(income_values.mean(), 0.0, atol=1e-7)
    assert np.isclose(income_values.std(ddof=0), 1.0, atol=1e-7)


def test_non_finite_numeric_values_are_rejected() -> None:
    frame = _minimal_attrition_frame()
    frame.loc[0, "MonthlyIncome"] = np.nan
    preprocessor = AttritionPreprocessor()
    with pytest.raises(ValueError, match="non-finite"):
        preprocessor.fit(frame)
