"""How each selected feature column is represented in the model matrix."""

from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "OverTime",
    "BusinessTravel",
)

_NUMERIC_SET = set(FEATURE_COLUMNS) - set(CATEGORICAL_FEATURE_COLUMNS)

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    column for column in FEATURE_COLUMNS if column in _NUMERIC_SET
)