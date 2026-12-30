"""Synthetic IBM-style attrition rows for fast unit tests."""

from __future__ import annotations

import pandas as pd

from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def build_tiny_attrition_frame(row_count: int) -> pd.DataFrame:
    if row_count < 4:
        raise ValueError("row_count must be at least 4 for holdout and CV tests.")

    rows: list[dict[str, object]] = []
    travel_levels = ("Travel_Rarely", "Non-Travel", "Travel_Frequently")
    for index in range(row_count):
        row = {column: 1 for column in FEATURE_COLUMNS}
        row["MonthlyIncome"] = 4000 + (index * 100)
        row["OverTime"] = "Yes" if index % 2 == 0 else "No"
        row["BusinessTravel"] = travel_levels[index % len(travel_levels)]
        row[TARGET_COLUMN] = "Yes" if index % 4 == 0 else "No"
        rows.append(row)
    return pd.DataFrame(rows)