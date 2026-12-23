from __future__ import annotations

import pandas as pd

from interpretable_ml_studio.application.cross_validation import k_fold_mean_metrics
from interpretable_ml_studio.core.models.decision_tree import DecisionTreeClassifier
from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _build_tiny_attrition_frame(row_count: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(row_count):
        row = {column: 1 for column in FEATURE_COLUMNS}
        row["MonthlyIncome"] = 4000 + (index * 100)
        row["OverTime"] = "Yes" if index % 2 == 0 else "No"
        row["BusinessTravel"] = "Travel_Rarely"
        row[TARGET_COLUMN] = "Yes" if index % 4 == 0 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


def test_k_fold_mean_metrics_returns_expected_keys() -> None:
    frame = _build_tiny_attrition_frame(row_count=20)

    def tree_factory() -> DecisionTreeClassifier:
        return DecisionTreeClassifier(max_depth=3, min_samples_split=2)

    metrics = k_fold_mean_metrics(
        frame,
        classifier_factory=tree_factory,
        n_splits=4,
        random_seed=0,
    )
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())