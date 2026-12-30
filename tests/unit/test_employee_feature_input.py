import json
from pathlib import Path

import pandas as pd
import pytest

from interpretable_ml_studio.application.employee_feature_input import (
    collect_employee_features,
    feature_rows_from_json_file,
    feature_rows_from_row_index,
    validate_feature_dict,
)
from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _mini_frame() -> pd.DataFrame:
    row = {column: 1 for column in FEATURE_COLUMNS}
    row.update(
        {
            "MonthlyIncome": 5000,
            "OverTime": "No",
            "BusinessTravel": "Travel_Rarely",
            TARGET_COLUMN: "Yes",
        }
    )
    return pd.DataFrame([row, row])


def test_validate_feature_dict_requires_all_columns() -> None:
    with pytest.raises(ValueError, match="missing fields"):
        validate_feature_dict({"MonthlyIncome": 1})


def test_validate_feature_dict_rejects_non_numeric_values() -> None:
    frame = _mini_frame()
    payload = frame.iloc[0][list(FEATURE_COLUMNS)].to_dict()
    payload["MonthlyIncome"] = "not-a-number"
    with pytest.raises(ValueError, match="MonthlyIncome must be a number"):
        validate_feature_dict(payload)


def test_feature_rows_from_row_index_rejects_disallowed_indices() -> None:
    frame = _mini_frame()
    with pytest.raises(ValueError, match="holdout test split"):
        feature_rows_from_row_index(
            frame,
            0,
            include_target=False,
            allowed_indices={1},
        )


def test_feature_rows_from_row_index_strips_target_by_default() -> None:
    frame = _mini_frame()
    rows = feature_rows_from_row_index(frame, 0, include_target=False)
    assert TARGET_COLUMN not in rows.columns
    assert list(rows.columns) == list(FEATURE_COLUMNS)


def test_feature_rows_from_json_file(tmp_path: Path) -> None:
    frame = _mini_frame()
    payload = frame.iloc[0][list(FEATURE_COLUMNS)].to_dict()
    path = tmp_path / "employee.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    rows = feature_rows_from_json_file(path)
    assert rows.shape == (1, len(FEATURE_COLUMNS))


def test_collect_employee_features_uses_injected_reader() -> None:
    frame = _mini_frame()
    answers = iter(
        [
            "5000",
            "11",
            "0",
            "No",
            "3",
            "Travel_Rarely",
            "1",
            "2",
            "3",
            "1",
            "3",
            "3",
            "3",
            "3",
            "5",
            "6",
            "3",
            "10",
        ]
    )

    def fake_read_line(_prompt: str) -> str:
        return next(answers)

    features = collect_employee_features(frame, read_line=fake_read_line)
    assert set(features.keys()) == set(FEATURE_COLUMNS)
    assert features["OverTime"] == "No"
    assert features["MonthlyIncome"] == 5000.0