"""Load or collect the 18 employee feature fields for prediction."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.feature_groups import (
    CATEGORICAL_FEATURE_COLUMNS,
)

ReadLine = Callable[[str], str]


def feature_rows_from_row_index(
    frame: pd.DataFrame,
    row_index: int,
    *,
    include_target: bool,
) -> pd.DataFrame:
    if row_index < 0 or row_index >= len(frame):
        raise ValueError(f"row-index must be between 0 and {len(frame) - 1}.")
    row = frame.iloc[[row_index]].copy()
    if not include_target:
        row = row[list(FEATURE_COLUMNS)]
    return row.reset_index(drop=True)


def feature_rows_from_json_file(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("JSON root must be one object with feature field names.")
    feature_dict = validate_feature_dict(payload)
    return pd.DataFrame([feature_dict])


def feature_rows_from_interactive_prompt(
    reference_frame: pd.DataFrame,
    *,
    read_line: ReadLine | None = None,
) -> pd.DataFrame:
    reader = read_line or input
    print("Enter employee attributes (values must match the IBM HR dataset).")
    print("Press Ctrl+C to cancel.\n")
    collected = collect_employee_features(reference_frame, read_line=reader)
    return pd.DataFrame([collected])


def validate_feature_dict(payload: dict[str, object]) -> dict[str, object]:
    missing = [column for column in FEATURE_COLUMNS if column not in payload]
    if missing:
        raise ValueError(
            "Feature input is missing fields: " + ", ".join(missing)
        )
    return {column: payload[column] for column in FEATURE_COLUMNS}


def collect_employee_features(
    reference_frame: pd.DataFrame,
    *,
    read_line: ReadLine,
) -> dict[str, object]:
    features: dict[str, object] = {}
    for column in FEATURE_COLUMNS:
        if column in CATEGORICAL_FEATURE_COLUMNS:
            features[column] = _prompt_categorical(
                reference_frame, column, read_line=read_line
            )
        else:
            features[column] = _prompt_numeric(column, read_line=read_line)
    return features


def _prompt_numeric(column: str, *, read_line: ReadLine) -> float:
    while True:
        raw = read_line(f"{column} (number): ").strip()
        try:
            return float(raw)
        except ValueError:
            print("  Please enter a valid number.")


def _prompt_categorical(
    reference_frame: pd.DataFrame,
    column: str,
    *,
    read_line: ReadLine,
) -> str:
    allowed = _categorical_options(reference_frame, column)
    options_text = ", ".join(allowed)
    while True:
        raw = read_line(f"{column} [{options_text}]: ").strip()
        if raw in allowed:
            return raw
        print(f"  Choose one of: {options_text}")


def _categorical_options(reference_frame: pd.DataFrame, column: str) -> tuple[str, ...]:
    return tuple(sorted(reference_frame[column].astype(str).unique().tolist()))