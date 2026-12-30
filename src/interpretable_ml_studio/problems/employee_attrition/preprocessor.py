"""Fit/transform pipeline: DataFrame with 18 features -> NumPy X and y."""

from __future__ import annotations

import numpy as np
import pandas as pd

from interpretable_ml_studio.problems.employee_attrition.constants import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from interpretable_ml_studio.problems.employee_attrition.feature_groups import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
)
from interpretable_ml_studio.problems.employee_attrition.target_encoding import (
    encode_attrition,
)

_NOT_FITTED_MESSAGE = "Call fit before transform."
UNKNOWN_CATEGORY_LEVEL = "__unknown__"


class AttritionPreprocessor:
    """Learn scaling and category levels on training data, then emit NumPy arrays.

    Categorical columns use drop-first one-hot encoding plus an explicit
    ``__unknown__`` bucket for levels absent from the fit split.
    """

    def __init__(self) -> None:
        self._numeric_means: dict[str, float] = {}
        self._numeric_stds: dict[str, float] = {}
        self._category_levels: dict[str, tuple[str, ...]] = {}
        self._encoded_levels: dict[str, tuple[str, ...]] = {}
        self._reference_levels: dict[str, str] = {}
        self._feature_names: list[str] = []
        self._is_fitted = False

    @property
    def feature_names(self) -> list[str]:
        if not self._is_fitted:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        return list(self._feature_names)

    def fit(self, frame: pd.DataFrame) -> AttritionPreprocessor:
        self._validate_required_columns(frame)
        self._fit_numeric_scaler(frame)
        self._fit_categorical_levels(frame)
        self._feature_names = self._build_feature_name_list()
        self._is_fitted = True
        return self

    def transform_features(self, frame: pd.DataFrame) -> np.ndarray:
        """Map feature columns to a model matrix without requiring the target."""
        if not self._is_fitted:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        self._validate_feature_columns(frame)
        numeric_block = self._transform_numeric_block(frame)
        categorical_block = self._transform_categorical_block(frame)
        features = np.hstack([numeric_block, categorical_block])
        return features.astype(np.float64, copy=False)

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self._is_fitted:
            raise RuntimeError(_NOT_FITTED_MESSAGE)
        self._validate_required_columns(frame)
        features = self.transform_features(frame)
        labels = encode_attrition(frame[TARGET_COLUMN].tolist())
        return features, labels

    def fit_transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(frame).transform(frame)

    def _validate_required_columns(self, frame: pd.DataFrame) -> None:
        self._validate_feature_columns(frame)
        if TARGET_COLUMN not in frame.columns:
            raise ValueError(
                "Preprocessor input is missing columns: " + TARGET_COLUMN
            )

    def _validate_feature_columns(self, frame: pd.DataFrame) -> None:
        missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(
                "Preprocessor input is missing columns: " + ", ".join(missing)
            )

    def _fit_numeric_scaler(self, frame: pd.DataFrame) -> None:
        self._numeric_means = {}
        self._numeric_stds = {}
        for column in NUMERIC_FEATURE_COLUMNS:
            values = self._finite_numeric_values(frame[column], column)
            mean = float(values.mean())
            std = float(values.std(ddof=0))
            if std == 0.0:
                std = 1.0
            self._numeric_means[column] = mean
            self._numeric_stds[column] = std

    def _fit_categorical_levels(self, frame: pd.DataFrame) -> None:
        self._category_levels = {}
        self._encoded_levels = {}
        self._reference_levels = {}
        for column in CATEGORICAL_FEATURE_COLUMNS:
            levels = tuple(sorted(frame[column].astype(str).unique().tolist()))
            if not levels:
                raise ValueError(f"Column {column} has no category levels.")
            self._category_levels[column] = levels
            self._reference_levels[column] = levels[0]
            self._encoded_levels[column] = levels[1:]

    def _build_feature_name_list(self) -> list[str]:
        names = list(NUMERIC_FEATURE_COLUMNS)
        for column in CATEGORICAL_FEATURE_COLUMNS:
            for level in self._encoded_levels[column]:
                names.append(f"{column}_{level}")
            names.append(f"{column}_{UNKNOWN_CATEGORY_LEVEL}")
        return names

    def _transform_numeric_block(self, frame: pd.DataFrame) -> np.ndarray:
        columns = []
        for column in NUMERIC_FEATURE_COLUMNS:
            values = self._finite_numeric_values(frame[column], column)
            scaled = (values - self._numeric_means[column]) / self._numeric_stds[column]
            columns.append(scaled.reshape(-1, 1))
        return np.hstack(columns)

    def _transform_categorical_block(self, frame: pd.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for column in CATEGORICAL_FEATURE_COLUMNS:
            blocks.append(self._one_hot_column(frame[column], column))
        return np.hstack(blocks)

    def _one_hot_column(self, series: pd.Series, column_name: str) -> np.ndarray:
        encoded_levels = self._encoded_levels[column_name]
        known_levels = set(self._category_levels[column_name])
        strings = series.astype(str).tolist()
        column_count = len(encoded_levels) + 1  # drop-first levels + unknown
        matrix = np.zeros((len(strings), column_count), dtype=np.float64)
        level_index = {level: index for index, level in enumerate(encoded_levels)}
        unknown_index = column_count - 1

        for row_index, value in enumerate(strings):
            if value not in known_levels:
                matrix[row_index, unknown_index] = 1.0
            elif value in level_index:
                matrix[row_index, level_index[value]] = 1.0
            # reference level (dropped) stays all zeros
        return matrix

    def _finite_numeric_values(self, series: pd.Series, column_name: str) -> np.ndarray:
        values = series.astype(np.float64).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(
                f"Column {column_name} contains non-finite numeric values."
            )
        return values
