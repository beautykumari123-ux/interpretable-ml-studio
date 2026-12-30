"""Attrition Yes/No encoding for the IBM HR use case."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from interpretable_ml_studio.core.target_encoding import encode_binary_labels
from interpretable_ml_studio.problems.employee_attrition.constants import (
    ATTRITION_NO,
    ATTRITION_YES,
)


def encode_attrition(values: Sequence[str]) -> np.ndarray:
    """Map Attrition values Yes/No to integers 1/0."""
    return encode_binary_labels(
        values,
        positive_label=ATTRITION_YES,
        negative_label=ATTRITION_NO,
    )
