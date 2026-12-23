"""Binary encoding for classification targets (NumPy-only output)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from interpretable_ml_studio.problems.employee_attrition.constants import (
    ATTRITION_NO,
    ATTRITION_YES,
)

_ATTRITION_TO_LABEL: dict[str, int] = {ATTRITION_YES: 1, ATTRITION_NO: 0}


def encode_attrition(values: Sequence[str]) -> np.ndarray:
    """Map Attrition values Yes/No to integers 1/0."""
    labels: list[int] = []
    for value in values:
        if value not in _ATTRITION_TO_LABEL:
            raise ValueError(
                f"Invalid attrition value {value!r}; expected "
                f"{ATTRITION_YES!r} or {ATTRITION_NO!r}."
            )
        labels.append(_ATTRITION_TO_LABEL[value])
    return np.asarray(labels, dtype=np.int8)