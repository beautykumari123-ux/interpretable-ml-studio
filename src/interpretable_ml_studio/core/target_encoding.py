"""Generic binary label encoding (NumPy-only output)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def encode_binary_labels(
    values: Sequence[str],
    *,
    positive_label: str,
    negative_label: str,
) -> np.ndarray:
    """Map string labels to integers 1/0 using caller-supplied class names."""
    mapping = {positive_label: 1, negative_label: 0}
    labels: list[int] = []
    for value in values:
        if value not in mapping:
            raise ValueError(
                f"Invalid label {value!r}; expected "
                f"{positive_label!r} or {negative_label!r}."
            )
        labels.append(mapping[value])
    return np.asarray(labels, dtype=np.int8)
