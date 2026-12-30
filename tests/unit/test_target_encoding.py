import numpy as np
import pytest

from interpretable_ml_studio.core.target_encoding import encode_binary_labels
from interpretable_ml_studio.problems.employee_attrition.target_encoding import (
    encode_attrition,
)


def test_encode_binary_labels_maps_custom_classes() -> None:
    result = encode_binary_labels(
        ["Yes", "No", "No"],
        positive_label="Yes",
        negative_label="No",
    )
    np.testing.assert_array_equal(result, np.array([1, 0, 0], dtype=np.int8))


def test_encode_attrition_maps_yes_no_to_one_zero() -> None:
    result = encode_attrition(["Yes", "No", "No"])
    np.testing.assert_array_equal(result, np.array([1, 0, 0], dtype=np.int8))


def test_encode_attrition_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="Invalid label"):
        encode_attrition(["Yes", "maybe"])
