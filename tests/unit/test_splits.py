import numpy as np
import pytest

from interpretable_ml_studio.core.splits import (
    k_fold_indices,
    stratified_k_fold_indices,
    stratified_train_test_split_indices,
    train_test_split_indices,
)


def test_train_test_split_partitions_all_rows_once() -> None:
    train_idx, test_idx = train_test_split_indices(
        n_samples=10, test_ratio=0.2, random_seed=0
    )
    combined = np.concatenate([train_idx, test_idx])
    assert len(train_idx) == 8
    assert len(test_idx) == 2
    assert np.array_equal(np.sort(combined), np.arange(10))


def test_train_test_split_is_reproducible_with_seed() -> None:
    first = train_test_split_indices(100, test_ratio=0.25, random_seed=7)
    second = train_test_split_indices(100, test_ratio=0.25, random_seed=7)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_k_fold_covers_every_index_once_in_validation() -> None:
    folds = k_fold_indices(n_samples=10, n_splits=5, shuffle=False)
    assert len(folds) == 5
    validation_parts = [validation for _, validation in folds]
    stacked = np.concatenate(validation_parts)
    assert np.array_equal(np.sort(stacked), np.arange(10))


def test_k_fold_train_and_validation_do_not_overlap() -> None:
    folds = k_fold_indices(n_samples=12, n_splits=3, random_seed=1)
    for train_idx, validation_idx in folds:
        overlap = np.intersect1d(train_idx, validation_idx)
        assert overlap.size == 0
        assert train_idx.size + validation_idx.size == 12


def test_train_test_split_rejects_invalid_ratio() -> None:
    with pytest.raises(ValueError, match="test_ratio"):
        train_test_split_indices(10, test_ratio=1.0)


def test_stratified_train_test_keeps_both_classes() -> None:
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    train_idx, test_idx = stratified_train_test_split_indices(
        labels, test_ratio=0.25, random_seed=3
    )
    assert set(labels[train_idx]) == {0, 1}
    assert set(labels[test_idx]) == {0, 1}
    assert len(train_idx) + len(test_idx) == len(labels)


def test_stratified_k_fold_keeps_both_classes_in_each_fold() -> None:
    labels = np.array([0] * 12 + [1] * 8)
    folds = stratified_k_fold_indices(labels, n_splits=4, random_seed=2)
    assert len(folds) == 4
    for train_idx, validation_idx in folds:
        assert set(labels[train_idx]) == {0, 1}
        assert set(labels[validation_idx]) == {0, 1}
        assert np.intersect1d(train_idx, validation_idx).size == 0