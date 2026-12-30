"""Train/test and K-fold index splits (no pandas)."""

from __future__ import annotations

import numpy as np


def train_test_split_indices(
    n_samples: int,
    test_ratio: float = 0.2,
    random_seed: int = 42,
    shuffle: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_indices, test_indices) that partition row positions."""
    _validate_sample_count(n_samples)
    _validate_test_ratio(test_ratio)

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_seed)
        rng.shuffle(indices)

    test_size = max(1, int(round(n_samples * test_ratio)))
    if test_size >= n_samples:
        raise ValueError("test_ratio leaves no training samples.")

    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    return train_indices, test_indices


def stratified_train_test_split_indices(
    labels: np.ndarray,
    test_ratio: float = 0.2,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition indices so each class keeps roughly the same train/test ratio."""
    labels = np.asarray(labels)
    _validate_sample_count(len(labels))
    _validate_test_ratio(test_ratio)

    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    rng = np.random.default_rng(random_seed)

    for class_value in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_value)
        if class_indices.size < 2:
            raise ValueError(
                "Each class must have at least 2 samples for stratified splitting."
            )
        shuffled = class_indices.copy()
        rng.shuffle(shuffled)
        test_size = max(1, int(round(class_indices.size * test_ratio)))
        if test_size >= class_indices.size:
            test_size = class_indices.size - 1
        test_parts.append(shuffled[:test_size])
        train_parts.append(shuffled[test_size:])

    train_indices = np.concatenate(train_parts)
    test_indices = np.concatenate(test_parts)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def k_fold_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = True,
    random_seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return K folds as (train_indices, validation_indices) pairs."""
    _validate_sample_count(n_samples)
    _validate_fold_count(n_samples, n_splits)

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_seed)
        rng.shuffle(indices)

    fold_sizes = [n_samples // n_splits] * n_splits
    for fold in range(n_samples % n_splits):
        fold_sizes[fold] += 1

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    current = 0
    for fold_size in fold_sizes:
        validation_indices = indices[current : current + fold_size]
        current += fold_size
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[validation_indices] = False
        train_indices = np.where(train_mask)[0]
        folds.append((train_indices, validation_indices))
    return folds


def stratified_k_fold_indices(
    labels: np.ndarray,
    n_splits: int = 5,
    random_seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return K stratified folds as (train_indices, validation_indices) pairs."""
    labels = np.asarray(labels)
    _validate_sample_count(len(labels))
    _validate_fold_count(len(labels), n_splits)

    rng = np.random.default_rng(random_seed)
    class_folds: dict[object, list[np.ndarray]] = {}

    for class_value in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_value)
        if class_indices.size < n_splits:
            raise ValueError(
                "Each class must have at least as many samples as n_splits "
                "for stratified K-fold."
            )
        shuffled = class_indices.copy()
        rng.shuffle(shuffled)
        class_folds[class_value] = np.array_split(shuffled, n_splits)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_index in range(n_splits):
        validation_parts = [
            class_folds[class_value][fold_index] for class_value in class_folds
        ]
        validation_indices = np.concatenate(validation_parts)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[validation_indices] = False
        train_indices = np.flatnonzero(train_mask)
        folds.append((train_indices, validation_indices))
    return folds


def _validate_sample_count(n_samples: int) -> None:
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")


def _validate_test_ratio(test_ratio: float) -> None:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")


def _validate_fold_count(n_samples: int, n_splits: int) -> None:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_samples < n_splits:
        raise ValueError("n_samples must be >= n_splits.")
