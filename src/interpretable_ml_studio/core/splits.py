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
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")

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


def k_fold_indices(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = True,
    random_seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return K folds as (train_indices, validation_indices) pairs."""
    _validate_sample_count(n_samples)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_samples < n_splits:
        raise ValueError("n_samples must be >= n_splits.")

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


def _validate_sample_count(n_samples: int) -> None:
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")