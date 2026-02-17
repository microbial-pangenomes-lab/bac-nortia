"""Train/validation/test stratified splitting."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from sklearn.model_selection import train_test_split


class DataSplit(NamedTuple):
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    stratify: bool = True,
    seed: int = 42,
) -> DataSplit:
    """Split data into train/validation/test sets.

    Args:
        X: Feature matrix (samples x features).
        y: Target vector.
        test_size: Fraction of data for test set.
        val_size: Fraction of data for validation set.
        stratify: Whether to stratify by target (for classification).
        seed: Random seed.

    Returns:
        DataSplit named tuple.
    """
    n = len(y)
    indices = np.arange(n)
    strat = y if stratify else None

    # First split: train+val vs test
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=strat,
    )

    # Second split: train vs val (val_size is fraction of original, adjust)
    val_frac_of_trainval = val_size / (1 - test_size)
    strat_tv = y[train_val_idx] if stratify else None

    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_frac_of_trainval, random_state=seed, stratify=strat_tv,
    )

    return DataSplit(
        X_train=X[train_idx],
        X_val=X[val_idx],
        X_test=X[test_idx],
        y_train=y[train_idx],
        y_val=y[val_idx],
        y_test=y[test_idx],
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
