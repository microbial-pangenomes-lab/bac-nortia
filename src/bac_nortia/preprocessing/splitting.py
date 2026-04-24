"""Train/validation/test stratified splitting."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit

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

def split_data_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int | None = None,
) -> DataSplit:
    """
    Split data into train/validation/test sets ensuring that samples 
    belonging to the same group are not split. 
    Samples with group '-' are forced into the training set.
    """
    
    # 1. Identify indices for samples to be forced into training ('-')
    # and samples that can be split normally
    mask_minus = (groups == "-")
    forced_train_idx = np.where(mask_minus)[0]
    splittable_idx = np.where(~mask_minus)[0]

    # 2. Extract splittable data
    X_split = X[splittable_idx]
    y_split = y[splittable_idx]
    groups_split = groups[splittable_idx]

    # 3. First split on splittable data: (Train + Val) vs Test
    # Added bypass for test_size == 0.0 to prevent scikit-learn InvalidParameterError
    if test_size == 0.0:
        train_val_sub_idx = np.arange(len(splittable_idx))
        test_sub_idx = np.array([], dtype=int)
    else:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_val_sub_idx, test_sub_idx = next(gss_test.split(X_split, y_split, groups=groups_split))

    # 4. Second split: Train vs Val
    val_frac_of_trainval = val_size / (1 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_frac_of_trainval, random_state=seed)
    
    X_tv = X_split[train_val_sub_idx]
    y_tv = y_split[train_val_sub_idx]
    groups_tv = groups_split[train_val_sub_idx]
    
    train_sub_idx, val_sub_idx = next(gss_val.split(X_tv, y_tv, groups=groups_tv))
    
    # 5. Map indices back to the original global scale
    # Test and Val only come from splittable data
    test_idx = splittable_idx[test_sub_idx]
    val_idx = splittable_idx[train_val_sub_idx[val_sub_idx]]
    
    # Train indices = splittable train indices + forced '-' indices
    train_splittable_idx = splittable_idx[train_val_sub_idx[train_sub_idx]]
    train_idx = np.concatenate([train_splittable_idx, forced_train_idx])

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

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    stratify: bool = True,
    seed: int | None = None,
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
    # Added bypass for test_size == 0.0 to prevent scikit-learn InvalidParameterError
    if test_size == 0.0:
        train_val_idx = indices
        test_idx = np.array([], dtype=int)
    else:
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
