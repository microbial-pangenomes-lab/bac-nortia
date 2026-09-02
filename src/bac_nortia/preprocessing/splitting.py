"""Train/validation/test stratified splitting."""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit, StratifiedGroupKFold

logger = logging.getLogger(__name__)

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

def _grouped_holdout(
    y: np.ndarray,
    groups: np.ndarray,
    holdout_size: float,
    seed: int | None,
    stratify: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Split into (train, holdout) keeping groups intact, balancing y when possible.

    StratifiedGroupKFold folds are roughly 1/n_splits of the data, so n_splits is
    chosen to reproduce the requested holdout size.
    """
    n_splits = max(2, int(round(1.0 / holdout_size)))
    placeholder = np.zeros((len(y), 1), dtype=np.float32)

    if stratify and len(np.unique(y)) == 2:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = list(sgkf.split(placeholder, y, groups=groups))
        except ValueError as e:
            logger.warning("Stratified grouped split unavailable (%s); falling back to GroupShuffleSplit", e)
            folds = []

        # A class smaller than n_splits only warns, so the folds still come back
        # with some side missing a class entirely. Filter on the result.
        usable = [
            (train, holdout) for train, holdout in folds
            if len(np.unique(y[train])) == 2 and len(np.unique(y[holdout])) == 2
        ]
        if usable:
            prevalence = float(y.mean())

            def rank(fold):
                held = y[fold[1]]
                # Prevalence differences under a percentage point are noise; between
                # two equally representative folds take the one holding more of the
                # minority class, since a holdout with one positive scores nothing.
                deviation = round(abs(float(held.mean()) - prevalence), 2)
                minority = min(int(held.sum()), len(held) - int(held.sum()))
                return (deviation, -minority)

            return min(usable, key=rank)
        if folds:
            minority = int(min(np.bincount(y.astype(int))))
            logger.warning(
                "No stratified grouped fold keeps both classes on each side "
                "(minority class: %d samples, %d groups); falling back to GroupShuffleSplit",
                minority, len(np.unique(groups)),
            )

    gss = GroupShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    return next(gss.split(placeholder, y, groups=groups))


def split_data_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int | None = None,
    stratify: bool = True,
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
    y_split = y[splittable_idx]
    groups_split = groups[splittable_idx]

    # 3. First split on splittable data: (Train + Val) vs Test
    # Bypass test_size == 0.0 to avoid scikit-learn InvalidParameterError
    if test_size == 0.0:
        train_val_sub_idx = np.arange(len(splittable_idx))
        test_sub_idx = np.array([], dtype=int)
    else:
        train_val_sub_idx, test_sub_idx = _grouped_holdout(
            y_split, groups_split, test_size, seed, stratify,
        )

    # 4. Second split: Train vs Val
    val_frac_of_trainval = val_size / (1 - test_size)

    y_tv = y_split[train_val_sub_idx]
    groups_tv = groups_split[train_val_sub_idx]

    train_sub_idx, val_sub_idx = _grouped_holdout(
        y_tv, groups_tv, val_frac_of_trainval, seed, stratify,
    )
    
    # 5. Map indices back to the original global scale
    # Test and Val only come from splittable data
    test_idx = splittable_idx[test_sub_idx]
    val_idx = splittable_idx[train_val_sub_idx[val_sub_idx]]
    
    # Train indices = splittable train indices + forced '-' indices
    train_splittable_idx = splittable_idx[train_val_sub_idx[train_sub_idx]]
    train_idx = np.concatenate([train_splittable_idx, forced_train_idx])

    if stratify and len(np.unique(y)) == 2:
        logger.info(
            "Grouped split class balance: train %d/%d positive, val %d/%d, test %d/%d",
            int(y[train_idx].sum()), len(train_idx),
            int(y[val_idx].sum()), len(val_idx),
            int(y[test_idx].sum()), len(test_idx),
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
    # Bypass test_size == 0.0 to avoid scikit-learn InvalidParameterError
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
