"""Train/val/test splits and tuning CV folds, grouped/stratified when possible with warned fallbacks to random."""

from __future__ import annotations

import logging
import warnings
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold, StratifiedKFold,
    train_test_split,
)

logger = logging.getLogger(__name__)

# grouped holdout size: half to double the asked size
SIZE_RANGE = (0.5, 2.0)
# GroupShuffleSplit draws to try
GSS_DRAWS = 50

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
    # lineages kept apart
    grouped: bool = False


class _NotPossible(Exception):
    """A split scheme that cannot be used on these data."""


def _is_binary(y: np.ndarray) -> bool:
    return len(np.unique(y)) == 2


def _both_classes(y: np.ndarray, *parts: np.ndarray) -> bool:
    return all(len(np.unique(y[p])) == 2 for p in parts)


def _random_holdout(
    indices: np.ndarray,
    y: np.ndarray,
    holdout_size: float,
    seed: int | None,
    stratify: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """train_test_split of indices (y aligned to indices), stratified when asked and possible."""
    if stratify:
        try:
            return train_test_split(indices, test_size=holdout_size, random_state=seed, stratify=y)
        except ValueError as e:
            logger.warning("Stratified split not possible (%s); using an unstratified random split", e)
    return train_test_split(indices, test_size=holdout_size, random_state=seed)


def _size_ok(n_holdout: int, n: int, holdout_size: float) -> bool:
    """Holdout size within SIZE_RANGE, rest non-empty."""
    target = holdout_size * n
    low, high = SIZE_RANGE
    return 0 < n_holdout < n and min(low * target, target - 1) <= n_holdout <= max(high * target, target + 1)


def _grouped_holdout(
    y: np.ndarray,
    groups: np.ndarray,
    holdout_size: float,
    seed: int | None,
    stratify: bool,
    what: str = "holdout",
) -> tuple[np.ndarray, np.ndarray]:
    """(train, holdout) by whole groups near the asked size, else _NotPossible."""
    n = len(y)
    n_groups = len(np.unique(groups))
    # A StratifiedGroupKFold fold is ~1/n_splits of the data.
    n_splits = max(2, int(round(1.0 / holdout_size)))
    placeholder = np.zeros((n, 1), dtype=np.float32)
    binary = _is_binary(y)

    def fits(train, holdout):
        return _size_ok(len(holdout), n, holdout_size) and (not binary or _both_classes(y, train, holdout))

    if stratify and binary:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            folds = list(sgkf.split(placeholder, y, groups=groups))
        except ValueError as e:
            logger.info("Stratified lineage %s set not possible (%s)", what, e)
            folds = []

        # A class smaller than n_splits only warns, so check each fold for both classes.
        usable = [(train, holdout) for train, holdout in folds if fits(train, holdout)]
        if usable:
            prevalence = float(y.mean())

            def rank(fold):
                held = y[fold[1]]
                # Sub-1% prevalence gaps are noise; tie-break on more minority samples held out.
                deviation = round(abs(float(held.mean()) - prevalence), 2)
                minority = min(int(held.sum()), len(held) - int(held.sum()))
                return (deviation, -minority)

            return min(usable, key=rank)

    # draws pick a share of groups, not samples; the first draw is the old single draw
    try:
        gss = GroupShuffleSplit(n_splits=GSS_DRAWS, test_size=holdout_size, random_state=seed)
        for train, holdout in gss.split(placeholder, y, groups=groups):
            if fits(train, holdout):
                if stratify and binary:
                    logger.warning("--clusters: %s set split by lineage but not stratified", what)
                return train, holdout
    except ValueError:
        pass
    classes = " with both classes" if binary else ""
    lineages = "1 lineage" if n_groups == 1 else f"{n_groups} lineages"
    raise _NotPossible(f"{lineages} in {n} samples give no {what} set "
                       f"of ~{holdout_size * n:.0f}{classes}")


def split_data_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int | None = None,
    stratify: bool = True,
) -> DataSplit:
    """Train/val/test by lineage, '-' in train; fully random if the lineages don't fit."""

    mask_minus = (groups == "-")
    forced_train_idx = np.where(mask_minus)[0]
    splittable_idx = np.where(~mask_minus)[0]
    empty = np.array([], dtype=int)

    if len(splittable_idx) == 0:
        # no lineages: random split
        if test_size > 0 or val_size > 0:
            logger.warning("--clusters: all %d samples are in cluster '-'; using a random split", len(y))
        return split_data(X, y, test_size=test_size, val_size=val_size, stratify=stratify, seed=seed)

    y_split = y[splittable_idx]
    groups_split = groups[splittable_idx]
    n_forced = len(forced_train_idx)

    try:
        # sklearn rejects a 0.0 holdout, so test_size/val_size 0 skip it.
        if test_size == 0.0:
            train_val_sub_idx = np.arange(len(splittable_idx))
            test_sub_idx = empty
        else:
            train_val_sub_idx, test_sub_idx = _grouped_holdout(
                y_split, groups_split, test_size, seed, stratify, "test",
            )

        val_frac_of_trainval = val_size / (1 - test_size)

        y_tv = y_split[train_val_sub_idx]
        groups_tv = groups_split[train_val_sub_idx]

        if val_size == 0.0:
            train_sub_idx, val_sub_idx = np.arange(len(train_val_sub_idx)), empty
        else:
            train_sub_idx, val_sub_idx = _grouped_holdout(
                y_tv, groups_tv, val_frac_of_trainval, seed, stratify, "validation",
            )
    except _NotPossible as e:
        outside = f"; {n_forced} more in cluster '-'" if n_forced else ""
        logger.warning("--clusters: %s%s; using a random split", e, outside)
        return split_data(X, y, test_size=test_size, val_size=val_size, stratify=stratify, seed=seed)

    test_idx = splittable_idx[test_sub_idx]
    val_idx = splittable_idx[train_val_sub_idx[val_sub_idx]]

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
        grouped=True,
    )


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    stratify: bool = True,
    seed: int | None = None,
) -> DataSplit:
    """Random train/val/test split, stratified by target when asked and possible."""
    n = len(y)
    indices = np.arange(n)

    # sklearn rejects a 0.0 holdout, so test_size/val_size 0 skip it.
    if test_size == 0.0:
        train_val_idx = indices
        test_idx = np.array([], dtype=int)
    else:
        train_val_idx, test_idx = _random_holdout(indices, y, test_size, seed, stratify)

    # val_size is a fraction of all samples; rescale to train+val.
    val_frac_of_trainval = val_size / (1 - test_size)
    if val_size == 0.0:
        train_idx, val_idx = train_val_idx, np.array([], dtype=int)
    else:
        train_idx, val_idx = _random_holdout(
            train_val_idx, y[train_val_idx], val_frac_of_trainval, seed, stratify,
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


def cv_splits(
    y: np.ndarray,
    n_splits: int,
    groups: np.ndarray | None = None,
    stratify: bool = True,
    seed: int | None = None,
    binary: bool | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tuning-CV folds; see cv_scheme_and_splits."""
    return cv_scheme_and_splits(y, n_splits, groups, stratify, seed, binary)[1]


def cv_scheme_and_splits(
    y: np.ndarray,
    n_splits: int,
    groups: np.ndarray | None = None,
    stratify: bool = True,
    seed: int | None = None,
    binary: bool | None = None,
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    """(scheme, folds): first workable of stratified grouped, grouped, stratified, random; '-' never scored."""
    y = np.asarray(y)
    if binary is None:
        binary = _is_binary(y)
    stratify = stratify and binary
    placeholder = np.zeros((len(y), 1), dtype=np.float32)
    schemes = []

    if groups is not None:
        groups = np.asarray(groups)
        forced = np.flatnonzero(groups == "-")
        rest = np.flatnonzero(groups != "-")
        n_groups = len(np.unique(groups[rest]))

        def grouped(splitter):
            def run():
                if n_groups < n_splits:
                    raise _NotPossible(f"{n_groups} lineages for {n_splits} folds")
                folds = splitter.split(placeholder[rest], y[rest], groups[rest])
                return [(np.sort(np.concatenate([rest[a], forced])), rest[b]) for a, b in folds]
            return run

        if stratify:
            schemes.append(("stratified grouped", grouped(
                StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed))))
        schemes.append(("grouped", grouped(
            GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed))))
    if stratify:
        schemes.append(("stratified random", lambda: list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(placeholder, y))))
    schemes.append(("random", lambda: list(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(placeholder))))

    for i, (name, run) in enumerate(schemes):
        last = i == len(schemes) - 1
        try:
            with warnings.catch_warnings():
                # A class smaller than n_splits only warns; folds are checked below.
                warnings.simplefilter("ignore", UserWarning)
                folds = run()
            if binary and not all(_both_classes(y, a, b) for a, b in folds):
                raise _NotPossible("a fold misses one of the classes")
        except (ValueError, _NotPossible) as e:
            if last and isinstance(e, _NotPossible):
                logger.warning("Tuning CV: %s folds (%s)", name, e)
                return name, folds
            if last:
                raise
            logger.info("Tuning CV: no %s folds (%s)", name, e)
            continue
        logger.info("Tuning CV: %d %s folds", n_splits, name)
        return name, folds
