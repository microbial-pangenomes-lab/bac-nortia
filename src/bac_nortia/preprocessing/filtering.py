"""Feature filtering by allele frequency and invariance."""

from __future__ import annotations

import numpy as np
from scipy.sparse import issparse, csr_matrix


def filter_by_af(
    X: csr_matrix,
    feature_names: list[str],
    min_af: float = 0.01,
    max_af: float = 0.99,
) -> tuple[csr_matrix, list[str]]:
    """Drop invariant features and those with allele frequency outside [min_af, max_af]."""
    n_samples = X.shape[0]

    if issparse(X):
        # sum / n, not scipy's mean (x * 1/n), so AFs like 2/200 land exactly on 0.01.
        af = np.asarray(X.sum(axis=0, dtype=np.float64)).ravel() / n_samples
        variable = np.asarray(X.power(2).sum(axis=0, dtype=np.float64)).ravel() / n_samples - af**2 > 0
    else:
        # Column blocks avoid a full float64 copy of X.
        X = np.asarray(X)
        step = max(1, (64 << 20) // max(1, n_samples * X.itemsize))
        af_parts, variable_parts = [], []
        for c in range(0, X.shape[1], step):
            block = X[:, c:c + step]
            af_parts.append(block.mean(axis=0))
            variable_parts.append(block.max(axis=0) > block.min(axis=0))
        af = np.concatenate(af_parts) if af_parts else np.empty(0)
        variable = np.concatenate(variable_parts) if variable_parts else np.empty(0, dtype=bool)

    mask = (af >= min_af) & (af <= max_af) & variable

    keep_idx = np.where(mask)[0]

    if len(keep_idx) == 0:
        raise ValueError("No features passed allele frequency filtering")

    X_filtered = X[:, keep_idx]
    names_filtered = [feature_names[i] for i in keep_idx]

    return X_filtered, names_filtered
