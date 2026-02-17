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
    """Remove features outside allele frequency range and invariant features.

    Args:
        X: Sparse matrix (samples x features).
        feature_names: Feature names matching columns of X.
        min_af: Minimum allele frequency threshold.
        max_af: Maximum allele frequency threshold.

    Returns:
        Filtered (X, feature_names).
    """
    n_samples = X.shape[0]

    # Compute allele frequencies (mean of binary columns)
    if issparse(X):
        af = np.asarray(X.mean(axis=0)).ravel()
    else:
        af = np.mean(X, axis=0)

    # Keep features within AF range
    mask = (af >= min_af) & (af <= max_af)

    # Also remove invariant features (all 0 or all 1)
    if issparse(X):
        col_var = np.asarray(X.power(2).mean(axis=0)).ravel() - af**2
    else:
        col_var = np.var(X, axis=0)
    mask &= col_var > 0

    keep_idx = np.where(mask)[0]

    if len(keep_idx) == 0:
        raise ValueError("No features passed allele frequency filtering")

    X_filtered = X[:, keep_idx]
    names_filtered = [feature_names[i] for i in keep_idx]

    return X_filtered, names_filtered
