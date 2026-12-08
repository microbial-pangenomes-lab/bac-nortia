"""Mutual-information feature selection (TabPFN, TabICL); fast exact equivalents of sklearn's discrete-feature MI."""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict

import numba
import numpy as np
from scipy.sparse import issparse
from scipy.special import digamma
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import scale

logger = logging.getLogger(__name__)

N_NEIGHBORS = 3  # sklearn's default
_BLOCK = 4096
_MAX_LEVELS = 32  # above this, discrete classification falls back to sklearn
_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 8


def mutual_info(X, y, task_type: str = "binary", discrete: bool = True,
                seed: int | None = None, n_jobs: int | None = None) -> np.ndarray:
    """Mutual information (nats) between each column of X and y."""
    X = X.toarray() if issparse(X) else np.asarray(X)
    y = np.asarray(y)
    key = _cache_key(X, y, task_type, discrete, seed)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key].copy()

    if not discrete:
        fn = mutual_info_classif if task_type == "binary" else mutual_info_regression
        scores = fn(X, y, discrete_features=False, random_state=seed, n_jobs=n_jobs)
    elif task_type == "binary":
        scores = _mi_discrete_classif(X, y)
    else:
        scores = _mi_discrete_regression(X, y, seed, n_jobs)

    _CACHE[key] = scores
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return scores.copy()


def select_top(X, y, k: int, task_type: str = "binary", discrete: bool = True,
               seed: int | None = None, n_jobs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Indices (in column order) of the k highest-MI columns and their MI; ties go to the earlier column."""
    scores = mutual_info(X, y, task_type, discrete, seed, n_jobs)
    n = scores.size
    if k >= n:
        idx = np.arange(n)
    else:
        idx = np.sort(np.argsort(-scores, kind="stable")[:k])
    logger.info("Mutual information (%s) on %d features: kept %d",
                "discrete" if discrete else "continuous", n, idx.size)
    return idx, scores[idx]


def clear_cache() -> None:
    _CACHE.clear()


def _cache_key(X, y, task_type, discrete, seed):
    h = hashlib.blake2b(digest_size=16)
    for a in (X, y):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest(), task_type, bool(discrete), seed


def _mi_discrete_classif(X, y):
    _, yc = np.unique(y, return_inverse=True)
    n = y.size
    onehot = np.zeros((n, yc.max() + 1), dtype=np.float32)
    onehot[np.arange(n), yc] = 1
    nc = onehot.sum(axis=0).astype(np.float64)  # samples per class
    out = np.empty(X.shape[1])
    if nc.size == 1:
        out.fill(0.0)
        return out
    eps = np.finfo(np.float64).eps
    for b0 in range(0, X.shape[1], _BLOCK):
        blk = X[:, b0:b0 + _BLOCK]
        levels = np.unique(blk)
        if levels.size > _MAX_LEVELS:
            out[b0:b0 + blk.shape[1]] = mutual_info_classif(blk, y, discrete_features=True)
            continue
        # counts[v, c, j]: samples with X[:, j] == levels[v] and class c
        counts = np.stack([onehot.T @ (blk == v).astype(np.float32) for v in levels]).astype(np.float64)
        nv = counts.sum(axis=1, keepdims=True)  # samples per level
        present = (nv > 0).sum(axis=0)[0]  # levels seen in each column
        with np.errstate(divide="ignore", invalid="ignore"):
            # same terms and rounding guard as sklearn.metrics.mutual_info_score
            p = counts / n
            terms = p * (np.log(counts) - np.log(n)) + p * (-np.log(nv * nc[None, :, None]) + 2 * np.log(n))
        terms = np.where((counts > 0) & (np.abs(terms) >= eps), terms, 0.0)
        mi = np.clip(terms.sum(axis=(0, 1)), 0.0, None)
        mi[present <= 1] = 0.0
        out[b0:b0 + blk.shape[1]] = mi
    return out


def _mi_discrete_regression(X, y, seed, n_jobs):
    # target preprocessing exactly as sklearn's _estimate_mi
    rng = np.random.RandomState(seed) if not isinstance(seed, np.random.RandomState) else seed
    yy = scale(y.astype(np.float64), with_mean=False)
    yy += 1e-10 * np.maximum(1, np.mean(np.abs(yy))) * rng.standard_normal(size=yy.size)
    order = np.argsort(yy, kind="stable")
    ys = yy[order]
    psi = digamma(np.arange(1, ys.size + 1, dtype=np.float64))  # psi[i - 1] = digamma(i)
    out = np.empty(X.shape[1])
    threads = numba.get_num_threads()
    if n_jobs and n_jobs > 0:
        numba.set_num_threads(min(n_jobs, numba.config.NUMBA_NUM_THREADS))
    try:
        for b0 in range(0, X.shape[1], _BLOCK):
            blk = X[order, b0:b0 + _BLOCK]
            levels = np.unique(blk)
            codes = np.ascontiguousarray(np.searchsorted(levels, blk).astype(np.int32).T)
            _mi_cd_block(codes, ys, psi, levels.size, N_NEIGHBORS, out[b0:b0 + blk.shape[1]])
    finally:
        numba.set_num_threads(threads)
    return out


@numba.njit(parallel=True)
def _mi_cd_block(codes, ys, psi, n_levels, n_neighbors, out):
    """sklearn's _compute_mi_cd (Ross 2014) for each row of codes; ys sorted ascending."""
    n_cols, n = codes.shape
    for j in numba.prange(n_cols):
        lab = codes[j]
        count = np.zeros(n_levels, dtype=np.int64)
        for i in range(n):
            count[lab[i]] += 1
        # sorted y of the points whose label occurs more than once
        ym = np.empty(n)
        nm = 0
        for i in range(n):
            if count[lab[i]] > 1:
                ym[nm] = ys[i]
                nm += 1
        if nm == 0:
            out[j] = 0.0
            continue
        sum_k = 0.0
        sum_label = 0.0
        sum_m = 0.0
        pos = np.empty(n, dtype=np.int64)
        for v in range(n_levels):
            c = count[v]
            if c < 2:
                continue
            # positions of label v, in y order
            t = 0
            for i in range(n):
                if lab[i] == v:
                    pos[t] = i
                    t += 1
            k = min(n_neighbors, c - 1)
            for a in range(c):
                yi = ys[pos[a]]
                lo = a - 1
                hi = a + 1
                r = 0.0
                for _ in range(k):
                    if hi >= c or (lo >= 0 and yi - ys[pos[lo]] <= ys[pos[hi]] - yi):
                        r = yi - ys[pos[lo]]
                        lo -= 1
                    else:
                        r = ys[pos[hi]] - yi
                        hi += 1
                # points of any repeated label strictly closer than r (itself included)
                left = np.searchsorted(ym[:nm], yi - r)
                while left > 0 and abs(ym[left - 1] - yi) < r:
                    left -= 1
                while left < nm and abs(ym[left] - yi) >= r:
                    left += 1
                right = np.searchsorted(ym[:nm], yi + r)
                while right < nm and abs(ym[right] - yi) < r:
                    right += 1
                while right > left and abs(ym[right - 1] - yi) >= r:
                    right -= 1
                m = max(right - left, 1)
                sum_k += psi[k - 1]
                sum_label += psi[c - 1]
                sum_m += psi[m - 1]
        mi = psi[nm - 1] + (sum_k - sum_label - sum_m) / nm
        out[j] = mi if mi > 0.0 else 0.0
