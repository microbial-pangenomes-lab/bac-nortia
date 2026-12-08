"""Mutual-information selection must give sklearn's scores, faster."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.special import digamma
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import scale

import bac_nortia.models.feature_selection as fs


def _reference_mi_cd(X, y, seed, n_neighbors=3):
    """sklearn's continuous-target estimator with exact 1-D distances (sklearn can be 1 ulp off)."""
    rng = np.random.RandomState(seed)
    y = scale(y.astype(np.float64), with_mean=False)
    y = y + 1e-10 * np.maximum(1, np.mean(np.abs(y))) * rng.standard_normal(y.size)
    out = []
    for x in X.T:
        values, counts = np.unique(x, return_counts=True)
        label_count = counts[np.searchsorted(values, x)]
        keep = label_count > 1
        if not keep.any():
            out.append(0.0)
            continue
        ks, ms = [], []
        for i in np.flatnonzero(keep):
            same = np.flatnonzero(x == x[i])
            same = same[same != i]
            k = min(n_neighbors, same.size)
            r = np.sort(np.abs(y[same] - y[i]))[k - 1]
            ks.append(k)
            ms.append(np.sum(np.abs(y[keep] - y[i]) < r))
        mi = digamma(keep.sum()) + np.mean(digamma(ks)) - np.mean(digamma(label_count[keep])) - np.mean(digamma(ms))
        out.append(max(0.0, mi))
    return np.array(out)


@pytest.fixture(autouse=True)
def _empty_cache():
    fs.clear_cache()
    yield
    fs.clear_cache()


def _discrete(n=300, f=120, levels=2, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.6, f)
    X = (rng.random((n, f)) < p).astype(np.int8)
    if levels > 2:
        X = X * rng.integers(1, levels, (n, f)).astype(np.int8)
    X[:, :3] = 0                      # constant columns
    X[:, 3] = 0
    X[0, 3] = 1                       # a value seen once
    y = ((X[:, 10] > 0) ^ (rng.random(n) < 0.1)).astype(int)
    yc = 2.0 * X[:, 11] + rng.standard_normal(n)
    yc[:6] = yc[6]                    # tied target values
    return X, y, yc


class TestSameAsSklearn:
    @pytest.mark.parametrize("levels", [2, 4])
    @pytest.mark.parametrize("n", [57, 300])
    def test_binary_target(self, levels, n):
        X, y, _ = _discrete(n=n, levels=levels)
        np.testing.assert_allclose(fs.mutual_info(X, y, "binary", True),
                                   mutual_info_classif(X, y, discrete_features=True), rtol=0, atol=1e-12)

    def test_imbalanced_binary_target(self):
        X, _, _ = _discrete(n=400)
        y = np.zeros(400, dtype=int)
        y[:7] = 1
        np.testing.assert_allclose(fs.mutual_info(X, y, "binary", True),
                                   mutual_info_classif(X, y, discrete_features=True), rtol=0, atol=1e-12)

    @pytest.mark.parametrize("levels", [2, 4])
    @pytest.mark.parametrize("seed", [0, 7])
    def test_continuous_target(self, levels, seed):
        X, _, yc = _discrete(levels=levels)
        got = fs.mutual_info(X, yc, "continuous", True, seed=seed)
        np.testing.assert_allclose(got, _reference_mi_cd(X, yc, seed), rtol=0, atol=1e-9)
        # sklearn differs only where its neighbour distances are 1 ulp off
        np.testing.assert_allclose(got, mutual_info_regression(X, yc, discrete_features=True, random_state=seed),
                                   rtol=0, atol=5e-3)

    def test_log2_mic_like_target(self):
        # few distinct values, as for log2 MICs: many ties broken only by the 1e-10 noise
        X, _, yc = _discrete()
        y = np.round(yc).clip(-3, 4)
        got = fs.mutual_info(X, y, "continuous", True, seed=0)
        np.testing.assert_allclose(got, _reference_mi_cd(X, y, 0), rtol=0, atol=1e-9)
        np.testing.assert_allclose(got, mutual_info_regression(X, y, discrete_features=True, random_state=0),
                                   rtol=0, atol=1e-9)

    def test_many_blocks(self, monkeypatch):
        monkeypatch.setattr(fs, "_BLOCK", 16)
        X, y, yc = _discrete()
        np.testing.assert_allclose(fs.mutual_info(X, y, "binary", True),
                                   mutual_info_classif(X, y, discrete_features=True), atol=1e-12)
        np.testing.assert_allclose(fs.mutual_info(X, yc, "continuous", True, seed=1),
                                   _reference_mi_cd(X, yc, 1), atol=1e-9)

    def test_sparse_input(self):
        X, y, _ = _discrete()
        np.testing.assert_allclose(fs.mutual_info(csr_matrix(X), y, "binary", True),
                                   fs.mutual_info(X, y, "binary", True))

    def test_continuous_features_use_sklearn(self, monkeypatch):
        # --float-rtab: sklearn's estimator for continuous features
        calls = []

        def spy(X, y, **kw):
            calls.append(kw["discrete_features"])
            return np.zeros(X.shape[1])

        monkeypatch.setattr(fs, "mutual_info_classif", spy)
        monkeypatch.setattr(fs, "mutual_info_regression", spy)
        X = np.random.default_rng(0).random((40, 5))
        fs.mutual_info(X, np.arange(40) % 2, "binary", discrete=False)
        fs.mutual_info(X, np.arange(40.0), "continuous", discrete=False)
        assert calls == [False, False]


class TestSelectTop:
    def test_order_and_scores(self):
        X, y, _ = _discrete()
        scores = fs.mutual_info(X, y, "binary", True)
        idx, sel = fs.select_top(X, y, 5)
        assert np.all(np.diff(idx) > 0)
        np.testing.assert_array_equal(sel, scores[idx])
        assert sel.min() >= np.sort(scores)[-5]

    def test_ties_broken_by_column_order(self):
        X = np.zeros((20, 6), dtype=np.int8)
        X[:10, [1, 3, 4]] = 1            # three identical columns
        y = np.r_[np.ones(10), np.zeros(10)].astype(int)
        idx, _ = fs.select_top(X, y, 2)
        np.testing.assert_array_equal(idx, [1, 3])

    def test_k_larger_than_columns(self):
        X, y, _ = _discrete(f=12)
        idx, sel = fs.select_top(X, y, 100)
        np.testing.assert_array_equal(idx, np.arange(12))
        assert sel.shape == (12,)

    def test_keeps_integer_dtype(self, monkeypatch):
        seen = []
        real = fs._mi_discrete_classif
        monkeypatch.setattr(fs, "_mi_discrete_classif", lambda X, y: seen.append(X.dtype) or real(X, y))
        X, y, _ = _discrete()
        fs.select_top(X, y, 5)
        assert seen == [np.int8]


class TestCache:
    def test_second_call_is_cached(self, monkeypatch):
        X, y, _ = _discrete()
        calls = []
        real = fs._mi_discrete_classif
        monkeypatch.setattr(fs, "_mi_discrete_classif", lambda X, y: calls.append(1) or real(X, y))
        a = fs.mutual_info(X, y)
        b = fs.mutual_info(X.copy(), y.copy())
        np.testing.assert_array_equal(a, b)
        assert len(calls) == 1

    def test_different_inputs_miss(self, monkeypatch):
        X, y, yc = _discrete()
        calls = []
        real = fs._mi_discrete_classif
        monkeypatch.setattr(fs, "_mi_discrete_classif", lambda X, y: calls.append(1) or real(X, y))
        fs.mutual_info(X, y)
        fs.mutual_info(X, 1 - y)
        fs.mutual_info(X[:, :50], y)
        assert len(calls) == 3
        fs.mutual_info(X, yc, "continuous", True, seed=1)
        fs.mutual_info(X, yc, "continuous", True, seed=2)
        assert len(fs._CACHE) == 5

    def test_cached_result_cannot_be_modified(self):
        X, y, _ = _discrete()
        a = fs.mutual_info(X, y)
        a[:] = -1
        assert fs.mutual_info(X, y).min() >= 0
