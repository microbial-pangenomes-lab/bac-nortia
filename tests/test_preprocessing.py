"""Tests for bac_nortia.preprocessing sub-modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bac_nortia.preprocessing.filtering import filter_by_af
from bac_nortia.preprocessing.correlation import CorrelationFilter
from bac_nortia.preprocessing.splitting import split_data, split_data_grouped, DataSplit


def _make_sparse(data: np.ndarray) -> csr_matrix:
    return csr_matrix(data.astype(np.float32))


class TestFilterByAF:
    def _make_X(self, afs, n=1000) -> tuple[csr_matrix, list[str]]:
        """Sparse matrix whose column i has allele frequency afs[i]."""
        cols = []
        for af in afs:
            col = np.zeros(n, dtype=np.float32)
            n_ones = max(0, round(n * af))
            col[:n_ones] = 1.0
            cols.append(col)
        X = np.column_stack(cols).astype(np.float32)
        names = [f"f{i}" for i in range(len(afs))]
        return _make_sparse(X), names

    def test_removes_rare_feature(self):
        X, names = self._make_X([0.005, 0.5])
        X_f, names_f = filter_by_af(X, names, min_af=0.01, max_af=0.99)
        assert "f0" not in names_f
        assert "f1" in names_f

    def test_removes_common_feature(self):
        X, names = self._make_X([0.5, 0.997])
        X_f, names_f = filter_by_af(X, names, min_af=0.01, max_af=0.99)
        assert "f1" not in names_f
        assert "f0" in names_f

    def test_removes_all_ones(self):
        X = csr_matrix(np.ones((50, 1), dtype=np.float32))
        with pytest.raises(ValueError):
            filter_by_af(X, ["allones"], min_af=0.01, max_af=0.99)

    @pytest.mark.parametrize("dtype", [np.int8, np.float32, np.float64])
    def test_dense_same_as_sparse(self, dtype, monkeypatch):
        """Dense input (panfeed) is filtered in column blocks, with the sparse result."""
        import bac_nortia.preprocessing.filtering as filt_mod
        rng = np.random.default_rng(0)
        afs = rng.choice([0.0, 0.005, 0.02, 0.5, 0.995, 1.0], 300)
        X = (rng.random((200, 300)) < afs).astype(dtype)
        names = [f"f{i}" for i in range(300)]
        X_s, n_s = filter_by_af(csr_matrix(X), names, min_af=0.01, max_af=0.99)
        X_d, n_d = filter_by_af(X, names, min_af=0.01, max_af=0.99)
        # the loaders' rule: min_af <= sum / n <= max_af and not invariant
        s = X.astype(np.int64).sum(axis=0)
        expected = [n for n, c in zip(names, s) if 0.01 <= c / 200 <= 0.99 and 0 < c < 200]
        assert n_d == n_s == expected
        assert isinstance(X_d, np.ndarray) and X_d.dtype == dtype
        np.testing.assert_array_equal(X_d, X_s.toarray())

    def test_removes_all_zeros(self):
        # all-zero column: AF 0 < min_af and invariant, so removed
        X = csr_matrix(np.zeros((50, 1), dtype=np.float32))
        with pytest.raises(ValueError):
            filter_by_af(X, ["allzeros"], min_af=0.01, max_af=0.99)

    def test_keeps_valid_features(self):
        X, names = self._make_X([0.3, 0.4, 0.5])
        X_f, names_f = filter_by_af(X, names, min_af=0.01, max_af=0.99)
        assert len(names_f) == 3
        assert X_f.shape[1] == 3

    def test_empty_after_filter_raises(self):
        X, names = self._make_X([0.001, 0.999])
        with pytest.raises(ValueError, match="(?i)no features"):
            filter_by_af(X, names, min_af=0.01, max_af=0.99)

    def test_dense_input_accepted(self):
        rng = np.random.default_rng(1)
        X_dense = (rng.random((100, 3)) < 0.4).astype(np.float32)
        names = ["a", "b", "c"]
        X_f, names_f = filter_by_af(X_dense, names, min_af=0.01, max_af=0.99)
        assert X_f.shape[1] <= 3

    def test_output_is_sparse(self):
        X, names = self._make_X([0.3])
        X_f, _ = filter_by_af(X, names)
        assert isinstance(X_f, csr_matrix)


class TestCorrelationFilter:
    def _make_data(self):
        """20 samples × 5 features; features 0 and 1 are perfectly correlated."""
        rng = np.random.default_rng(7)
        base = rng.standard_normal(20)
        X = np.column_stack([
            base,
            base,
            rng.standard_normal(20),
            rng.standard_normal(20),
            rng.standard_normal(20),
        ]).astype(np.float32)
        names = ["f0", "f1", "f2", "f3", "f4"]
        return X, names

    def test_removes_correlated(self):
        X, names = self._make_data()
        cf = CorrelationFilter(threshold=0.95)
        X_f, kept = cf.fit_transform(X, names)
        assert not ("f0" in kept and "f1" in kept)
        assert len(kept) == 4

    def test_keeps_orthogonal(self):
        rng = np.random.default_rng(8)
        X = rng.standard_normal((50, 4)).astype(np.float32)
        names = ["a", "b", "c", "d"]
        cf = CorrelationFilter(threshold=0.95)
        _, kept = cf.fit_transform(X, names)
        assert set(kept) == set(names)

    def test_cluster_tracking(self):
        X, names = self._make_data()
        cf = CorrelationFilter(threshold=0.95)
        cf.fit_transform(X, names)
        assert len(cf.clusters) >= 1
        all_members = [m for members in cf.clusters.values() for m in members]
        assert len(all_members) >= 1

    def test_save_load_roundtrip(self, tmp_path):
        X, names = self._make_data()
        cf = CorrelationFilter(threshold=0.95)
        cf.fit_transform(X, names)
        save_path = tmp_path / "clusters.tsv"
        cf.save(str(save_path))
        cf2 = CorrelationFilter.load(str(save_path))
        assert cf2.clusters == cf.clusters

    def test_sparse_input(self):
        X, names = self._make_data()
        sp = csr_matrix(X)
        cf = CorrelationFilter(threshold=0.95)
        X_f, kept = cf.fit_transform(sp, names)
        assert isinstance(X_f, np.ndarray)
        assert len(kept) == 4

    def test_output_is_dense_ndarray(self):
        X, names = self._make_data()
        cf = CorrelationFilter(threshold=0.95)
        X_f, _ = cf.fit_transform(X, names)
        assert isinstance(X_f, np.ndarray)

    def test_underscore_names_survive_save_load(self, tmp_path):
        """Feature names with underscores must survive fit_transform and TSV roundtrip."""
        rng = np.random.default_rng(9)
        X = rng.standard_normal((20, 3)).astype(np.float32)
        names = ["chrom_1_pos_100_A_T", "NC_011750_232302_C_T", "gene_group_1"]
        cf = CorrelationFilter(threshold=0.95)
        _, kept = cf.fit_transform(X, names)
        # all three are independent
        assert kept == names
        save_path = tmp_path / "clusters_underscores.tsv"
        cf.save(str(save_path))
        cf2 = CorrelationFilter.load(str(save_path))
        assert cf2.clusters == cf.clusters


class TestSplitData:
    def _make_binary(self, n=100, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.random((n, 10)).astype(np.float32)
        y = rng.integers(0, 2, size=n)
        return X, y

    def test_split_sizes(self):
        X, y = self._make_binary(100)
        ds = split_data(X, y, test_size=0.2, val_size=0.1, stratify=True, seed=42)
        n = len(y)
        assert len(ds.y_test) == pytest.approx(n * 0.2, abs=1)
        assert len(ds.y_val) == pytest.approx(n * 0.1, abs=2)
        assert len(ds.y_train) + len(ds.y_val) + len(ds.y_test) == n

    def test_no_leakage(self):
        X, y = self._make_binary(100)
        ds = split_data(X, y, test_size=0.2, val_size=0.1, stratify=True, seed=42)
        all_idx = set(ds.train_idx) | set(ds.val_idx) | set(ds.test_idx)
        assert len(ds.train_idx) + len(ds.val_idx) + len(ds.test_idx) == len(y)
        assert all_idx == set(range(len(y)))

    def test_stratified_class_balance(self):
        X, y = self._make_binary(200)
        ds = split_data(X, y, test_size=0.2, val_size=0.1, stratify=True, seed=42)
        global_rate = y.mean()
        for split_y in [ds.y_train, ds.y_val, ds.y_test]:
            assert abs(split_y.mean() - global_rate) < 0.15

    def test_no_stratify_regression(self):
        rng = np.random.default_rng(0)
        X = rng.random((100, 5)).astype(np.float32)
        y = rng.standard_normal(100)
        ds = split_data(X, y, test_size=0.2, val_size=0.1, stratify=False, seed=42)
        assert len(ds.y_train) + len(ds.y_val) + len(ds.y_test) == 100

    def test_returns_named_tuple(self):
        X, y = self._make_binary(50)
        ds = split_data(X, y)
        assert isinstance(ds, DataSplit)
        _ = ds.X_train
        _ = ds.y_test
        _ = ds.val_idx

    def test_X_shapes_consistent(self):
        X, y = self._make_binary(100)
        ds = split_data(X, y, test_size=0.2, val_size=0.1, seed=42)
        assert ds.X_train.shape[0] == len(ds.y_train)
        assert ds.X_val.shape[0] == len(ds.y_val)
        assert ds.X_test.shape[0] == len(ds.y_test)
        assert ds.X_train.shape[1] == 10


@pytest.mark.parametrize("test_size", [0.2, 0.0])
def test_zero_val_size_random(test_size):
    rng = np.random.default_rng(0)
    X, y = rng.random((100, 3)), rng.integers(0, 2, 100)
    ds = split_data(X, y, test_size=test_size, val_size=0.0, seed=42)
    assert len(ds.val_idx) == 0
    assert sorted(np.concatenate([ds.train_idx, ds.test_idx])) == list(range(100))


class TestSplitDataGrouped:
    def _make(self, n=300, n_groups=30, prevalence=0.2, seed=0):
        """Imbalanced binary target whose positives span several groups."""
        rng = np.random.default_rng(seed)
        X = rng.random((n, 10)).astype(np.float32)
        groups = np.array([f"g{i % n_groups}" for i in range(n)])
        y = np.zeros(n)
        y[rng.choice(n, int(n * prevalence), replace=False)] = 1
        return X, y, groups

    def test_groups_never_span_splits(self):
        X, y, groups = self._make()
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        sets = [set(groups[i]) for i in (ds.train_idx, ds.val_idx, ds.test_idx)]
        assert not sets[0] & sets[1]
        assert not sets[0] & sets[2]
        assert not sets[1] & sets[2]

    def test_no_leakage(self):
        X, y, groups = self._make()
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        assert len(ds.train_idx) + len(ds.val_idx) + len(ds.test_idx) == len(y)
        assert set(ds.train_idx) | set(ds.val_idx) | set(ds.test_idx) == set(range(len(y)))

    def test_every_split_carries_both_classes(self):
        X, y, groups = self._make(prevalence=0.1)
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        for split_y in (ds.y_train, ds.y_val, ds.y_test):
            assert len(np.unique(split_y)) == 2

    def test_split_sizes(self):
        X, y, groups = self._make()
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        assert len(ds.y_test) == pytest.approx(len(y) * 0.2, abs=len(y) * 0.08)
        assert len(ds.y_val) == pytest.approx(len(y) * 0.1, abs=len(y) * 0.06)

    def test_minus_group_forced_into_train(self):
        X, y, groups = self._make()
        groups[:40] = "-"
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        assert set(range(40)).issubset(set(ds.train_idx))

    def test_too_few_positives_falls_back(self):
        """Two positives cannot be spread over three splits; fall back, don't raise."""
        X, y, groups = self._make(prevalence=0.0)
        y[[5, 200]] = 1
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1, seed=42)
        assert len(ds.train_idx) + len(ds.val_idx) + len(ds.test_idx) == len(y)

    def test_continuous_target(self):
        rng = np.random.default_rng(0)
        X = rng.random((300, 10)).astype(np.float32)
        groups = np.array([f"g{i % 30}" for i in range(300)])
        y = rng.standard_normal(300)
        ds = split_data_grouped(X, y, groups, test_size=0.2, val_size=0.1,
                                seed=42, stratify=False)
        assert len(ds.y_train) + len(ds.y_val) + len(ds.y_test) == 300

    def test_zero_test_size(self):
        X, y, groups = self._make()
        ds = split_data_grouped(X, y, groups, test_size=0.0, val_size=0.1, seed=42)
        assert len(ds.y_test) == 0
        assert len(ds.y_train) + len(ds.y_val) == len(y)

    @pytest.mark.parametrize("test_size", [0.2, 0.0])
    def test_zero_val_size(self, test_size):
        X, y, groups = self._make()
        ds = split_data_grouped(X, y, groups, test_size=test_size, val_size=0.0, seed=42)
        assert len(ds.val_idx) == 0
        assert sorted(np.concatenate([ds.train_idx, ds.test_idx])) == list(range(len(y)))


# CorrelationFilter.transform and train-only fitting (bug #4)


def _corr_data() -> tuple[np.ndarray, list[str]]:
    """20 samples × 5 features; f0 and f1 are perfectly correlated."""
    rng = np.random.default_rng(7)
    base = rng.standard_normal(20)
    X = np.column_stack([
        base, base,
        rng.standard_normal(20),
        rng.standard_normal(20),
        rng.standard_normal(20),
    ]).astype(np.float32)
    return X, ["f0", "f1", "f2", "f3", "f4"]


def test_transform_selects_kept_columns_on_new_rows():
    X, names = _corr_data()
    cf = CorrelationFilter(threshold=0.95)
    cf.fit_transform(X, names)

    new_rows = np.random.default_rng(0).standard_normal((7, 5)).astype(np.float32)
    out = cf.transform(new_rows)

    assert out.shape == (7, len(cf.kept_names))
    assert np.allclose(out, new_rows[:, cf.kept_indices])


def test_transform_before_fit_raises():
    cf = CorrelationFilter(threshold=0.95)
    with pytest.raises(ValueError):
        cf.transform(np.zeros((3, 2), dtype=np.float32))


def test_fit_on_subset_ignores_unseen_rows():
    # f0 and f1 are orthogonal within this (train) subset -> both are kept
    train = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    cf = CorrelationFilter(threshold=0.9)
    _, kept = cf.fit_transform(train, ["f0", "f1"])
    assert set(kept) == {"f0", "f1"}

    # leaked test rows would collapse them to one feature, hence train-only fitting
    full = np.vstack([train, np.array([[5, 5], [6, 6]], dtype=np.float32)])
    cf_all = CorrelationFilter(threshold=0.9)
    _, kept_all = cf_all.fit_transform(full, ["f0", "f1"])
    assert len(kept_all) == 1
