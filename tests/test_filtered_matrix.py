"""read_filtered_matrix must return what pd.read_csv returns, as int8."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bac_nortia.io.filtered_matrix as fm
from bac_nortia.io.filtered_matrix import read_filtered_matrix


def _write(df: pd.DataFrame, path: Path) -> Path:
    # same call as NortiaPipeline with --save-variants
    df.to_csv(path, sep="\t", compression="gzip")
    return path


def _pandas(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0, compression="gzip")


def _binary_frame(n_samples=40, n_features=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = (rng.random((n_samples, n_features)) < 0.3).astype(np.int8)
    return pd.DataFrame(X, index=[f"S{i:03d}" for i in range(n_samples)],
                        columns=[f"kmer_{i}/+=" for i in range(n_features)])


def _forbid_pandas(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("pandas fallback should not be used")
    monkeypatch.setattr(fm.pd, "read_csv", fail)


class TestFastPath:
    def test_matches_pandas(self, tmp_path):
        p = _write(_binary_frame(), tmp_path / "m.tsv.gz")
        expected = _pandas(p)
        got = read_filtered_matrix(p)
        assert (got.dtypes == np.int8).all()
        assert got.index.tolist() == expected.index.tolist()
        assert got.columns.tolist() == expected.columns.tolist()
        np.testing.assert_array_equal(got.values, expected.values)

    def test_does_not_call_pandas(self, tmp_path, monkeypatch):
        p = _write(_binary_frame(), tmp_path / "m.tsv.gz")
        _forbid_pandas(monkeypatch)
        read_filtered_matrix(p)

    def test_values_up_to_nine(self, tmp_path):
        df = _binary_frame()
        df.iloc[0, 0] = 9
        df.iloc[1, 1] = 2
        p = _write(df, tmp_path / "m.tsv.gz")
        np.testing.assert_array_equal(read_filtered_matrix(p).values, df.values)

    def test_single_feature(self, tmp_path):
        p = _write(_binary_frame(n_features=1), tmp_path / "m.tsv.gz")
        got = read_filtered_matrix(p)
        assert got.shape == (40, 1)
        np.testing.assert_array_equal(got.values, _pandas(p).values)

    def test_no_samples(self, tmp_path):
        p = _write(_binary_frame().iloc[:0], tmp_path / "m.tsv.gz")
        got = read_filtered_matrix(p)
        assert got.shape == (0, 300)
        assert got.values.dtype == np.int8

    def test_numeric_sample_names_stay_strings(self, tmp_path):
        # pandas would turn these into integers, which do not match the
        # string-indexed phenotype table
        df = _binary_frame(n_samples=5)
        df.index = ["101", "102", "103", "104", "105"]
        p = _write(df, tmp_path / "m.tsv.gz")
        assert read_filtered_matrix(p).index.tolist() == ["101", "102", "103", "104", "105"]


class TestPandasFallback:
    """Anything that is not a single-digit matrix is read exactly as before."""

    def _same_as_pandas(self, p):
        got, expected = read_filtered_matrix(p), _pandas(p)
        pd.testing.assert_frame_equal(got, expected)

    def test_float_values(self, tmp_path):
        df = _binary_frame().astype(float)
        df.iloc[0, 0] = 0.5
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))

    def test_multi_digit_values(self, tmp_path):
        df = _binary_frame()
        df.iloc[3, 3] = 12
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))

    def test_negative_values(self, tmp_path):
        df = _binary_frame()
        df.iloc[3, 3] = -1
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))

    def test_duplicated_column_names(self, tmp_path):
        df = _binary_frame(n_features=4)
        df.columns = ["a", "b", "a", "c"]
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))

    def test_quoted_names(self, tmp_path):
        df = _binary_frame(n_features=3)
        df.columns = ['plain', 'has "quote"', 'x']
        df.index = ['S"0'] + df.index[1:].tolist()
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))

    def test_named_index(self, tmp_path):
        df = _binary_frame(n_features=3)
        df.index.name = "strain"
        self._same_as_pandas(_write(df, tmp_path / "m.tsv.gz"))
