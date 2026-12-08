"""read/write_filtered_matrix must match pd.read_csv (as int8) and DataFrame.to_csv."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bac_nortia.io.filtered_matrix as fm
from bac_nortia.io.filtered_matrix import read_filtered_matrix, write_filtered_matrix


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


def test_frame_does_not_copy_the_matrix(tmp_path, monkeypatch):
    """A copy would be a third matrix in RSS (12 GB peak for a 4 GB matrix)."""
    stacked = []
    real_vstack = np.vstack
    monkeypatch.setattr(fm.np, "vstack", lambda rows: stacked.append(real_vstack(rows)) or stacked[-1])
    df = read_filtered_matrix(_write(_binary_frame(), tmp_path / "m.tsv.gz"))
    assert len(stacked) == 1
    assert np.shares_memory(df.values, stacked[0])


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
        # pandas would make these ints, which miss the string-indexed phenotype table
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


class TestWriter:
    """write_filtered_matrix writes the same text as DataFrame.to_csv, much faster."""

    def _text(self, path: Path) -> bytes:
        with gzip.open(path, "rb") as f:
            return f.read()

    def _check(self, tmp_path, df, n_jobs=2, fast=True, monkeypatch=None):
        expected = df.to_csv(sep="\t", lineterminator="\n").encode()
        if fast and monkeypatch is not None:
            _forbid_pandas_writer(monkeypatch)
        p = tmp_path / "w.tsv.gz"
        write_filtered_matrix(df.values, df.index.tolist(), df.columns.tolist(), p, n_jobs=n_jobs)
        assert self._text(p) == expected
        assert not (tmp_path / "w.tsv.gz.tmp").exists()
        return p

    def test_binary_matches_pandas(self, tmp_path, monkeypatch):
        self._check(tmp_path, _binary_frame(), monkeypatch=monkeypatch)

    @pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64])
    def test_digits_up_to_nine(self, tmp_path, monkeypatch, dtype):
        df = _binary_frame().astype(dtype)
        df.iloc[0, 0], df.iloc[5, 7] = 9, 4
        self._check(tmp_path, df, monkeypatch=monkeypatch)

    def test_many_gzip_members(self, tmp_path, monkeypatch):
        """Chunks become separate gzip members; every reader sees one file."""
        monkeypatch.setattr(fm, "_CHUNK_BYTES", 600 * 3)  # 3 rows per member
        df = _binary_frame(n_samples=41)
        p = self._check(tmp_path, df, n_jobs=3, monkeypatch=monkeypatch)
        monkeypatch.undo()
        pd.testing.assert_frame_equal(_pandas(p), df.astype(np.int64))
        got = read_filtered_matrix(p)
        np.testing.assert_array_equal(got.values, df.values)
        assert got.index.tolist() == df.index.tolist()

    def test_quoted_names(self, tmp_path, monkeypatch):
        df = _binary_frame(n_features=3)
        df.columns = ["plain", 'has "quote"', "tab\there"]
        df.index = ['S"0', "S 1"] + df.index[2:].tolist()
        self._check(tmp_path, df, monkeypatch=monkeypatch)

    def test_numeric_sample_names(self, tmp_path, monkeypatch):
        df = _binary_frame(n_samples=3)
        df.index = ["101", "102", "103"]
        p = self._check(tmp_path, df, monkeypatch=monkeypatch)
        assert read_filtered_matrix(p).index.tolist() == ["101", "102", "103"]

    def test_single_feature(self, tmp_path, monkeypatch):
        self._check(tmp_path, _binary_frame(n_features=1), monkeypatch=monkeypatch)

    def test_no_samples(self, tmp_path, monkeypatch):
        self._check(tmp_path, _binary_frame().iloc[:0], monkeypatch=monkeypatch)

    @pytest.mark.parametrize("change", ["float", "ten", "negative", "bool"])
    def test_other_matrices_written_by_pandas(self, tmp_path, change):
        df = _binary_frame(n_features=20)
        if change == "float":
            df = df.astype(float)
            df.iloc[0, 0] = 0.5
        elif change == "ten":
            df.iloc[0, 0] = 10
        elif change == "negative":
            df.iloc[0, 0] = -1
        else:
            df = df.astype(bool)
        self._check(tmp_path, df, fast=False)

    def test_interrupted_write_leaves_no_file(self, tmp_path, monkeypatch):
        """A partial file would be loaded as the cache by the next --save-variants run."""
        def fail(*a, **k):
            raise KeyboardInterrupt
        monkeypatch.setattr(fm, "_gzip_member", fail)
        df = _binary_frame()
        with pytest.raises(KeyboardInterrupt):
            write_filtered_matrix(df.values, df.index, df.columns, tmp_path / "m.tsv.gz")
        assert list(tmp_path.iterdir()) == []


def _forbid_pandas_writer(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("pandas writer should not be used")
    monkeypatch.setattr(fm.pd.DataFrame, "to_csv", fail)
