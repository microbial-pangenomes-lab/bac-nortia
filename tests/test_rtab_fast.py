"""The vectorised Rtab/panfeed reader must match the line-by-line reader exactly."""

from __future__ import annotations

import gzip
import multiprocessing as mp
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

import bac_nortia.io.rtab_panfeed as rp
from bac_nortia.io.rtab_panfeed import _load_rtab_panfeed_lines, load_rtab_panfeed


def _arr(m) -> np.ndarray:
    return m.toarray() if issparse(m) else np.asarray(m)


def _assert_same(got, expected):
    mat, names, samples = got
    emat, enames, esamples = expected
    assert names == enames
    assert samples == esamples
    # both readers pick dense or CSR by the same density rule
    assert type(mat) is type(emat)
    assert isinstance(mat, (csr_matrix, np.ndarray))
    if isinstance(mat, np.ndarray):
        assert mat.flags.c_contiguous
    assert mat.dtype == emat.dtype
    assert mat.shape == emat.shape
    np.testing.assert_array_equal(_arr(mat), _arr(emat))


def _write_rtab(path: Path, X: np.ndarray, names, samples, delim="\t", newline="\n",
                trailing_newline=True, header_name="hashed_pattern") -> Path:
    lines = [delim.join([header_name, *samples])]
    lines += [delim.join([n, *map(str, row)]) for n, row in zip(names, X)]
    text = newline.join(lines) + (newline if trailing_newline else "")
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt", newline="") as f:
            f.write(text)
    else:
        path.write_bytes(text.encode())
    return path


def _random_rtab(tmp_path, n_samples=37, n_features=500, seed=0, name_len=None, **kw):
    rng = np.random.default_rng(seed)
    # a spread of allele frequencies, including invariant rows
    p = rng.choice([0.0, 0.02, 0.1, 0.5, 0.9, 0.98, 1.0], size=n_features)
    X = (rng.random((n_features, n_samples)) < p[:, None]).astype(int)
    if name_len is None:
        names = [f"h{i}_" + "x" * int(rng.integers(0, 12)) for i in range(n_features)]
    else:
        names = [f"{i:0{name_len}d}" for i in range(n_features)]
    samples = [f"S{i:03d}" for i in range(n_samples)]
    return _write_rtab(tmp_path / kw.pop("fname", "patterns.tsv"), X, names, samples, **kw)


AF_CUTS = [(0.0, 1.0), (0.01, 0.99), (0.05, 0.95), (0.5, 1.0), (0.3, 0.3)]


class TestSameAsLineParser:
    @pytest.mark.parametrize("min_af,max_af", AF_CUTS)
    def test_random_matrix(self, tmp_path, min_af, max_af):
        p = _random_rtab(tmp_path)
        _assert_same(load_rtab_panfeed(str(p), min_af, max_af),
                     _load_rtab_panfeed_lines(str(p), min_af, max_af))

    def test_fixed_width_lines(self, tmp_path):
        # all lines the same length: the strided path
        p = _random_rtab(tmp_path, name_len=6)
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99),
                     _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_single_sample(self, tmp_path):
        p = _write_rtab(tmp_path / "one.tsv", np.array([[1], [0], [1]]),
                        ["a", "b", "c"], ["S1"])
        _assert_same(load_rtab_panfeed(str(p), 0.0, 1.0),
                     _load_rtab_panfeed_lines(str(p), 0.0, 1.0))

    def test_header_only(self, tmp_path):
        p = tmp_path / "empty.tsv"
        p.write_text("hashed_pattern\tS1\tS2\n")
        _assert_same(load_rtab_panfeed(str(p), 0.0, 1.0),
                     _load_rtab_panfeed_lines(str(p), 0.0, 1.0))

    def test_no_trailing_newline(self, tmp_path):
        p = _random_rtab(tmp_path, trailing_newline=False)
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99),
                     _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_crlf(self, tmp_path):
        p = _random_rtab(tmp_path, newline="\r\n")
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99),
                     _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_crlf_data_lines_after_lf_header(self, tmp_path):
        p = _random_rtab(tmp_path, newline="\r\n")
        raw = p.read_bytes()
        p.write_bytes(raw.replace(b"\r\n", b"\n", 1))
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99),
                     _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_blank_lines_and_non_ascii_names(self, tmp_path):
        p = tmp_path / "irregular.tsv"
        p.write_text(
            "Gene\tA\tB\tC\tD\n"
            "g1\t1\t0\t1\t0\n"
            "\n"
            "gène5\t0\t1\t1\t0\n"
            "\n\n"
            "g6\t0\t0\t0\t0\n"
            "g7\t1\t1\t1\t1\n"
        )
        got = load_rtab_panfeed(str(p), 0.0, 1.0)
        _assert_same(got, _load_rtab_panfeed_lines(str(p), 0.0, 1.0))
        assert got[1] == ["g1", "gène5"]

    @pytest.mark.parametrize("row", [
        "g2\t2\t0\t1\t0",       # value 2
        "g2\t-1\t0\t1\t0",      # value -1
        "g2\t 1\t0\t1\t0",      # padded value
        "g2\t0.5\t0\t1\t0",     # float
        "g2\t1\t0",             # short row
        "g2\t1\t0\t1\t0\t1",    # long row
        "g2",                    # no values
    ])
    def test_bad_rows_raise(self, tmp_path, row):
        p = tmp_path / "bad.tsv"
        p.write_text(f"Gene\tA\tB\tC\tD\ng1\t1\t0\t1\t0\n{row}\n")
        with pytest.raises(ValueError, match="g2"):
            load_rtab_panfeed(str(p), 0.0, 1.0)
        with pytest.raises(ValueError, match="g2"):
            _load_rtab_panfeed_lines(str(p), 0.0, 1.0)

    @pytest.mark.parametrize("header,match", [
        ("Gene\tA\tB\tA", "Duplicate sample"),
        ("Gene\tA\t\tC", "Empty sample"),
    ])
    def test_bad_header_raises(self, tmp_path, header, match):
        p = tmp_path / "bad.tsv"
        p.write_text(f"{header}\ng1\t1\t0\t1\n")
        with pytest.raises(ValueError, match=match):
            load_rtab_panfeed(str(p), 0.0, 1.0)
        with pytest.raises(ValueError, match=match):
            _load_rtab_panfeed_lines(str(p), 0.0, 1.0)

    def test_duplicate_pattern_raises(self, tmp_path):
        p = tmp_path / "dup.tsv"
        p.write_text("Gene\tA\tB\tC\ng1\t1\t0\t1\ng2\t0\t1\t1\ng1\t0\t0\t1\n")
        with pytest.raises(ValueError, match="Duplicate pattern name: 'g1'"):
            load_rtab_panfeed(str(p), 0.0, 1.0)
        with pytest.raises(ValueError, match="Duplicate pattern name: 'g1'"):
            _load_rtab_panfeed_lines(str(p), 0.0, 1.0)

    def test_trailing_tab_in_header(self, tmp_path):
        clean = _random_rtab(tmp_path)
        p = tmp_path / "trailing.tsv"
        head, body = clean.read_text().split("\n", 1)
        p.write_text(head + "\t\n" + body)
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99), load_rtab_panfeed(str(clean), 0.01, 0.99))
        _assert_same(_load_rtab_panfeed_lines(str(p), 0.01, 0.99),
                     _load_rtab_panfeed_lines(str(clean), 0.01, 0.99))

    def test_test_data_panfeed(self, data_dir):
        p = str(data_dir / "hashes_to_patterns.tsv")
        _assert_same(load_rtab_panfeed(p, 0.01, 0.99), _load_rtab_panfeed_lines(p, 0.01, 0.99))

    def test_test_data_rtab(self, data_dir):
        p = str(data_dir / "gene_presence_absence.Rtab")
        _assert_same(load_rtab_panfeed(p, 0.05, 0.95), _load_rtab_panfeed_lines(p, 0.05, 0.95))


class TestBlocksAndWorkers:
    """Small blocks and several processes split lines at every possible place."""

    def _fast(self, p, workers, block_bytes, min_af=0.01, max_af=0.99):
        with open(p, "rb") as f:
            header = f.readline().decode().rstrip("\n")
            header_end = f.tell()
        samples = header.split("\t")[1:]
        return rp._load_rtab_fast(str(p), header_end, samples, min_af, max_af,
                                  workers=workers, block_bytes=block_bytes)

    @pytest.mark.parametrize("block_bytes", [1, 7, 100, 1 << 20])
    def test_block_sizes(self, tmp_path, block_bytes):
        p = _random_rtab(tmp_path, n_features=200)
        _assert_same(self._fast(p, 1, block_bytes), _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_block_with_one_crlf_line(self, tmp_path):
        # a CRLF line sends its block to the line parser; other blocks stay fast
        p = _random_rtab(tmp_path, n_features=300)
        lines = p.read_text().splitlines(keepends=True)
        lines[150] = lines[150].replace("\n", "\r\n")
        p.write_bytes("".join(lines).encode())
        _assert_same(self._fast(p, 1, 512), _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    @pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="needs fork")
    @pytest.mark.parametrize("workers", [2, 3])
    def test_worker_processes(self, tmp_path, workers):
        p = _random_rtab(tmp_path, n_features=400, seed=3)
        _assert_same(self._fast(p, workers, 256), _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_n_jobs_through_public_api(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rp, "_PARALLEL_MIN_BYTES", 0)
        p = _random_rtab(tmp_path, n_features=400, seed=4)
        _assert_same(load_rtab_panfeed(str(p), 0.01, 0.99, n_jobs=2),
                     _load_rtab_panfeed_lines(str(p), 0.01, 0.99))

    def test_script_without_main_guard(self, tmp_path):
        # worker processes must not re-import the caller's script
        p = _random_rtab(tmp_path, n_features=400, seed=5)
        script = tmp_path / "load.py"
        script.write_text(textwrap.dedent(f"""
            import bac_nortia.io.rtab_panfeed as rp
            rp._PARALLEL_MIN_BYTES = 0
            mat, names, samples = rp.load_rtab_panfeed({str(p)!r}, n_jobs=2)
            ref = rp._load_rtab_panfeed_lines({str(p)!r})
            from scipy.sparse import issparse
            arr = lambda m: m.toarray() if issparse(m) else m
            assert names == ref[1] and type(mat) is type(ref[0])
            assert (arr(mat) == arr(ref[0])).all()
            print("ok", len(names))
        """))
        res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                             timeout=300)
        assert res.returncode == 0, res.stderr
        assert res.stdout.startswith("ok")

    def test_small_files_stay_in_process(self, tmp_path, monkeypatch):
        seen = {}
        real = rp._load_rtab_fast

        def spy(*args, **kwargs):
            seen["workers"] = args[5] if len(args) > 5 else kwargs["workers"]
            return real(*args, **kwargs)

        monkeypatch.setattr(rp, "_load_rtab_fast", spy)
        p = _random_rtab(tmp_path, n_features=50)
        load_rtab_panfeed(str(p), n_jobs=8)
        assert seen["workers"] == 1


class TestKeepFeatures:
    """keep_features loads exactly those rows, without AF filtering (used by predict)."""

    def _keep(self, p):
        names = _load_rtab_panfeed_lines(str(p), 0.0, 1.0, keep=None)[1]
        all_names = [line.split("\t", 1)[0] for line in p.read_text().splitlines()[1:]]
        # include invariant rows, which an AF filter would drop
        return set(all_names[::3]), set(all_names) - set(names)

    @pytest.mark.parametrize("workers", [1, 2])
    def test_keeps_named_rows_only(self, tmp_path, monkeypatch, workers):
        monkeypatch.setattr(rp, "_PARALLEL_MIN_BYTES", 0)
        p = _random_rtab(tmp_path, n_features=400)
        keep, invariant = self._keep(p)
        assert keep & invariant
        got = load_rtab_panfeed(str(p), n_jobs=workers, keep_features=keep)
        assert set(got[1]) == keep
        _assert_same(got, _load_rtab_panfeed_lines(str(p), keep=frozenset(keep)))

    def test_gzip(self, tmp_path):
        p = _random_rtab(tmp_path, fname="patterns.tsv.gz")
        plain = _random_rtab(tmp_path)
        keep, _ = self._keep(plain)
        _assert_same(load_rtab_panfeed(str(p), keep_features=keep),
                     load_rtab_panfeed(str(plain), keep_features=keep))


class TestRouting:
    """Which parser handles which file."""

    def _forbid_line_parser(self, monkeypatch):
        def fail(*a, **k):
            raise AssertionError("line parser should not be used")
        monkeypatch.setattr(rp, "_load_rtab_panfeed_lines", fail)

    def test_clean_tab_file_uses_fast_path(self, tmp_path, monkeypatch):
        p = _random_rtab(tmp_path)
        self._forbid_line_parser(monkeypatch)
        load_rtab_panfeed(str(p))

    def test_blank_line_and_trailing_header_tab_stay_fast(self, tmp_path, monkeypatch):
        p = _random_rtab(tmp_path)
        head, body = p.read_text().split("\n", 1)
        lines = body.splitlines(keepends=True)
        lines.insert(100, "\n")
        p.write_text(head + "\t\n" + "".join(lines))
        self._forbid_line_parser(monkeypatch)

        def fail(*a, **k):
            raise AssertionError("slow path should not be used")
        monkeypatch.setattr(rp, "_parse_lines", fail)
        load_rtab_panfeed(str(p))

    def test_gzip_uses_line_parser(self, tmp_path):
        p = _random_rtab(tmp_path, fname="patterns.tsv.gz")
        plain = _random_rtab(tmp_path)
        _assert_same(load_rtab_panfeed(str(p)), _load_rtab_panfeed_lines(str(plain)))

    def test_space_delimited(self, tmp_path):
        p = _random_rtab(tmp_path, delim=" ")
        _assert_same(load_rtab_panfeed(str(p)), _load_rtab_panfeed_lines(str(p)))

    def test_float_rtab(self, rtab_float):
        _assert_same(load_rtab_panfeed(str(rtab_float), float_rtab=True),
                     _load_rtab_panfeed_lines(str(rtab_float), float_rtab=True))

    def test_pathlib_path(self, tmp_path):
        p = _random_rtab(tmp_path)
        _assert_same(load_rtab_panfeed(p), _load_rtab_panfeed_lines(str(p)))


def _mixed_rtab(tmp_path, dense_rows, sparse_rows, n_samples=37, seed=0) -> Path:
    """dense_rows rows ~70% ones, then sparse_rows rows with one or two ones."""
    rng = np.random.default_rng(seed)
    dense = (rng.random((dense_rows, n_samples)) < 0.7).astype(int)
    dense[:, 0], dense[:, 1] = 1, 0  # never invariant
    sparse = np.zeros((sparse_rows, n_samples), dtype=int)
    sparse[np.arange(sparse_rows), rng.integers(0, n_samples, sparse_rows)] = 1
    sparse[::2, 0] = 1
    X = np.vstack([dense, sparse])
    names = [f"p{i}" for i in range(X.shape[0])]
    return _write_rtab(tmp_path / "mixed.tsv", X, names, [f"S{i}" for i in range(n_samples)])


class TestDenseOrSparse:
    """Dense int8 output for dense matrices (panfeed), CSR for sparse ones."""

    def _both(self, p, block_bytes=512):
        fast = TestBlocksAndWorkers._fast(None, p, 1, block_bytes, 0.0, 1.0)
        lines = _load_rtab_panfeed_lines(str(p), 0.0, 1.0)
        _assert_same(fast, lines)
        return fast[0]

    def test_dense_matrix_is_returned_dense(self, tmp_path):
        mat = self._both(_mixed_rtab(tmp_path, 200, 20))
        assert isinstance(mat, np.ndarray) and mat.dtype == np.int8

    def test_sparse_matrix_stays_csr(self, tmp_path):
        mat = self._both(_mixed_rtab(tmp_path, 5, 400))
        assert isinstance(mat, csr_matrix)

    @pytest.mark.parametrize("cut,kind", [(0.0, np.ndarray), (1.01, csr_matrix)])
    @pytest.mark.parametrize("block_bytes", [100, 512, 1 << 20])
    def test_mixed_blocks_assemble_either_way(self, tmp_path, monkeypatch, cut, kind, block_bytes):
        """Blocks parsed dense and blocks parsed sparse give the same matrix in both layouts."""
        p = _mixed_rtab(tmp_path, 120, 120)
        reference = _arr(_load_rtab_panfeed_lines(str(p), 0.0, 1.0)[0])
        monkeypatch.setattr(rp, "DENSE_MIN_DENSITY", cut)
        mat = self._both(p, block_bytes)
        assert isinstance(mat, kind)
        np.testing.assert_array_equal(_arr(mat), reference)

    def test_pieces_of_both_kinds_are_used(self, tmp_path):
        p = _mixed_rtab(tmp_path, 120, 120)
        _, pieces, _ = rp._parse_range(str(p), len(p.read_bytes().split(b"\n", 1)[0]) + 1,
                                       p.stat().st_size, 37, 0.0, 1.0, block_bytes=512)
        assert {piece[0] for piece in pieces} == {"dense", "sparse"}

    def test_float_rtab_dense(self, rtab_float):
        mat, _, _ = load_rtab_panfeed(str(rtab_float), float_rtab=True)
        assert isinstance(mat, np.ndarray) and mat.dtype == np.float32
        assert mat[0, 0] == pytest.approx(0.1)
