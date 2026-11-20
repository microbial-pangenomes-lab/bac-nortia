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
from scipy.sparse import csr_matrix

import bac_nortia.io.rtab_panfeed as rp
from bac_nortia.io.rtab_panfeed import _load_rtab_panfeed_lines, load_rtab_panfeed


def _assert_same(got, expected):
    mat, names, samples = got
    emat, enames, esamples = expected
    assert names == enames
    assert samples == esamples
    assert isinstance(mat, csr_matrix)
    assert mat.dtype == emat.dtype
    assert mat.shape == emat.shape
    assert (mat != emat).nnz == 0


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

    def test_irregular_lines(self, tmp_path):
        # blank lines, counts > 1, padded values, short rows, non-ASCII names
        p = tmp_path / "irregular.tsv"
        p.write_text(
            "Gene\tA\tB\tC\tD\n"
            "g1\t1\t0\t1\t0\n"
            "\n"
            "g2\t2\t0\t3\t0\n"
            "g3\t 1\t0\t0\t1\n"
            "g4\t1\t0\n"
            "gène5\t0\t1\t1\t0\n"
            "g6\t0\t0\t0\t0\n"
            "g7\t1\t1\t1\t1\n"
        )
        _assert_same(load_rtab_panfeed(str(p), 0.0, 1.0),
                     _load_rtab_panfeed_lines(str(p), 0.0, 1.0))

    def test_value_outside_int8_raises_like_line_parser(self, tmp_path):
        p = tmp_path / "big.tsv"
        # row sum 1 passes the AF filter; 200 does not fit in int8
        p.write_text("Gene\tA\tB\tC\ng1\t200\t-199\t0\n")
        with pytest.raises(OverflowError):
            _load_rtab_panfeed_lines(str(p), 0.0, 1.0)
        with pytest.raises(OverflowError):
            load_rtab_panfeed(str(p), 0.0, 1.0)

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

    def test_block_with_one_bad_line(self, tmp_path):
        # the bad line sends its block to the line parser; other blocks stay fast
        p = _random_rtab(tmp_path, n_features=300)
        lines = p.read_text().splitlines(keepends=True)
        lines[150] = lines[150].replace("\t0", "\t2", 1)
        p.write_text("".join(lines))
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
            assert names == ref[1] and (mat != ref[0]).nnz == 0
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
