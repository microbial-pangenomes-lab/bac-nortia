"""Load Rtab-format files (tab or space delimited, gzip-aware) into sparse matrices."""

from __future__ import annotations
import array
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm
from bac_nortia.io.utils import detect_delimiter, open_file

logger = logging.getLogger(__name__)

_TAB, _NL, _ZERO = 9, 10, 48
_PARALLEL_MIN_BYTES = 256 << 20
# CSR costs 5-9 bytes per non-zero vs 1 byte per entry dense, so return dense above this.
DENSE_MIN_DENSITY = 0.2


def _is_dense(nnz: int, n_features: int, n_samples: int) -> bool:
    size = n_features * n_samples
    return size > 0 and nnz >= DENSE_MIN_DENSITY * size


def load_rtab_panfeed(
    path: str,
    min_af: float = 0.01,
    max_af: float = 0.99,
    float_rtab: bool = False,
    n_jobs: int = 1,
    keep_features: set[str] | None = None,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Load an Rtab/panfeed file as samples x features (CSR, or dense ndarray if >= DENSE_MIN_DENSITY non-zero).

    float_rtab skips AF filtering. keep_features keeps only these rows and skips AF filtering.
    """
    path = str(path)
    keep = frozenset(keep_features) if keep_features is not None else None
    if float_rtab or path.endswith(".gz"):
        return _load_rtab_panfeed_lines(path, min_af, max_af, float_rtab, keep)
    with open(path, "rb") as f:
        header = f.readline().decode()
        header_end = f.tell()
    header = header.rstrip("\n")
    if "\r" in header or detect_delimiter(header) != "\t" or "\t" not in header:
        return _load_rtab_panfeed_lines(path, min_af, max_af, float_rtab, keep)
    sample_names = _sample_names(header, "\t")
    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    # Require fork: spawn would need a __main__ guard in the caller.
    if os.path.getsize(path) < _PARALLEL_MIN_BYTES or "fork" not in mp.get_all_start_methods():
        workers = 1
    return _load_rtab_fast(path, header_end, sample_names, min_af, max_af, workers, keep=keep)


def _first_dup(names: list[str]) -> str | None:
    seen = set()
    for x in names:
        if x in seen:
            return x
        seen.add(x)
    return None


def _sample_names(header: str, delim: str) -> list[str]:
    """Sample names from the header; a trailing delimiter is ignored."""
    if header.endswith(delim):
        header = header[:-len(delim)]
    names = header.split(delim)[1:]
    if "" in names:
        raise ValueError("Empty sample name in header")
    dup = _first_dup(names)
    if dup is not None:
        raise ValueError(f"Duplicate sample name in header: {dup!r}")
    return names


def _check_unique_features(names: list[str]) -> None:
    dup = _first_dup(names)
    if dup is not None:
        raise ValueError(f"Duplicate pattern name: {dup!r}")


def _split_row(line: str, delim: str, n: int) -> tuple[str, list[str]]:
    parts = line.split(delim)
    if len(parts) != n + 1:
        raise ValueError(f"Row {parts[0]!r} has {len(parts) - 1} values, expected {n}")
    return parts[0], parts[1:]


_BINARY = frozenset(("0", "1"))


def _binary_row(name: str, vals: list[str]) -> list[int]:
    if not _BINARY.issuperset(vals):
        raise ValueError(f"Row {name!r}: values must be 0 or 1")
    return [1 if v == "1" else 0 for v in vals]


def _load_rtab_panfeed_lines(
    path: str,
    min_af: float = 0.01,
    max_af: float = 0.99,
    float_rtab: bool = False,
    keep: frozenset[str] | None = None,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Line-by-line parser: any delimiter, gzip, float values."""
    with open_file(path) as f:
        header = f.readline().rstrip("\r\n")
        delimiter = detect_delimiter(header)
        sample_names = _sample_names(header, delimiter)
        n_samples = len(sample_names)

        feature_names = []
        data_buffer = array.array("f" if float_rtab else "b")
        indices_buffer = array.array("I")
        indptr = array.array("Q", [0])
        filt_count = 0

        for line in tqdm(f, desc=f"Loading {path}"):
            line = line.rstrip("\r\n")
            if not line:
                continue
            name, vals = _split_row(line, delimiter, n_samples)
            if float_rtab:
                vals = [float(v) for v in vals]
                keep_row = keep is None or name in keep
            else:
                vals = _binary_row(name, vals)
                if keep is not None:
                    keep_row = name in keep
                else:
                    row_sum = sum(vals)
                    keep_row = min_af <= row_sum / n_samples <= max_af and 0 < row_sum < n_samples
            if not keep_row:
                filt_count += 1
                continue
            feature_names.append(name)
            for j, val in enumerate(vals):
                if val != 0:
                    indices_buffer.append(j)
                    data_buffer.append(val)
            indptr.append(len(indices_buffer))

    _check_unique_features(feature_names)
    logger.info("Loaded %d features, filtered %d", len(feature_names), filt_count)

    np_dtype = np.float32 if float_rtab else np.int8
    final_data = np.frombuffer(data_buffer, dtype=np_dtype)
    final_indices = np.frombuffer(indices_buffer, dtype=np.uint32)
    final_indptr = np.frombuffer(indptr, dtype=np.uint64)

    mat = csr_matrix(
        (final_data, final_indices, final_indptr),
        shape=(len(feature_names), n_samples),
    )
    del final_data, final_indices, final_indptr

    if _is_dense(mat.nnz, len(feature_names), n_samples):
        dense = mat.toarray()
        del mat, data_buffer, indices_buffer, indptr
        return np.ascontiguousarray(dense.T), feature_names, sample_names

    return mat.T.tocsr(), feature_names, sample_names


class _Rows:
    """Kept rows of one file range as pieces `(kind, n_rows, nnz, *arrays)`, kind "dense" or "sparse"."""

    def __init__(self):
        self.names: list[str] = []
        self.pieces: list[tuple] = []
        self.filtered = 0


def _parse_lines(text: str, n: int, min_af: float, max_af: float, rows: _Rows,
                 keep: frozenset[str] | None = None) -> None:
    """Slow path, same rules as _load_rtab_panfeed_lines (float_rtab=False)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    data, indices, counts = [], [], []
    for line in lines:
        if not line:
            continue
        name, vals = _split_row(line, "\t", n)
        vals = _binary_row(name, vals)
        if keep is not None:
            keep_row = name in keep
        else:
            row_sum = sum(vals)
            keep_row = min_af <= row_sum / n <= max_af and 0 < row_sum < n
        if not keep_row:
            rows.filtered += 1
            continue
        rows.names.append(name)
        nz = [j for j, v in enumerate(vals) if v]
        data.append(np.ones(len(nz), dtype=np.int8))
        indices.append(np.asarray(nz, dtype=np.uint32))
        counts.append(len(nz))
    if counts:
        counts = np.asarray(counts, dtype=np.int64)
        rows.pieces.append(("sparse", counts.size, int(counts.sum()),
                            _concat(data, np.int8), _concat(indices, np.uint32), counts))


def _parse_block(block: bytes, n: int, min_af: float, max_af: float, rows: _Rows,
                 keep: frozenset[str] | None = None) -> None:
    """Vectorised parse of newline-terminated `name\\t0\\t1...` lines; falls back to _parse_lines."""
    a = np.frombuffer(block, dtype=np.uint8)
    nl = np.flatnonzero(a == _NL)
    starts = np.empty_like(nl)
    starts[0] = 0
    starts[1:] = nl[:-1] + 1
    blank = nl == starts
    has_blank = bool(blank.any())
    if has_blank:  # skip empty lines
        nl, starts = nl[~blank], starts[~blank]
        if nl.size == 0:
            return
    tabs = np.flatnonzero(a == _TAB)
    k = np.searchsorted(tabs, starts)
    ok = k < tabs.size
    first_tab = np.where(ok, tabs[np.minimum(k, tabs.size - 1)], 0)
    # Values must be n chars joined by n-1 tabs.
    ok &= (first_tab > starts) & (first_tab < nl) & (nl - first_tab - 1 == 2 * n - 1)
    if not ok.all():
        _parse_lines(block.decode(), n, min_af, max_af, rows, keep)
        return
    lens = nl - starts + 1
    offs = first_tab - starts
    if not has_blank and (lens == lens[0]).all() and (offs == offs[0]).all():
        # Uniform layout: strided 2-D view, no copy.
        m = a.reshape(nl.size, int(lens[0]))
        o = int(offs[0])
        vals = m[:, o + 1:o + 2 * n:2]
        seps = m[:, o + 2:o + 2 * n - 1:2]
    else:
        vals = a[(first_tab + 1)[:, None] + 2 * np.arange(n)]
        seps = a[(first_tab + 2)[:, None] + 2 * np.arange(n - 1)]
    if not ((seps == _TAB).all() and ((vals == _ZERO) | (vals == _ZERO + 1)).all()):
        _parse_lines(block.decode(), n, min_af, max_af, rows, keep)  # raises on the bad row
        return

    vals = (vals - _ZERO).astype(np.int8)
    if keep is None:
        row_sum = vals.sum(axis=1, dtype=np.int64)
        af = row_sum / n
        mask = (min_af <= af) & (af <= max_af) & (row_sum > 0) & (row_sum < n)
        kept = np.flatnonzero(mask)
        kept_names = [block[s:e].decode() for s, e in zip(starts[kept], first_tab[kept])]
    else:
        names = [block[s:e].decode() for s, e in zip(starts, first_tab)]
        kept = np.flatnonzero(np.fromiter((nm in keep for nm in names), dtype=bool, count=len(names)))
        kept_names = [names[i] for i in kept]
    rows.filtered += nl.size - kept.size
    if kept.size:
        rows.names.extend(kept_names)
        K = vals[kept]
        counts = np.count_nonzero(K, axis=1).astype(np.int64)
        nnz = int(counts.sum())
        if _is_dense(nnz, kept.size, n):
            rows.pieces.append(("dense", kept.size, nnz, K))
        else:
            K = K.ravel()
            flat = np.flatnonzero(K)
            rows.pieces.append(("sparse", kept.size, nnz, K[flat], (flat % n).astype(np.uint32), counts))


def _concat(parts: list[np.ndarray], dtype) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)


def _parse_range(path: str, start: int, end: int, n: int, min_af: float, max_af: float,
                 block_bytes: int = 64 << 20, keep: frozenset[str] | None = None):
    """Parse the byte range [start, end), whose ends are line starts."""
    rows = _Rows()
    with open(path, "rb") as f:
        f.seek(start)
        pos, rest = start, b""
        while pos < end:
            chunk = f.read(min(block_bytes, end - pos))
            if not chunk:
                break
            pos += len(chunk)
            buf = rest + chunk if rest else chunk
            cut = buf.rfind(b"\n") + 1
            if cut == 0:
                rest = buf
                continue
            _parse_block(buf[:cut], n, min_af, max_af, rows, keep)
            rest = buf[cut:]
        if rest:  # last line without a trailing newline
            _parse_lines(rest.decode(), n, min_af, max_af, rows, keep)
    return rows.names, rows.pieces, rows.filtered


# keep set for worker processes: inherited through fork instead of pickled per task.
_KEEP: frozenset[str] | None = None


def _parse_range_forked(*args):
    return _parse_range(*args, keep=_KEEP)


def _dense_from_pieces(pieces: list[tuple], n_features: int, n: int) -> np.ndarray:
    """Sample-major int8 matrix; pieces are popped as copied to free memory."""
    out = np.zeros((n, n_features), dtype=np.int8)
    col = 0
    while pieces:
        kind, k, _, *arrays = pieces.pop(0)
        if kind == "dense":
            out[:, col:col + k] = arrays[0].T
        else:
            data, indices, counts = arrays
            out[indices, col + np.repeat(np.arange(k), counts)] = data
        col += k
    return out


def _sparse_from_pieces(pieces: list[tuple], n_features: int, n: int) -> csr_matrix:
    """Sample-major CSR matrix from feature-major pieces."""
    data, indices, counts = [], [], []
    while pieces:
        kind, k, _, *arrays = pieces.pop(0)
        if kind == "dense":
            K = arrays[0]
            counts.append(np.count_nonzero(K, axis=1).astype(np.int64))
            K = K.ravel()
            flat = np.flatnonzero(K)
            data.append(K[flat])
            indices.append((flat % n).astype(np.uint32))
        else:
            data.append(arrays[0])
            indices.append(arrays[1])
            counts.append(arrays[2])
    final_data = _concat(data, np.int8)
    final_indices = _concat(indices, np.uint32)
    del data, indices
    counts = _concat(counts, np.int64)
    final_indptr = np.zeros(counts.size + 1, dtype=np.uint64)
    np.cumsum(counts, out=final_indptr[1:])
    mat = csr_matrix((final_data, final_indices, final_indptr), shape=(n_features, n))
    return mat.T.tocsr()


def _split_on_lines(path: str, start: int, size: int, k: int) -> list[int]:
    """Return k+1 offsets cutting [start, size) at line starts."""
    cuts = [start]
    with open(path, "rb") as f:
        for i in range(1, k):
            f.seek(max(start + (size - start) * i // k, cuts[-1]))
            if f.tell() > start:
                f.seek(f.tell() - 1)
                f.readline()
            cuts.append(min(f.tell(), size))
    cuts.append(size)
    return cuts


def _load_rtab_fast(path: str, header_end: int, sample_names: list[str], min_af: float,
                    max_af: float, workers: int = 1, block_bytes: int = 64 << 20,
                    keep: frozenset[str] | None = None,
                    ) -> tuple[csr_matrix, list[str], list[str]]:
    global _KEEP
    n = len(sample_names)
    size = os.path.getsize(path)
    k = workers * 4 if workers > 1 else 1
    cuts = _split_on_lines(path, header_end, size, k)
    ranges = [(cuts[i], cuts[i + 1]) for i in range(k) if cuts[i + 1] > cuts[i]]
    t0 = time.time()
    logger.info("Loading %s (%.2f GB, %d worker%s)", path, size / 1e9, workers,
                "" if workers == 1 else "s")

    names: list[str] = []
    pieces: list[tuple] = []
    filtered = 0
    pool = None
    try:
        if workers > 1 and len(ranges) > 1:
            _KEEP = keep
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"))
            futures = [pool.submit(_parse_range_forked, path, s, e, n, min_af, max_af, block_bytes)
                       for s, e in ranges]
            results = (fu.result() for fu in futures)
        else:
            results = (_parse_range(path, s, e, n, min_af, max_af, block_bytes, keep)
                       for s, e in ranges)
        for nm, pc, fl in results:
            names.extend(nm)
            pieces.extend(pc)
            filtered += fl
    finally:
        _KEEP = None
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    _check_unique_features(names)
    logger.info("Filtered %d features", filtered)
    nnz = sum(p[2] for p in pieces)
    if _is_dense(nnz, len(names), n):
        mat = _dense_from_pieces(pieces, len(names), n)
        layout = "dense"
    else:
        mat = _sparse_from_pieces(pieces, len(names), n)
        layout = "sparse"
    logger.info("Loaded %d features in %.0fs (%s, %.0f%% non-zero)", len(names), time.time() - t0,
                layout, 100.0 * nnz / max(1, len(names) * n))
    return mat, names, sample_names
