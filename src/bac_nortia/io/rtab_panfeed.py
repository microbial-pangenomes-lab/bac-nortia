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
# smaller files are parsed in-process
_PARALLEL_MIN_BYTES = 256 << 20


def load_rtab_panfeed(
    path: str,
    min_af: float = 0.01,
    max_af: float = 0.99,
    float_rtab: bool = False,
    n_jobs: int = 1,
) -> tuple[csr_matrix, list[str], list[str]]:
    """
    Load an Rtab, panfeed into a sparse matrix with optimized memory usage.

    If float_rtab=False: Filters features by Allele Frequency (AF) and assumes integer counts (int8).
    If float_rtab=True: Skips AF filtering and assumes continuous decimal values (float32).
    Returns a sample-by-feature CSR matrix.

    Uncompressed tab-delimited integer files are parsed with numpy, using up to
    n_jobs processes for large files. Other files use the line parser.
    """
    path = str(path)
    if float_rtab or path.endswith(".gz"):
        return _load_rtab_panfeed_lines(path, min_af, max_af, float_rtab)
    with open(path, "rb") as f:
        header = f.readline().decode()
        header_end = f.tell()
    header = header.rstrip("\n")
    if "\r" in header or detect_delimiter(header) != "\t" or "\t" not in header:
        return _load_rtab_panfeed_lines(path, min_af, max_af, float_rtab)
    sample_names = [str(s) for s in header.split("\t")[1:]]
    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    # fork, unlike spawn, does not need a __main__ guard in the caller
    if os.path.getsize(path) < _PARALLEL_MIN_BYTES or "fork" not in mp.get_all_start_methods():
        workers = 1
    return _load_rtab_fast(path, header_end, sample_names, min_af, max_af, workers)


def _load_rtab_panfeed_lines(
    path: str,
    min_af: float = 0.01,
    max_af: float = 0.99,
    float_rtab: bool = False,
) -> tuple[csr_matrix, list[str], list[str]]:
    """Line-by-line parser: any delimiter, gzip, float values."""
    
    with open_file(path) as f:
        # Read header and identify samples
        header = f.readline().rstrip("\n")
        delimiter = detect_delimiter(header)
        parts = header.split(delimiter)
        sample_names = [str(s) for s in parts[1:]]
        n_samples = len(sample_names)

        # Initialize memory-efficient buffers
        feature_names = []
        
        # Use float ('f') if float_rtab is True, otherwise byte/int8 ('b')
        data_typecode = "f" if float_rtab else "b"
        data_buffer = array.array(data_typecode) 
        indices_buffer = array.array("I")
        indptr = array.array("Q", [0])
        filt_count = 0

        # Process file line by line
        for line in tqdm(f, desc=f"Loading {path}"):
            parts = line.rstrip("\n").split(delimiter)
            if not parts or len(parts) < 2:
                continue
                
            keep_row = False
            
            if float_rtab:
                keep_row = True
            else:
                # For standard Rtab the AF filter is applied
                row_sum = sum(int(parts[j]) for j in range(1, len(parts)))
                af = row_sum / n_samples
                # Filter by AF and remove invariant features
                if min_af <= af <= max_af and 0 < row_sum < n_samples:
                    keep_row = True
                else:
                    filt_count += 1

            if keep_row:
                feature_names.append(parts[0])
                
                # Store non-zero entries only
                for j in range(1, len(parts)):
                    # Read as float if float_rtab is True, otherwise read as int
                    val = float(parts[j]) if float_rtab else int(parts[j])
                    if val != 0:
                        indices_buffer.append(j - 1) 
                        data_buffer.append(val)
                
                # Update pointer to the end of the current row entries
                indptr.append(len(indices_buffer))

    if not float_rtab:
        logger.info(f"Total filtered features: {filt_count}")
    else:
        logger.info(f"Loaded {len(feature_names)} embedding features. AF filtering skipped.")
        
    # Cast buffers to numpy arrays for CSR construction
    np_dtype = np.float32 if float_rtab else np.int8
    final_data = np.frombuffer(data_buffer, dtype=np_dtype)
    final_indices = np.frombuffer(indices_buffer, dtype=np.uint32)
    final_indptr = np.frombuffer(indptr, dtype=np.uint64)
        
    # Construct Sparse Matrix (Feature-major)
    mat = csr_matrix(
        (final_data, final_indices, final_indptr),
        shape=(len(feature_names), n_samples),
    )
    
    # Transpose to Sample-major (Samples as rows)
    return mat.T.tocsr(), feature_names, sample_names




class _Rows:
    """Kept rows of one file range, in file order."""

    def __init__(self):
        self.names: list[str] = []
        self.data: list[np.ndarray] = []
        self.indices: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []
        self.filtered = 0


def _parse_lines(text: str, n: int, min_af: float, max_af: float, rows: _Rows) -> None:
    """Same per-line rules as _load_rtab_panfeed_lines (float_rtab=False)."""
    # text-mode reading uses universal newlines
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for line in lines:
        parts = line.split("\t")
        if not parts or len(parts) < 2:
            continue
        vals = [int(p) for p in parts[1:]]
        row_sum = sum(vals)
        af = row_sum / n
        if min_af <= af <= max_af and 0 < row_sum < n:
            rows.names.append(parts[0])
            nz = [j for j, v in enumerate(vals) if v != 0]
            # array("b") raises OverflowError outside int8, like the line parser
            rows.data.append(np.frombuffer(array.array("b", [vals[j] for j in nz]), dtype=np.int8))
            rows.indices.append(np.asarray(nz, dtype=np.uint32))
            rows.counts.append(np.array([len(nz)], dtype=np.int64))
        else:
            rows.filtered += 1


def _parse_block(block: bytes, n: int, min_af: float, max_af: float, rows: _Rows) -> None:
    """Parse whole lines (block ends with a newline).

    Lines must be "<name>\\t<d>\\t<d>...\\t<d>" with n single digits; if any
    line in the block differs, the block goes to _parse_lines instead.
    """
    a = np.frombuffer(block, dtype=np.uint8)
    nl = np.flatnonzero(a == _NL)
    starts = np.empty_like(nl)
    starts[0] = 0
    starts[1:] = nl[:-1] + 1
    tabs = np.flatnonzero(a == _TAB)
    k = np.searchsorted(tabs, starts)
    ok = k < tabs.size
    first_tab = np.where(ok, tabs[np.minimum(k, tabs.size - 1)], 0)
    # the values a[first_tab+1 : nl] must be n characters joined by n-1 tabs
    ok &= (first_tab > starts) & (first_tab < nl) & (nl - first_tab - 1 == 2 * n - 1)
    if not ok.all():
        _parse_lines(block.decode(), n, min_af, max_af, rows)
        return
    lens = nl - starts + 1
    offs = first_tab - starts
    if (lens == lens[0]).all() and (offs == offs[0]).all():
        # every line has the same layout: strided 2-D view, no copy
        m = a.reshape(nl.size, int(lens[0]))
        o = int(offs[0])
        vals = m[:, o + 1:o + 2 * n:2]
        seps = m[:, o + 2:o + 2 * n - 1:2]
    else:
        vals = a[(first_tab + 1)[:, None] + 2 * np.arange(n)]
        seps = a[(first_tab + 2)[:, None] + 2 * np.arange(n - 1)]
    if not ((seps == _TAB).all() and ((vals >= _ZERO) & (vals <= _ZERO + 9)).all()):
        _parse_lines(block.decode(), n, min_af, max_af, rows)
        return

    vals = (vals - _ZERO).astype(np.int8)
    row_sum = vals.sum(axis=1, dtype=np.int64)
    af = row_sum / n
    keep = (min_af <= af) & (af <= max_af) & (row_sum > 0) & (row_sum < n)
    rows.filtered += int((~keep).sum())
    kept = np.flatnonzero(keep)
    if kept.size:
        rows.names.extend(block[s:e].decode() for s, e in zip(starts[kept], first_tab[kept]))
        K = vals[kept].ravel()
        flat = np.flatnonzero(K)
        rows.indices.append((flat % n).astype(np.uint32))
        rows.data.append(K[flat])
        rows.counts.append(np.count_nonzero(vals[kept], axis=1).astype(np.int64))


def _concat(parts: list[np.ndarray], dtype) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)


def _parse_range(path: str, start: int, end: int, n: int, min_af: float, max_af: float,
                 block_bytes: int = 64 << 20):
    """Parse the lines in the byte range [start, end); both ends are line starts."""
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
            _parse_block(buf[:cut], n, min_af, max_af, rows)
            rest = buf[cut:]
        if rest:  # last line without a trailing newline
            _parse_lines(rest.decode(), n, min_af, max_af, rows)
    return (rows.names, _concat(rows.data, np.int8), _concat(rows.indices, np.uint32),
            _concat(rows.counts, np.int64), rows.filtered)


def _split_on_lines(path: str, start: int, size: int, k: int) -> list[int]:
    """k+1 offsets that cut [start, size) into ranges beginning on line starts."""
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
                    ) -> tuple[csr_matrix, list[str], list[str]]:
    n = len(sample_names)
    size = os.path.getsize(path)
    k = workers * 4 if workers > 1 else 1
    cuts = _split_on_lines(path, header_end, size, k)
    ranges = [(cuts[i], cuts[i + 1]) for i in range(k) if cuts[i + 1] > cuts[i]]
    t0 = time.time()
    logger.info("Loading %s (%.2f GB, %d worker%s)", path, size / 1e9, workers,
                "" if workers == 1 else "s")

    names: list[str] = []
    data, indices, counts, filtered = [], [], [], 0
    pool = None
    if workers > 1 and len(ranges) > 1:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"))
        futures = [pool.submit(_parse_range, path, s, e, n, min_af, max_af, block_bytes)
                   for s, e in ranges]
        results = (fu.result() for fu in futures)
    else:
        results = (_parse_range(path, s, e, n, min_af, max_af, block_bytes) for s, e in ranges)
    try:
        for nm, d, ix, c, fl in results:
            names.extend(nm)
            data.append(d)
            indices.append(ix)
            counts.append(c)
            filtered += fl
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    logger.info(f"Total filtered features: {filtered}")
    final_data = _concat(data, np.int8)
    final_indices = _concat(indices, np.uint32)
    del data, indices
    counts = _concat(counts, np.int64)
    final_indptr = np.zeros(counts.size + 1, dtype=np.uint64)
    np.cumsum(counts, out=final_indptr[1:])
    mat = csr_matrix((final_data, final_indices, final_indptr), shape=(len(names), n))
    logger.info("Loaded %d features in %.0fs", len(names), time.time() - t0)
    return mat.T.tocsr(), names, sample_names
