"""Write and read the filtered variant matrix of `train --save-variants`."""

from __future__ import annotations

import csv
import gzip
import io
import logging
import os
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TAB, _ZERO, _NINE, _NEWLINE = 9, 48, 57, 10

# Level 9 (pandas default) is ~17x slower than 6 for only ~15% smaller files.
COMPRESS_LEVEL = 6
# Uncompressed bytes per compression task.
_CHUNK_BYTES = 64 * 2**20


def _csv_line(fields: Sequence[str]) -> bytes:
    """One tab-separated line, quoted as pandas.to_csv quotes it."""
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", lineterminator="\n").writerow(fields)
    return buf.getvalue().encode()


def _gzip_member(level: int, *parts) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, 31)
    return b"".join([c.compress(p) for p in parts] + [c.flush()])


def write_filtered_matrix(
    X: np.ndarray,
    index: Sequence,
    columns: Sequence,
    path: str | Path,
    n_jobs: int = 1,
    compresslevel: int = COMPRESS_LEVEL,
) -> None:
    """Write X like DataFrame.to_csv(sep="\\t") to gzip, fast-pathing 0-9 ints; written via temp+rename so no truncated cache survives."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    n_rows, n_cols = X.shape
    fast = (X.dtype.kind in "iu" and n_cols > 0
            and (X.size == 0 or (int(X.min()) >= 0 and int(X.max()) <= 9)))
    try:
        if fast:
            _write_digits(X, index, columns, tmp, n_jobs, compresslevel)
        else:
            logger.info("Filtered matrix is not a single-digit matrix; writing it with pandas")
            pd.DataFrame(X, index=index, columns=columns).to_csv(
                tmp, sep="\t", compression={"method": "gzip", "compresslevel": compresslevel})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_digits(X, index, columns, path, n_jobs, level) -> None:
    n_rows, n_cols = X.shape
    width = 2 * n_cols
    # Row name plus tab, quoted as pandas would.
    prefixes = [_csv_line([str(name), ""])[:-1] for name in index]
    rows_per_task = max(1, _CHUNK_BYTES // width)

    def member(start: int) -> bytes:
        stop = min(start + rows_per_task, n_rows)
        buf = np.empty((stop - start, width), dtype=np.uint8)
        buf[:, 0::2] = X[start:stop]
        buf[:, 0::2] += _ZERO
        buf[:, 1::2] = _TAB
        buf[:, -1] = _NEWLINE
        parts = []
        for i, row in enumerate(buf):
            parts += (prefixes[start + i], row)
        return _gzip_member(level, *parts)

    workers = n_jobs if n_jobs > 0 else (os.cpu_count() or 1)
    with open(path, "wb") as f, ThreadPoolExecutor(workers) as pool:
        f.write(_gzip_member(level, _csv_line([""] + [str(c) for c in columns])))
        # zlib releases the GIL; cap in-flight tasks at 2 per thread to bound memory.
        pending = deque()
        for start in range(0, n_rows, rows_per_task):
            pending.append(pool.submit(member, start))
            if len(pending) >= 2 * workers:
                f.write(pending.popleft().result())
        while pending:
            f.write(pending.popleft().result())


def read_filtered_matrix(path: str | Path) -> pd.DataFrame:
    """Read filtered_matrix.tsv.gz, parsing single-digit matrices with numpy (pd.read_csv uses far more memory on wide files)."""
    with gzip.open(path, "rb") as f:
        header = f.readline().rstrip(b"\n").split(b"\t")
        columns = [c.decode() for c in header[1:]]
        n = len(columns)
        # Quoted names are left to pandas.
        ok = (n > 0 and header[0] == b"" and len(set(columns)) == n
              and not any(c.startswith(b'"') for c in header[1:]))
        index, rows = [], []
        while ok:
            line = f.readline()
            if not line:
                break
            t = line.find(b"\t")
            body = line[t + 1:].rstrip(b"\n")
            if t <= 0 or line.startswith(b'"') or len(body) != 2 * n - 1:
                ok = False
                break
            a = np.frombuffer(body, dtype=np.uint8)
            v = a[0::2]
            if (n > 1 and not (a[1::2] == _TAB).all()) or v.min() < _ZERO or v.max() > _NINE:
                ok = False
                break
            index.append(line[:t].decode())
            rows.append((v - _ZERO).astype(np.int8))
    if not ok:
        logger.info("Filtered matrix is not a single-digit matrix; reading it with pandas")
        return pd.read_csv(path, sep="\t", index_col=0, compression="gzip", low_memory=False)
    X = np.vstack(rows) if rows else np.empty((0, n), dtype=np.int8)
    del rows
    # copy=False: pandas >= 3 would otherwise copy X at peak memory.
    return pd.DataFrame(X, index=pd.Index(index), columns=columns, copy=False)
