"""Read the filtered variant matrix written by `train --save-variants`."""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_TAB, _ZERO, _NINE = 9, 48, 57


def read_filtered_matrix(path: str | Path) -> pd.DataFrame:
    """Read filtered_matrix.tsv.gz (samples x features) into an int8 DataFrame.

    Single-digit matrices are parsed row by row with numpy, since pd.read_csv
    needs far more memory on very wide files. Anything else goes to pandas.
    """
    with gzip.open(path, "rb") as f:
        header = f.readline().rstrip(b"\n").split(b"\t")
        columns = [c.decode() for c in header[1:]]
        n = len(columns)
        # quoted names are left to pandas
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
    return pd.DataFrame(X, index=pd.Index(index), columns=columns)
