"""Load panfeed hashes_to_patterns files into sparse matrices."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm

from bac_nortia.io.utils import open_file


def load_panfeed(path: str) -> tuple[csr_matrix, list[str], list[str]]:
    """Load a panfeed hashes_to_patterns TSV file.

    Format is identical to Rtab: features-as-rows, samples-as-columns, tab-delimited.
    First column is 'hashed_pattern'.

    Returns:
        Tuple of (matrix, feature_names, sample_names) where matrix is
        samples-as-rows.
    """
    with open_file(path) as f:
        header = f.readline().rstrip("\n")
        parts = header.split("\t")
        sample_names = [str(s) for s in parts[1:]]
        n_samples = len(sample_names)

        feature_names = []
        data = []
        indices = []
        indptr = [0]

        for line in tqdm(f, desc=f"Loading {path}", unit=" features"):
            parts = line.rstrip("\n").split("\t")
            feature_names.append(parts[0])

            for j, val in enumerate(parts[1:]):
                v = int(val)
                if v != 0:
                    indices.append(j)
                    data.append(v)
            indptr.append(len(indices))

    n_features = len(feature_names)
    mat = csr_matrix(
        (np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(n_features, n_samples),
    )

    mat = mat.T.tocsr()
    return mat, feature_names, sample_names
