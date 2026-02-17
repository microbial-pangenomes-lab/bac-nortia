"""Load Rtab-format files (tab or space delimited, gzip-aware) into sparse matrices."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from tqdm import tqdm

from bac_nortia.io.utils import detect_delimiter, open_file


def load_rtab(path: str) -> tuple[csr_matrix, list[str], list[str]]:
    """Load an Rtab file into a sparse matrix.

    Rtab files have features as rows and samples as columns.
    The first column is the feature name, remaining columns are sample values.

    Returns:
        Tuple of (matrix, feature_names, sample_names) where matrix is
        samples-as-rows (transposed from file layout).
    """
    with open_file(path) as f:
        header = f.readline().rstrip("\n")
        delimiter = detect_delimiter(header)
        parts = header.split(delimiter)
        sample_names = [str(s) for s in parts[1:]]  # skip first col (label col)
        n_samples = len(sample_names)

        feature_names = []
        data = []
        indices = []
        indptr = [0]

        for line in tqdm(f, desc=f"Loading {path}", unit=" features"):
            parts = line.rstrip("\n").split(delimiter)
            feature_names.append(parts[0])

            for j, val in enumerate(parts[1:]):
                v = int(val)
                if v != 0:
                    indices.append(j)
                    data.append(v)
            indptr.append(len(indices))

    n_features = len(feature_names)

    # Matrix is features-as-rows, samples-as-columns
    mat = csr_matrix(
        (np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(n_features, n_samples),
    )

    # Transpose to samples-as-rows
    mat = mat.T.tocsr()

    return mat, feature_names, sample_names
