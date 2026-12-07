"""Shared I/O utilities: sample alignment, gzip detection, delimiter detection."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import IO

import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse


def open_file(path: str | Path) -> IO:
    """Open a file, transparently handling gzip compression."""
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def _vcf_duplicate_sample(path: str | Path) -> str | None:
    """First repeated sample in the #CHROM line, or None."""
    try:
        with open_file(path) as f:
            for line in f:
                if line.startswith("#CHROM"):
                    seen = set()
                    for name in line.rstrip("\r\n").split("\t")[9:]:
                        if name in seen:
                            return name
                        seen.add(name)
                    return None
                if not line.startswith("#"):
                    return None
    except (OSError, UnicodeDecodeError):
        return None
    return None


def open_vcf(path: str | Path):
    """pysam.VariantFile with a clear error for repeated sample names."""
    import pysam

    try:
        return pysam.VariantFile(str(path))
    except ValueError:
        dup = _vcf_duplicate_sample(path)
        if dup is not None:
            raise ValueError(f"Duplicate sample name in the VCF header of {path}: {dup!r}. "
                             "Each sample must appear once.") from None
        raise


def detect_delimiter(header_line: str) -> str:
    """Detect delimiter from a header line (tab vs space)."""
    tab_count = header_line.count("\t")
    space_count = header_line.count(" ")
    return "\t" if tab_count >= space_count else " "


def align_samples(*sample_lists: list[str]) -> list[str]:
    """Return the intersection of sample lists, preserving order of the first list."""
    if not sample_lists:
        return []
    common = set(sample_lists[0])
    for sl in sample_lists[1:]:
        common &= set(sl)
    return [s for s in sample_lists[0] if s in common]


def subset_matrix_to_samples(
    matrix: csr_matrix,
    current_samples: list[str],
    target_samples: list[str],
) -> csr_matrix:
    """Reorder/subset rows to target sample order; returns the input uncopied if already in order."""
    sample_to_idx = {s: i for i, s in enumerate(current_samples)}
    indices = [sample_to_idx[s] for s in target_samples]
    if len(indices) == matrix.shape[0] and indices == list(range(len(indices))):
        return matrix
    return matrix[indices, :]


def stack_columns(matrices: list) -> "csr_matrix | np.ndarray":
    """Hstack sample-aligned matrices; dense if any input is dense (scipy would sparsify it, bloating memory)."""
    if len(matrices) == 1:
        return matrices[0]
    if any(not issparse(m) for m in matrices):
        return np.hstack([m.toarray() if issparse(m) else np.asarray(m) for m in matrices])
    return hstack(matrices, format="csr")
