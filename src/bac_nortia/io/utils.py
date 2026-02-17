"""Shared I/O utilities: sample alignment, gzip detection, delimiter detection."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import IO

import numpy as np
from scipy.sparse import csr_matrix


def open_file(path: str | Path) -> IO:
    """Open a file, transparently handling gzip compression."""
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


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
    """Reorder/subset rows of a sparse matrix to match target sample order."""
    sample_to_idx = {s: i for i, s in enumerate(current_samples)}
    indices = [sample_to_idx[s] for s in target_samples]
    return matrix[indices, :]
