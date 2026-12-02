"""Independent oracles (no bac_nortia imports): panfeed parsing, AF filter, greedy correlation filter."""

from __future__ import annotations

import gzip
from fractions import Fraction
from pathlib import Path

import numpy as np


def read_panfeed(path, max_rows: int | None = None):
    """Strict reader: returns (feature_names, sample_names, int8 matrix features x samples)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        header = f.readline().rstrip(b"\n").split(b"\t")
        samples = [s.decode() for s in header[1:]]
        n = len(samples)
        names, rows = [], []
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            parts = line.rstrip(b"\n").split(b"\t")
            if len(parts) != n + 1:
                raise ValueError(f"row {i + 2}: {len(parts) - 1} values, expected {n}")
            vals = np.array(parts[1:]).astype(np.int8)
            if vals.min() < 0 or vals.max() > 1:
                raise ValueError(f"row {i + 2}: non-binary value")
            names.append(parts[0].decode())
            rows.append(vals)
    M = np.vstack(rows) if rows else np.zeros((0, n), np.int8)
    return names, samples, M


def write_panfeed(path, names, samples, M, newline="\n", header_suffix=""):
    """Write a features x samples int matrix as panfeed TSV."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="") as f:
        f.write("hashed_pattern\t" + "\t".join(samples) + header_suffix + newline)
        for name, row in zip(names, M):
            f.write(name + "\t" + "\t".join(map(str, row.tolist())) + newline)


def af_keep(M: np.ndarray, min_af: float, max_af: float) -> np.ndarray:
    """Exact-rational AF filter: keep min_af <= sum/n <= max_af with 0 < sum < n (cut-offs read as decimals)."""
    n = M.shape[1]
    s = M.sum(axis=1, dtype=np.int64)
    lo, hi = Fraction(str(min_af)), Fraction(str(max_af))
    # sum/n >= p/q  <=>  sum*q >= p*n
    keep_lo = s * lo.denominator >= lo.numerator * n
    keep_hi = s * hi.denominator <= hi.numerator * n
    return keep_lo & keep_hi & (s > 0) & (s < n)


def greedy_corr(X: np.ndarray, threshold: float):
    """Brute-force greedy filter on X (samples x features): keep j unless |r| > t with an earlier kept feature.

    Returns (kept indices, margin) where margin[j] = max |r| with the features kept before j.
    """
    C = np.corrcoef(np.asarray(X, dtype=np.float64), rowvar=False)
    C = np.abs(np.nan_to_num(np.atleast_2d(C), nan=0.0))
    kept: list[int] = []
    margin = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        if kept:
            m = C[j, kept].max()
            margin[j] = m
            if m > threshold:
                continue
        kept.append(j)
    return np.array(kept, dtype=np.int64), margin


def lineage_map(path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def shared_lineages(lineages: dict, a, b) -> set:
    """Lineages (other than '-' and unknown) that have samples in both a and b."""
    la = {lineages.get(s) for s in a} - {None, "-"}
    lb = {lineages.get(s) for s in b} - {None, "-"}
    return la & lb
