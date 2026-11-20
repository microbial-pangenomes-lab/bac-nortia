"""Correlation-based feature filtering with cluster tracking."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import issparse
from tqdm import tqdm

logger = logging.getLogger(__name__)


class CorrelationFilter:
    """Remove highly correlated features, tracking which were dropped.

    Processes features in chunks to manage memory. Uses greedy pairwise
    dropping: for each pair with |r| > threshold, the second feature is dropped.
    Tracks clusters: {representative: [member, ...]}.
    """

    def __init__(self, threshold: float = 0.95, chunk_size: int = 1000):
        self.threshold = threshold
        self.chunk_size = chunk_size
        self.clusters: dict[str, list[str]] = {}
        self.kept_indices: np.ndarray | None = None
        self.kept_names: list[str] | None = None

    def fit_transform(
        self, X: np.ndarray | "csr_matrix", feature_names: list[str]
    ) -> tuple[np.ndarray, list[str]]:
        """Filter correlated features and track clusters.

        Args:
            X: Matrix (samples x features). Converted to dense if sparse.
            feature_names: Feature names matching columns.

        Returns:
            (X_filtered, kept_names)
        """
        if issparse(X):
            X = np.asarray(X.todense())

        n_features = X.shape[1]
        dropped = set()  # indices of dropped features
        clusters = defaultdict(list)  # representative_idx -> [dropped_idx, ...]

        # Process in chunks: each new chunk is compared against all kept features so far
        for chunk_start in tqdm(
            range(0, n_features, self.chunk_size),
            desc="Correlation filtering",
            unit=" chunks",
        ):
            chunk_end = min(chunk_start + self.chunk_size, n_features)
            chunk_indices = [i for i in range(chunk_start, chunk_end) if i not in dropped]

            if not chunk_indices:
                continue

            # Within-chunk correlations
            chunk_data = X[:, chunk_indices]
            corr = np.corrcoef(chunk_data, rowvar=False)
            # Handle NaN correlations (constant features)
            corr = np.nan_to_num(corr, nan=0.0)

            n_chunk = len(chunk_indices)
            for i in range(n_chunk):
                if chunk_indices[i] in dropped:
                    continue
                for j in range(i + 1, n_chunk):
                    if chunk_indices[j] in dropped:
                        continue
                    if abs(corr[i, j]) > self.threshold:
                        dropped.add(chunk_indices[j])
                        clusters[chunk_indices[i]].append(chunk_indices[j])

            # Cross-chunk: compare new chunk features against all previously kept features
            kept_before = [i for i in range(0, chunk_start) if i not in dropped]
            new_kept = [i for i in chunk_indices if i not in dropped]

            if kept_before and new_kept:
                prev_data = X[:, kept_before]
                new_data = X[:, new_kept]

                # Compute cross-correlation efficiently
                # Standardize columns
                prev_std = (prev_data - prev_data.mean(axis=0)) / (prev_data.std(axis=0) + 1e-10)
                new_std = (new_data - new_data.mean(axis=0)) / (new_data.std(axis=0) + 1e-10)
                cross_corr = (prev_std.T @ new_std) / X.shape[0]

                for j_local, j_idx in enumerate(new_kept):
                    if j_idx in dropped:
                        continue
                    for i_local, i_idx in enumerate(kept_before):
                        if abs(cross_corr[i_local, j_local]) > self.threshold:
                            dropped.add(j_idx)
                            clusters[i_idx].append(j_idx)
                            break  # already dropped, no need to check more

        kept_indices = np.array(sorted(set(range(n_features)) - dropped))
        self.kept_indices = kept_indices
        self.kept_names = [feature_names[i] for i in kept_indices]

        # Build named clusters
        self.clusters = {}
        for rep_idx, members in clusters.items():
            rep_name = feature_names[rep_idx]
            self.clusters[rep_name] = [feature_names[m_idx] for m_idx in members]

        X_filtered = X[:, kept_indices]
        return X_filtered, self.kept_names

    def transform(self, X: np.ndarray | "csr_matrix") -> np.ndarray:
        """Select the kept columns from X using indices learned in fit_transform.

        Args:
            X: Matrix (samples x features) with the same column order seen at fit.

        Returns:
            Dense matrix with only the kept columns.
        """
        if self.kept_indices is None:
            raise ValueError("CorrelationFilter must be fitted before calling transform")
        if issparse(X):
            X = np.asarray(X.todense())
        return X[:, self.kept_indices]

    def save(self, path: str | Path) -> None:
        """Save cluster info as TSV: one cluster per line (representative \\t member1 \\t member2 \\t ...)."""
        with open(path, "w") as f:
            for rep, members in self.clusters.items():
                f.write(rep + "\t" + "\t".join(members) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CorrelationFilter:
        """Load cluster info from TSV (one cluster per line)."""
        filt = cls()
        filt.clusters = {}
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                filt.clusters[parts[0]] = parts[1:]
        return filt


def gpu_available() -> bool:
    """True if torch can see a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def fit_correlation_filter(
    X: np.ndarray | "csr_matrix",
    feature_names: list[str],
    threshold: float = 0.95,
    chunk_size: int = 1000,
    use_gpu: bool = True,
    device: str = "cuda",
) -> CorrelationFilter:
    """Fit a correlation filter on X, on the GPU when one is available.

    With use_gpu and a CUDA device, GPUCorrelationFilter is used; it keeps the
    same features and clusters as CorrelationFilter. If there is no device, or
    the device runs out of memory, the filter is fitted on the CPU.

    Returns:
        The fitted filter (kept_indices, kept_names and clusters set).
    """
    if use_gpu and gpu_available():
        import torch
        from bac_nortia.preprocessing.correlation_gpu import GPUCorrelationFilter

        gpu_filter = GPUCorrelationFilter(threshold=threshold, chunk_size=chunk_size, device=device)
        logger.info("Correlation filtering on the GPU (%s)", gpu_filter.device)
        try:
            gpu_filter.fit_transform(X, feature_names)
            return gpu_filter
        except torch.cuda.OutOfMemoryError:
            logger.warning("GPU ran out of memory during correlation filtering; "
                           "filtering on the CPU instead")
            del gpu_filter
            torch.cuda.empty_cache()
    elif use_gpu:
        logger.info("No CUDA device found; correlation filtering on the CPU")
    else:
        logger.info("Correlation filtering on the CPU")
    cpu_filter = CorrelationFilter(threshold=threshold, chunk_size=chunk_size)
    cpu_filter.fit_transform(X, feature_names)
    return cpu_filter
