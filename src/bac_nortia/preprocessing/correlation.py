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
    """Greedily drop the later feature of each |r| > threshold pair, recording clusters {representative: [members]}."""

    def __init__(self, threshold: float = 0.95, chunk_size: int = 1000):
        self.threshold = threshold
        self.chunk_size = chunk_size
        self.clusters: dict[str, list[str]] = {}
        self.kept_indices: np.ndarray | None = None
        self.kept_names: list[str] | None = None

    def fit_transform(
        self, X: np.ndarray | "csr_matrix", feature_names: list[str]
    ) -> tuple[np.ndarray, list[str]]:
        """Return (X_filtered, kept_names), densifying sparse X."""
        if issparse(X):
            X = np.asarray(X.todense())

        n_features = X.shape[1]
        dropped = set()
        clusters = defaultdict(list)
        kept: list[int] = []  # kept so far, in index order

        # Exact greedy, chunked to bound memory: each chunk is first checked against
        # the features already kept, then filtered within itself.
        for chunk_start in tqdm(
            range(0, n_features, self.chunk_size),
            desc="Correlation filtering",
            unit=" chunks",
        ):
            chunk_indices = list(range(chunk_start, min(chunk_start + self.chunk_size, n_features)))

            if kept:
                prev_data = X[:, kept]
                new_data = X[:, chunk_indices]
                prev_std = (prev_data - prev_data.mean(axis=0)) / (prev_data.std(axis=0) + 1e-10)
                new_std = (new_data - new_data.mean(axis=0)) / (new_data.std(axis=0) + 1e-10)
                high = np.abs((prev_std.T @ new_std) / X.shape[0]) > self.threshold
                survivors = []
                for j_local, j_idx in enumerate(chunk_indices):
                    hits = np.flatnonzero(high[:, j_local])
                    if hits.size:
                        dropped.add(j_idx)
                        clusters[kept[hits[0]]].append(j_idx)
                    else:
                        survivors.append(j_idx)
                chunk_indices = survivors

            if not chunk_indices:
                continue

            corr = np.corrcoef(X[:, chunk_indices], rowvar=False)
            # Constant features give NaN correlations.
            corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0)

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
            kept.extend(i for i in chunk_indices if i not in dropped)

        kept_indices = np.array(sorted(set(range(n_features)) - dropped))
        self.kept_indices = kept_indices
        self.kept_names = [feature_names[i] for i in kept_indices]

        self.clusters = {}
        for rep_idx, members in clusters.items():
            rep_name = feature_names[rep_idx]
            self.clusters[rep_name] = [feature_names[m_idx] for m_idx in members]

        X_filtered = X[:, kept_indices]
        return X_filtered, self.kept_names

    def transform(self, X: np.ndarray | "csr_matrix") -> np.ndarray:
        """Select the kept columns (as a dense matrix) from X with the fit-time column order."""
        if self.kept_indices is None:
            raise ValueError("CorrelationFilter must be fitted before calling transform")
        if issparse(X):
            X = np.asarray(X.todense())
        return X[:, self.kept_indices]

    def save(self, path: str | Path) -> None:
        """Save clusters as TSV, one `representative<TAB>members...` line each."""
        with open(path, "w") as f:
            for rep, members in self.clusters.items():
                f.write(rep + "\t" + "\t".join(members) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CorrelationFilter:
        """Load clusters written by save()."""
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
    """Fit a correlation filter on the GPU if usable, falling back to the CPU on absence, OOM or RuntimeError."""
    if use_gpu and gpu_available():
        import torch
        from bac_nortia.preprocessing.correlation_gpu import GPUCorrelationFilter

        gpu_filter = GPUCorrelationFilter(threshold=threshold, chunk_size=chunk_size, device=device)
        logger.info("Correlation filter on GPU (%s)", gpu_filter.device)
        try:
            gpu_filter.fit_transform(X, feature_names)
            return gpu_filter
        except torch.cuda.OutOfMemoryError:
            logger.warning("GPU ran out of memory during correlation filtering; "
                           "filtering on the CPU instead")
            del gpu_filter
            torch.cuda.empty_cache()
        except RuntimeError as e:
            # Visible but unusable devices (busy, unsupported arch, driver errors) raise this.
            logger.warning("GPU correlation filtering failed (%s); filtering on the CPU instead",
                           str(e).splitlines()[0] if str(e) else type(e).__name__)
            del gpu_filter
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
    elif use_gpu:
        logger.warning("No CUDA device found; correlation filter on CPU")
    else:
        logger.info("Correlation filter on CPU")
    cpu_filter = CorrelationFilter(threshold=threshold, chunk_size=chunk_size)
    cpu_filter.fit_transform(X, feature_names)
    return cpu_filter
