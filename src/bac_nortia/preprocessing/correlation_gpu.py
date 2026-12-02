"""CorrelationFilter with the cross-chunk correlations computed on a GPU (torch)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import issparse
from tqdm import tqdm

from bac_nortia.preprocessing.correlation import CorrelationFilter


class GPUCorrelationFilter(CorrelationFilter):
    """CorrelationFilter with kept features cached on a torch device (int8 input cached raw, 1/8 the memory); matches CPU results up to rounding."""

    def __init__(self, threshold: float = 0.95, chunk_size: int = 1000,
                 device: str = "cuda", block_cols: int = 131072):
        super().__init__(threshold=threshold, chunk_size=chunk_size)
        self.device = torch.device(device)
        self.block_cols = block_cols

    @staticmethod
    def _standardise(data: np.ndarray) -> np.ndarray:
        # Must match CorrelationFilter exactly.
        return (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-10)

    def _block_width(self, n_samples: int, n_features: int) -> int:
        width = max(1, min(self.block_cols, n_features))
        # Cap one float64 block at a quarter of free device memory.
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            width = max(1, min(width, free // 4 // (8 * max(1, n_samples))))
        return width

    @staticmethod
    def _int8_range(X: np.ndarray) -> bool:
        if not np.issubdtype(X.dtype, np.integer):
            return False
        return X.size == 0 or (int(X.min()) >= -128 and int(X.max()) <= 127)

    def fit_transform(self, X, feature_names):
        if issparse(X):
            X = np.asarray(X.todense())
        n_samples, n_features = X.shape
        thr = self.threshold
        dropped = np.zeros(n_features, dtype=bool)
        clusters = defaultdict(list)

        raw = self._int8_range(X)
        # Non-raw dtype is set once the first block is allocated.
        self.cache_dtype = torch.int8 if raw else None
        width = self._block_width(n_samples, n_features)
        blocks: list[torch.Tensor] = []
        # Raw cache only: per-column mean and 1 / (std + 1e-10).
        n_stats = n_features if raw else 0
        means = torch.empty(n_stats, dtype=torch.float64, device=self.device)
        scales = torch.empty(n_stats, dtype=torch.float64, device=self.device)
        kept_global = np.empty(n_features, dtype=np.int64)  # cache column -> feature index
        n_kept = 0

        try:
            for chunk_start in tqdm(range(0, n_features, self.chunk_size),
                                    desc="Correlation filtering (GPU)", unit=" chunks"):
                chunk_indices = np.arange(chunk_start, min(chunk_start + self.chunk_size, n_features))

                # 1) Drop features correlated with one kept in an earlier chunk,
                #    attributed to the first such feature (index order).
                if n_kept:
                    new_std = torch.from_numpy(self._standardise(X[:, chunk_indices])).to(self.device)
                    if raw:
                        new_sum = new_std.sum(dim=0)
                    first = torch.full((chunk_indices.size,), -1, dtype=torch.int64, device=self.device)
                    for bi, blk in enumerate(blocks):
                        b0 = bi * width
                        b1 = min(b0 + width, n_kept)
                        if raw:
                            # z_b . z_new = scale_b * (x_b . z_new - mean_b * sum(z_new))
                            prod = blk[:, :b1 - b0].to(torch.float64).T @ new_std
                            prod -= means[b0:b1, None] * new_sum[None, :]
                            prod *= scales[b0:b1, None]
                            mask = (prod / n_samples).abs() > thr
                            del prod
                        else:
                            mask = ((blk[:, :b1 - b0].T @ new_std) / n_samples).abs() > thr
                        hit = mask.any(dim=0)
                        pos = mask.to(torch.uint8).argmax(dim=0) + b0
                        first = torch.where(hit & (first < 0), pos, first)
                        del mask
                    del new_std
                    first = first.cpu().numpy()
                    for j_local in np.flatnonzero(first >= 0):
                        j_idx = int(chunk_indices[j_local])
                        dropped[j_idx] = True
                        clusters[int(kept_global[first[j_local]])].append(j_idx)
                    chunk_indices = chunk_indices[first < 0]
                if chunk_indices.size == 0:
                    continue

                # 2) Greedy within the chunk, survivors only.
                with np.errstate(divide="ignore", invalid="ignore"):
                    corr = np.corrcoef(X[:, chunk_indices], rowvar=False)
                corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0)
                high = np.abs(corr) > thr
                n_chunk = chunk_indices.size
                local_dropped = np.zeros(n_chunk, dtype=bool)
                for i in range(n_chunk):
                    if local_dropped[i]:
                        continue
                    js = np.flatnonzero(high[i, i + 1:] & ~local_dropped[i + 1:])
                    if js.size:
                        js += i + 1
                        local_dropped[js] = True
                        clusters[int(chunk_indices[i])].extend(int(v) for v in chunk_indices[js])
                dropped[chunk_indices[local_dropped]] = True
                new_kept = chunk_indices[~local_dropped]

                # 3) Cache the newly kept features.
                add = int(new_kept.size)
                if add:
                    if raw:
                        cols = X[:, new_kept]
                        vals = torch.from_numpy(cols.astype(np.int8)).to(self.device)
                        means[n_kept:n_kept + add] = torch.from_numpy(cols.mean(axis=0))
                        scales[n_kept:n_kept + add] = torch.from_numpy(1.0 / (cols.std(axis=0) + 1e-10))
                        del cols
                    else:
                        vals = torch.from_numpy(self._standardise(X[:, new_kept])).to(self.device)
                    kept_global[n_kept:n_kept + add] = new_kept
                    pos = 0
                    while pos < add:
                        bi, off = divmod(n_kept, width)
                        if bi == len(blocks):
                            blocks.append(torch.empty((n_samples, width), dtype=vals.dtype,
                                                      device=self.device))
                            self.cache_dtype = vals.dtype
                        take = min(add - pos, width - off)
                        blocks[bi][:, off:off + take] = vals[:, pos:pos + take]
                        pos += take
                        n_kept += take
                    del vals
        finally:
            del blocks, means, scales
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        kept_indices = np.flatnonzero(~dropped)
        self.kept_indices = kept_indices
        self.kept_names = [feature_names[i] for i in kept_indices]
        self.clusters = {feature_names[r]: [feature_names[m] for m in members]
                         for r, members in clusters.items()}
        return X[:, kept_indices], self.kept_names
