"""CorrelationFilter with the cross-chunk correlations computed on a GPU (torch)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import issparse
from tqdm import tqdm

from bac_nortia.preprocessing.correlation import CorrelationFilter


class GPUCorrelationFilter(CorrelationFilter):
    """CorrelationFilter that keeps the standardised kept features on the device.

    Each chunk is compared with all kept features in one matrix product, in the
    dtype the CPU class uses. Kept features and clusters match the CPU class,
    except that a pair with |r| within rounding error of the threshold may be
    decided differently.

    Args:
        threshold: |r| above which a feature is dropped.
        chunk_size: features compared with each other per step.
        device: torch device ("cuda", "cuda:1", or "cpu" for testing).
        block_cols: kept features per device block; the cache grows one block
            (n_samples x block_cols) at a time.
    """

    def __init__(self, threshold: float = 0.95, chunk_size: int = 1000,
                 device: str = "cuda", block_cols: int = 131072):
        super().__init__(threshold=threshold, chunk_size=chunk_size)
        self.device = torch.device(device)
        self.block_cols = block_cols

    @staticmethod
    def _standardise(data: np.ndarray) -> np.ndarray:
        # same expression as CorrelationFilter
        return (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-10)

    def fit_transform(self, X, feature_names):
        if issparse(X):
            X = np.asarray(X.todense())
        n_samples, n_features = X.shape
        thr = self.threshold
        dropped = np.zeros(n_features, dtype=bool)
        clusters = defaultdict(list)

        width = max(1, min(self.block_cols, n_features))
        blocks: list[torch.Tensor] = []
        kept_global = np.empty(n_features, dtype=np.int64)  # cache column -> feature index
        n_kept = 0

        try:
            for chunk_start in tqdm(range(0, n_features, self.chunk_size),
                                    desc="Correlation filtering (GPU)", unit=" chunks"):
                chunk_end = min(chunk_start + self.chunk_size, n_features)
                chunk_indices = np.arange(chunk_start, chunk_end)
                chunk_indices = chunk_indices[~dropped[chunk_indices]]
                if chunk_indices.size == 0:
                    continue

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
                if new_kept.size == 0:
                    continue

                new_std = torch.from_numpy(self._standardise(X[:, new_kept])).to(self.device)

                # the first kept feature (in index order) with |r| > threshold drops it
                if n_kept:
                    first = torch.full((new_kept.size,), -1, dtype=torch.int64, device=self.device)
                    for bi, blk in enumerate(blocks):
                        b0 = bi * width
                        b1 = min(b0 + width, n_kept)
                        mask = ((blk[:, :b1 - b0].T @ new_std) / n_samples).abs() > thr
                        hit = mask.any(dim=0)
                        pos = mask.to(torch.uint8).argmax(dim=0) + b0
                        first = torch.where(hit & (first < 0), pos, first)
                        del mask
                    first = first.cpu().numpy()
                    for j_local in np.flatnonzero(first >= 0):
                        j_idx = int(new_kept[j_local])
                        dropped[j_idx] = True
                        clusters[int(kept_global[first[j_local]])].append(j_idx)
                    survive = first < 0
                else:
                    survive = np.ones(new_kept.size, dtype=bool)

                add = int(survive.sum())
                if add:
                    sel = torch.from_numpy(np.flatnonzero(survive)).to(self.device)
                    vals = new_std.index_select(1, sel)
                    kept_global[n_kept:n_kept + add] = new_kept[survive]
                    pos = 0
                    while pos < add:
                        bi, off = divmod(n_kept, width)
                        if bi == len(blocks):
                            blocks.append(torch.empty((n_samples, width), dtype=vals.dtype,
                                                      device=self.device))
                        take = min(add - pos, width - off)
                        blocks[bi][:, off:off + take] = vals[:, pos:pos + take]
                        pos += take
                        n_kept += take
                    del vals
                del new_std
        finally:
            del blocks
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        kept_indices = np.flatnonzero(~dropped)
        self.kept_indices = kept_indices
        self.kept_names = [feature_names[i] for i in kept_indices]
        self.clusters = {feature_names[r]: [feature_names[m] for m in members]
                         for r, members in clusters.items()}
        return X[:, kept_indices], self.kept_names
