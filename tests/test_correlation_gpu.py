"""GPUCorrelationFilter keeps the same features and clusters as CorrelationFilter."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

torch = pytest.importorskip("torch")

import bac_nortia.preprocessing.correlation as corr_mod
from bac_nortia.preprocessing.correlation import CorrelationFilter, fit_correlation_filter, gpu_available
from bac_nortia.preprocessing.correlation_gpu import GPUCorrelationFilter

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _binary_with_clusters(n_samples=60, n_base=120, seed=0) -> tuple[np.ndarray, list[str]]:
    """Binary features with planted exact copies, complements, near copies and constants."""
    rng = np.random.default_rng(seed)
    base = (rng.random((n_samples, n_base)) < rng.uniform(0.1, 0.9, n_base)).astype(np.int8)
    cols = [base]
    cols.append(base[:, rng.integers(0, n_base, 80)])          # exact copies
    cols.append(1 - base[:, rng.integers(0, n_base, 40)])      # complements (r = -1)
    near = base[:, rng.integers(0, n_base, 60)].copy()         # one flipped sample
    near[rng.integers(0, n_samples, 60), np.arange(60)] ^= 1
    cols.append(near)
    cols.append(np.zeros((n_samples, 5), dtype=np.int8))       # constants
    X = np.hstack(cols)
    X = X[:, rng.permutation(X.shape[1])]                      # mix clusters across chunks
    return X, [f"f{i}" for i in range(X.shape[1])]


def _fit_both(X, names, device, threshold=0.95, chunk_size=37, block_cols=16):
    cpu = CorrelationFilter(threshold=threshold, chunk_size=chunk_size)
    cpu_out = cpu.fit_transform(X, names)
    gpu = GPUCorrelationFilter(threshold=threshold, chunk_size=chunk_size,
                               device=device, block_cols=block_cols)
    gpu_out = gpu.fit_transform(X, names)
    return cpu, cpu_out, gpu, gpu_out


def _assert_same(cpu, cpu_out, gpu, gpu_out):
    np.testing.assert_array_equal(gpu.kept_indices, cpu.kept_indices)
    assert gpu.kept_names == cpu.kept_names
    # same representatives, same members, same order (correlation_clusters.tsv)
    assert list(gpu.clusters.items()) == list(cpu.clusters.items())
    np.testing.assert_array_equal(gpu_out[0], cpu_out[0])
    assert gpu_out[1] == cpu_out[1]


@pytest.mark.parametrize("device", DEVICES)
class TestSameAsCPU:
    @pytest.mark.parametrize("threshold", [0.83, 0.95, 0.99])
    def test_binary(self, device, threshold):
        X, names = _binary_with_clusters()
        _assert_same(*_fit_both(X, names, device, threshold=threshold))

    @pytest.mark.parametrize("chunk_size,block_cols", [(1, 1), (7, 3), (1000, 131072), (50, 1000)])
    def test_chunk_and_block_sizes(self, device, chunk_size, block_cols):
        X, names = _binary_with_clusters(seed=1)
        _assert_same(*_fit_both(X, names, device, chunk_size=chunk_size, block_cols=block_cols))

    def test_sparse_input(self, device):
        X, names = _binary_with_clusters(seed=2)
        _assert_same(*_fit_both(csr_matrix(X), names, device))

    def test_continuous(self, device):
        rng = np.random.default_rng(3)
        base = rng.standard_normal((50, 60))
        X = np.hstack([base, base[:, :30] * 2 + 0.01 * rng.standard_normal((50, 30))])
        names = [f"c{i}" for i in range(X.shape[1])]
        _assert_same(*_fit_both(X.astype(np.float32), names, device))

    def test_single_feature(self, device):
        X = np.array([[0], [1], [1], [0]], dtype=np.int8)
        _assert_same(*_fit_both(X, ["only"], device))

    def test_all_constant(self, device):
        X = np.ones((10, 6), dtype=np.int8)
        _assert_same(*_fit_both(X, [f"k{i}" for i in range(6)], device))

    def test_saved_clusters_identical(self, device, tmp_path):
        X, names = _binary_with_clusters(seed=4)
        cpu, _, gpu, _ = _fit_both(X, names, device)
        cpu.save(tmp_path / "cpu.tsv")
        gpu.save(tmp_path / "gpu.tsv")
        assert (tmp_path / "gpu.tsv").read_bytes() == (tmp_path / "cpu.tsv").read_bytes()

    def test_transform_after_fit(self, device):
        X, names = _binary_with_clusters(seed=5)
        cpu, _, gpu, _ = _fit_both(X[:40], names, device)
        np.testing.assert_array_equal(gpu.transform(X), cpu.transform(X))


class TestFitCorrelationFilter:
    """Choosing between GPU and CPU."""

    def test_use_gpu_false_uses_cpu(self, monkeypatch):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: True)
        X, names = _binary_with_clusters()
        filt = fit_correlation_filter(X, names, use_gpu=False)
        assert type(filt) is CorrelationFilter

    def test_no_cuda_uses_cpu(self, monkeypatch):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: False)
        X, names = _binary_with_clusters()
        filt = fit_correlation_filter(X, names, use_gpu=True)
        assert type(filt) is CorrelationFilter

    def test_gpu_when_available(self, monkeypatch):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: True)
        X, names = _binary_with_clusters()
        filt = fit_correlation_filter(X, names, use_gpu=True, device="cpu")
        assert isinstance(filt, GPUCorrelationFilter)
        ref = CorrelationFilter()
        ref.fit_transform(X, names)
        assert filt.kept_names == ref.kept_names
        assert filt.clusters == ref.clusters

    def test_out_of_memory_falls_back_to_cpu(self, monkeypatch, caplog):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: True)

        def oom(self, X, names):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        monkeypatch.setattr(GPUCorrelationFilter, "fit_transform", oom)
        X, names = _binary_with_clusters()
        with caplog.at_level("WARNING"):
            filt = fit_correlation_filter(X, names, use_gpu=True, device="cpu")
        assert type(filt) is CorrelationFilter
        assert filt.kept_indices is not None
        assert "out of memory" in caplog.text

    @pytest.mark.parametrize("error", [
        RuntimeError("CUDA error: all CUDA-capable devices are busy or unavailable"),
        getattr(torch, "AcceleratorError", RuntimeError)("CUDA error: no kernel image is available"),
    ])
    def test_unusable_gpu_falls_back_to_cpu(self, monkeypatch, caplog, error):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: True)

        def fail(self, X, names):
            raise error

        monkeypatch.setattr(GPUCorrelationFilter, "fit_transform", fail)
        X, names = _binary_with_clusters()
        with caplog.at_level("WARNING"):
            filt = fit_correlation_filter(X, names, use_gpu=True, device="cpu")
        assert type(filt) is CorrelationFilter
        ref = CorrelationFilter()
        ref.fit_transform(X, names)
        assert filt.kept_names == ref.kept_names
        assert "GPU correlation filtering failed (CUDA error" in caplog.text

    def test_other_errors_are_not_swallowed(self, monkeypatch):
        monkeypatch.setattr(corr_mod, "gpu_available", lambda: True)

        def boom(self, X, names):
            raise ValueError("bad input")

        monkeypatch.setattr(GPUCorrelationFilter, "fit_transform", boom)
        X, names = _binary_with_clusters()
        with pytest.raises(ValueError, match="bad input"):
            fit_correlation_filter(X, names, use_gpu=True, device="cpu")

    def test_gpu_available_without_torch(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)
        assert gpu_available() is False

    def test_gpu_available_matches_torch(self):
        assert gpu_available() == torch.cuda.is_available()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_real_gpu_selected(self):
        X, names = _binary_with_clusters()
        filt = fit_correlation_filter(X, names, use_gpu=True)
        assert isinstance(filt, GPUCorrelationFilter)
        assert filt.device.type == "cuda"


class TestCache:
    """Integer input is cached as raw int8 columns, other input as standardised float64."""

    def _cache_dtypes(self, X, monkeypatch):
        dtypes = set()
        real_empty = torch.empty

        def spy(*args, **kwargs):
            t = real_empty(*args, **kwargs)
            if len(t.shape) == 2:
                dtypes.add(t.dtype)
            return t

        monkeypatch.setattr(torch, "empty", spy)
        gpu = GPUCorrelationFilter(chunk_size=37, device="cpu", block_cols=16)
        gpu.fit_transform(X, [f"f{i}" for i in range(X.shape[1])])
        return gpu, dtypes

    @pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8])
    def test_integer_input_cached_as_int8(self, monkeypatch, dtype):
        X, _ = _binary_with_clusters()
        gpu, dtypes = self._cache_dtypes(X.astype(dtype), monkeypatch)
        assert gpu.cache_dtype == torch.int8
        assert dtypes == {torch.int8}

    def test_counts_outside_int8_use_float64(self, monkeypatch):
        X, _ = _binary_with_clusters()
        X = X.astype(np.int64) * 300
        gpu, dtypes = self._cache_dtypes(X, monkeypatch)
        assert gpu.cache_dtype == torch.float64
        assert dtypes == {torch.float64}

    @pytest.mark.parametrize("dtype,cached", [(np.float32, torch.float32), (np.float64, torch.float64)])
    def test_float_input_cached_standardised(self, monkeypatch, dtype, cached):
        X, _ = _binary_with_clusters()
        gpu, dtypes = self._cache_dtypes(X.astype(dtype), monkeypatch)
        assert gpu.cache_dtype == cached
        assert dtypes == {cached}

    @pytest.mark.parametrize("threshold", [0.5, 0.83, 0.95])
    def test_counts_same_as_cpu(self, threshold):
        """Small counts (0-9, e.g. copy numbers) through the int8 cache."""
        rng = np.random.default_rng(7)
        base = rng.integers(0, 10, (60, 80)).astype(np.int8)
        X = np.hstack([base, base[:, :40], 9 - base[:, 40:60]])
        X = X[:, rng.permutation(X.shape[1])]
        _assert_same(*_fit_both(X, [f"c{i}" for i in range(X.shape[1])], "cpu", threshold=threshold))

    def test_block_width_capped_by_free_memory(self, monkeypatch):
        gpu = GPUCorrelationFilter(device="cpu", block_cols=131072)
        gpu.device = torch.device("cuda")
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (8 * 1000 * 400, 0))
        # a quarter of 3.2 MB in float64 columns of 1000 samples
        assert gpu._block_width(1000, 10**6) == 100
        assert gpu._block_width(1000, 50) == 50
