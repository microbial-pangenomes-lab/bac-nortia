"""End-to-end: the fast panfeed reader, the GPU correlation filter and the
filtered-matrix reader must not change what the pipeline produces.

Each test trains twice on tests/data, once the way 0.1.0 did (line-by-line
reader, CPU filter, pandas for the cached matrix) and once with the new code,
and compares the output files byte for byte. Without a CUDA device the GPU
filter runs through torch on the CPU.
"""

from __future__ import annotations

import functools
import gzip
import shutil
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import bac_nortia.io.rtab_panfeed as rp
import bac_nortia.pipeline as pipeline_mod
import bac_nortia.preprocessing.correlation as corr_mod
from bac_nortia.config import NortiaConfig
from bac_nortia.io.rtab_panfeed import _load_rtab_panfeed_lines
from bac_nortia.pipeline import NortiaPipeline
from bac_nortia.preprocessing.correlation_gpu import GPUCorrelationFilter

COMPARED = [
    "correlation_clusters.tsv",
    "best_params.tsv",
    "metrics.tsv",
    "predictions_train.tsv",
    "predictions_val.tsv",
    "predictions_test.tsv",
]


def _config(data_dir: Path, out_dir: Path, **kw) -> NortiaConfig:
    base = dict(
        phenotype_path=str(data_dir / "data.tsv"),
        phenotype_column="phenotype",
        variant_inputs=[("panfeed", str(data_dir / "hashes_to_patterns.tsv"))],
        model="xgboost",
        n_optuna_trials=2,
        cv_folds=2,
        random_seed=42,
        use_gpu=False,
        n_jobs=1,
        output_dir=str(out_dir),
    )
    base.update(kw)
    return NortiaConfig(**base)


def _run(config: NortiaConfig) -> Path:
    NortiaPipeline(config, skip_shap=True, save_variants=True).run()
    return Path(config.output_dir)


def _old_behaviour(monkeypatch):
    """Patch the pipeline back to the 0.1.0 reader, filter and cache reader."""
    monkeypatch.setitem(
        pipeline_mod.LOADERS, "panfeed",
        lambda path, min_af, max_af, float_rtab=False, **kw:
            _load_rtab_panfeed_lines(path, min_af=min_af, max_af=max_af, float_rtab=float_rtab))
    monkeypatch.setattr(
        pipeline_mod, "read_filtered_matrix",
        lambda path: pd.read_csv(path, sep="\t", index_col=0, compression="gzip"))


def _gpu_filter(monkeypatch, used: list, cuda: bool = True):
    """Make the pipeline filter as with --use-gpu while the model stays on the CPU.

    With cuda=True the GPU filter runs on CUDA if present, else through torch
    on the CPU; with cuda=False no CUDA device is found.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.setattr(corr_mod, "gpu_available", lambda: cuda)
    real = corr_mod.fit_correlation_filter

    def spy(*args, **kwargs):
        kwargs["use_gpu"] = True
        filt = real(*args, device=device, **kwargs)
        used.append(type(filt))
        return filt

    monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", spy)


class _Stop(Exception):
    pass


def _no_tuning(*a, **k):
    raise _Stop  # stop the pipeline after correlation filtering


def _assert_same_outputs(a: Path, b: Path):
    for name in COMPARED:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    with gzip.open(a / "filtered_matrix.tsv.gz") as fa, gzip.open(b / "filtered_matrix.tsv.gz") as fb:
        assert fa.read() == fb.read(), "filtered_matrix.tsv.gz"


@pytest.fixture
def old_run(data_dir, tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        _old_behaviour(mp)
        return _run(_config(data_dir, tmp_path / "old"))


def test_new_code_reproduces_old_outputs(data_dir, tmp_path, monkeypatch, old_run):
    used: list = []
    _gpu_filter(monkeypatch, used)
    monkeypatch.setattr(rp, "_PARALLEL_MIN_BYTES", 0)  # reader uses 2 worker processes
    new = _run(_config(data_dir, tmp_path / "new", n_jobs=2))
    assert used == [GPUCorrelationFilter]
    _assert_same_outputs(old_run, new)


def test_cpu_filter_unchanged(data_dir, tmp_path, monkeypatch, old_run):
    # --use-gpu without a CUDA device filters on the CPU
    used: list = []
    _gpu_filter(monkeypatch, used, cuda=False)
    new = _run(_config(data_dir, tmp_path / "new_cpu"))
    assert used == [corr_mod.CorrelationFilter]
    _assert_same_outputs(old_run, new)


@pytest.mark.parametrize("use_gpu", [True, False])
def test_filter_follows_use_gpu(data_dir, tmp_path, monkeypatch, use_gpu):
    seen = []
    real = corr_mod.fit_correlation_filter

    def spy(*args, **kwargs):
        seen.append(kwargs["use_gpu"])
        kwargs["use_gpu"] = False  # record only; keep the run on the CPU
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", spy)
    monkeypatch.setattr(pipeline_mod, "tune_model", _no_tuning)
    with pytest.raises(_Stop):
        _run(_config(data_dir, tmp_path / "out", use_gpu=use_gpu))
    assert seen == [use_gpu]


def test_cached_matrix_rerun(data_dir, tmp_path, monkeypatch, old_run):
    """A second --save-variants run reads filtered_matrix.tsv.gz instead of filtering."""
    out = tmp_path / "cached"
    shutil.copytree(old_run, out)
    calls = []
    real = pipeline_mod.read_filtered_matrix

    def spy(path):
        df = real(path)
        calls.append(df)
        return df

    monkeypatch.setattr(pipeline_mod, "read_filtered_matrix", spy)

    def no_filtering(*a, **k):
        raise AssertionError("the cached run must not filter again")

    monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", no_filtering)
    _run(_config(data_dir, out))
    assert len(calls) == 1
    assert (calls[0].dtypes == "int8").all()
    _assert_same_outputs(old_run, out)


def test_cached_matrix_rerun_old_reader(data_dir, tmp_path, monkeypatch, old_run):
    """The pandas reader gives the same model as the int8 reader on the cache."""
    out_old, out_new = tmp_path / "cached_old", tmp_path / "cached_new"
    shutil.copytree(old_run, out_old)
    shutil.copytree(old_run, out_new)
    with pytest.MonkeyPatch.context() as mp:
        _old_behaviour(mp)
        _run(_config(data_dir, out_old))
    _run(_config(data_dir, out_new))
    _assert_same_outputs(out_old, out_new)
