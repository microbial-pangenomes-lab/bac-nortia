"""--save-variants reuses filtered_matrix.tsv.gz only for the same inputs, settings and split."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

import bac_nortia.pipeline as pipeline_mod
from bac_nortia.config import NortiaConfig
from bac_nortia.pipeline import (
    CACHE_SETTINGS_NAME,
    NortiaPipeline,
    read_cache_settings,
    samples_digest,
)

FOUND = "Found existing filtered matrix"


class _Stop(Exception):
    pass


def _stop_after_filtering(*a, **k):
    raise _Stop


def _config(data_dir, out, variant=None, **kw):
    base = dict(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[variant or ("panfeed", str(data_dir / "hashes_to_patterns.tsv"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=42,
        use_gpu=False, n_jobs=1, output_dir=str(out))
    base.update(kw)
    return NortiaConfig(**base)


@pytest.fixture
def run(monkeypatch, caplog):
    """Run the pipeline up to the end of filtering; returns whether it filtered."""
    monkeypatch.setattr(pipeline_mod, "tune_model", _stop_after_filtering)
    real = pipeline_mod.fit_correlation_filter

    def _run(config, **kw):
        calls = []

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", spy)
        caplog.clear()
        caplog.set_level("INFO", logger="bac_nortia")
        with pytest.raises(_Stop):
            NortiaPipeline(config, skip_shap=True, save_variants=True, **kw).run()
        return bool(calls)

    return _run


def test_same_settings_reuse_the_matrix(data_dir, tmp_path, run, caplog):
    assert run(_config(data_dir, tmp_path))
    assert (tmp_path / CACHE_SETTINGS_NAME).exists()
    assert not run(_config(data_dir, tmp_path))
    assert FOUND in caplog.text


def test_copied_output_dir_reuses_the_matrix(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path / "a"))
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    assert not run(_config(data_dir, tmp_path / "b"))


@pytest.mark.parametrize("changed", [
    {"min_af": 0.2}, {"max_af": 0.8}, {"correlation_threshold": 0.5},
])
def test_changed_filter_settings_refilter(data_dir, tmp_path, run, caplog, changed):
    run(_config(data_dir, tmp_path))
    assert run(_config(data_dir, tmp_path, **changed))
    assert FOUND not in caplog.text
    assert next(iter(changed)) in caplog.text  # the warning names the setting


@pytest.mark.parametrize("changed", [{"random_seed": 7}, {"test_size": 0.3}, {"val_size": 0.2}])
def test_changed_split_refilters(data_dir, tmp_path, run, caplog, changed):
    """The filter is fitted on the training split, so a new split needs a new filter."""
    run(_config(data_dir, tmp_path))
    assert run(_config(data_dir, tmp_path, **changed))
    assert FOUND not in caplog.text
    assert "other training samples" in caplog.text


def test_without_seed_every_run_refilters(data_dir, tmp_path, run, caplog):
    run(_config(data_dir, tmp_path, random_seed=None))
    assert run(_config(data_dir, tmp_path, random_seed=None))
    assert "random_seed is not set" in caplog.text


def test_refiltered_matrix_is_reused_with_the_new_settings(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path))
    run(_config(data_dir, tmp_path, random_seed=7))
    assert not run(_config(data_dir, tmp_path, random_seed=7))
    assert run(_config(data_dir, tmp_path))  # the seed-42 matrix was replaced


def test_changed_variant_file_refilters(data_dir, tmp_path, run, caplog):
    variant = tmp_path / "patterns.tsv"
    shutil.copy(data_dir / "hashes_to_patterns.tsv", variant)
    out = tmp_path / "out"
    run(_config(data_dir, out, variant=("panfeed", str(variant))))
    st = variant.stat()
    os.utime(variant, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert run(_config(data_dir, out, variant=("panfeed", str(variant))))
    assert "variant_inputs" in caplog.text


def test_other_variant_file_refilters(data_dir, tmp_path, run, caplog):
    run(_config(data_dir, tmp_path))
    assert run(_config(data_dir, tmp_path, variant=("rtab", str(data_dir / "gene_presence_absence.Rtab"))))
    assert "variant_inputs" in caplog.text


def test_other_phenotype_column_refilters(data_dir, tmp_path, run, caplog):
    run(_config(data_dir, tmp_path))
    assert run(_config(data_dir, tmp_path, phenotype_column=None))
    assert "changed: phenotype" in caplog.text


def test_matrix_without_settings_refilters(data_dir, tmp_path, run, caplog):
    """A matrix from an earlier version cannot be checked, so it is not reused."""
    run(_config(data_dir, tmp_path))
    (tmp_path / CACHE_SETTINGS_NAME).unlink()
    assert run(_config(data_dir, tmp_path))
    assert "written by an earlier version" in caplog.text
    assert (tmp_path / CACHE_SETTINGS_NAME).exists()


def test_deleted_input_still_uses_the_matrix(data_dir, tmp_path, run, caplog):
    variant = tmp_path / "patterns.tsv"
    shutil.copy(data_dir / "hashes_to_patterns.tsv", variant)
    out = tmp_path / "out"
    run(_config(data_dir, out, variant=("panfeed", str(variant))))
    variant.unlink()
    assert not run(_config(data_dir, out, variant=("panfeed", str(variant))))
    assert "no longer exist" in caplog.text


def test_interrupted_write_leaves_no_settings(data_dir, tmp_path, run, monkeypatch):
    run(_config(data_dir, tmp_path))

    def crash(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline_mod, "write_filtered_matrix", crash)
    with pytest.raises(KeyboardInterrupt):
        NortiaPipeline(_config(data_dir, tmp_path, random_seed=7),
                       skip_shap=True, save_variants=True).run()
    assert not (tmp_path / CACHE_SETTINGS_NAME).exists()


def test_settings_file_contents(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path))
    saved = json.loads((tmp_path / CACHE_SETTINGS_NAME).read_text())
    assert saved["format"] == 1
    assert saved["inputs"]["correlation_threshold"] == 0.95
    assert saved["inputs"]["variant_inputs"][0]["type"] == "panfeed"
    assert len(saved["train_samples"]) == 64


def _write(path: Path, inputs, fmt=1):
    path.write_text(json.dumps({"format": fmt, "inputs": inputs, "samples": ["a"],
                                "train_samples": samples_digest(["a"])}))


def test_read_settings_match(tmp_path):
    inputs = {"min_af": 0.01, "variant_inputs": [{"type": "rtab", "path": "/x", "size": 1, "mtime_ns": 2}]}
    _write(tmp_path / "s.json", inputs)
    assert read_cache_settings(tmp_path / "s.json", inputs)["samples"] == ["a"]


def test_read_settings_unknown_format_or_garbage(tmp_path, caplog):
    _write(tmp_path / "s.json", {}, fmt=99)
    assert read_cache_settings(tmp_path / "s.json", {}) is None
    (tmp_path / "s.json").write_text("{not json")
    assert read_cache_settings(tmp_path / "s.json", {}) is None


def test_samples_digest_ignores_order():
    assert samples_digest(["b", "a"]) == samples_digest(["a", "b"])
    assert samples_digest(["a"]) != samples_digest(["a", "b"])
