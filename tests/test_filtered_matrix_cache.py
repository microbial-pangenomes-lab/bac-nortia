"""--save-variants writes the filtered matrix; --load-variants reads it."""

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

FOUND = "Loading saved variants"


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
    """Run until filtering ends; True if it filtered. load: None, "" or a dir."""
    monkeypatch.setattr(pipeline_mod, "tune_model", _stop_after_filtering)
    real = pipeline_mod.fit_correlation_filter

    def _run(config, load=None, save=True):
        calls = []

        def spy(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", spy)
        caplog.clear()
        caplog.set_level("INFO", logger="bac_nortia")
        with pytest.raises(_Stop):
            NortiaPipeline(config, skip_shap=True, save_variants=save, load_variants=load).run()
        return bool(calls)

    return _run


def test_load_reuses_the_matrix(data_dir, tmp_path, run, caplog):
    assert run(_config(data_dir, tmp_path))
    assert (tmp_path / CACHE_SETTINGS_NAME).exists()
    assert not run(_config(data_dir, tmp_path), load="")
    assert FOUND in caplog.text


def test_save_alone_never_reuses(data_dir, tmp_path, run, caplog):
    run(_config(data_dir, tmp_path))
    assert run(_config(data_dir, tmp_path))
    assert FOUND not in caplog.text


def test_load_from_other_dir(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path / "a"))
    assert not run(_config(data_dir, tmp_path / "b"), load=str(tmp_path / "a"), save=False)
    # clusters always copied; matrix only with --save-variants
    assert (tmp_path / "b" / "correlation_clusters.tsv").exists()
    assert not (tmp_path / "b" / "filtered_matrix.tsv.gz").exists()


def test_load_and_save_copies_to_output_dir(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path / "a"))
    assert not run(_config(data_dir, tmp_path / "b"), load=str(tmp_path / "a"))
    assert (tmp_path / "b" / "filtered_matrix.tsv.gz").exists()
    assert not run(_config(data_dir, tmp_path / "b"), load="")


@pytest.mark.parametrize("missing", ["filtered_matrix.tsv.gz", "correlation_clusters.tsv",
                                     CACHE_SETTINGS_NAME])
def test_load_fails_when_a_file_is_missing(data_dir, tmp_path, run, missing):
    run(_config(data_dir, tmp_path))
    (tmp_path / missing).unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="--load-variants"):
        run(_config(data_dir, tmp_path), load="")


def test_load_from_empty_dir_fails(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError, match="--save-variants"):
        NortiaPipeline(_config(data_dir, tmp_path), skip_shap=True, load_variants="").run()


@pytest.mark.parametrize("changed", [
    {"min_af": 0.2}, {"max_af": 0.8}, {"correlation_threshold": 0.5},
])
def test_changed_filter_settings_fail(data_dir, tmp_path, run, changed):
    run(_config(data_dir, tmp_path))
    with pytest.raises(ValueError, match=next(iter(changed))):  # the error names the setting
        run(_config(data_dir, tmp_path, **changed), load="")


@pytest.mark.parametrize("changed", [{"random_seed": 7}, {"test_size": 0.3}, {"val_size": 0.2}])
def test_changed_split_warns_and_loads(data_dir, tmp_path, run, caplog, changed):
    """Another split only warns."""
    run(_config(data_dir, tmp_path))
    assert not run(_config(data_dir, tmp_path, **changed), load="")
    assert FOUND in caplog.text
    assert "other training samples" in caplog.text


def test_without_seed_warns_and_loads(data_dir, tmp_path, run, caplog):
    run(_config(data_dir, tmp_path, random_seed=None))
    assert not run(_config(data_dir, tmp_path, random_seed=None), load="")
    assert "random_seed is not set" in caplog.text


def test_changed_variant_file_fails(data_dir, tmp_path, run):
    variant = tmp_path / "patterns.tsv"
    shutil.copy(data_dir / "hashes_to_patterns.tsv", variant)
    out = tmp_path / "out"
    run(_config(data_dir, out, variant=("panfeed", str(variant))))
    st = variant.stat()
    os.utime(variant, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with pytest.raises(ValueError, match="variant_inputs"):
        run(_config(data_dir, out, variant=("panfeed", str(variant))), load="")


def test_other_variant_file_fails(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path))
    with pytest.raises(ValueError, match="variant_inputs"):
        run(_config(data_dir, tmp_path, variant=("rtab", str(data_dir / "gene_presence_absence.Rtab"))),
            load="")


def test_other_phenotype_column_fails(data_dir, tmp_path, run):
    run(_config(data_dir, tmp_path))
    with pytest.raises(ValueError, match="changed: phenotype"):
        run(_config(data_dir, tmp_path, phenotype_column=None), load="")


def test_deleted_input_still_loads(data_dir, tmp_path, run, caplog):
    variant = tmp_path / "patterns.tsv"
    shutil.copy(data_dir / "hashes_to_patterns.tsv", variant)
    out = tmp_path / "out"
    run(_config(data_dir, out, variant=("panfeed", str(variant))))
    variant.unlink()
    assert not run(_config(data_dir, out, variant=("panfeed", str(variant))), load="")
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


def test_read_settings_unknown_format_or_garbage(tmp_path):
    _write(tmp_path / "s.json", {}, fmt=99)
    with pytest.raises(ValueError, match="unknown format"):
        read_cache_settings(tmp_path / "s.json", {})
    (tmp_path / "s.json").write_text("{not json")
    with pytest.raises(ValueError, match="cannot read"):
        read_cache_settings(tmp_path / "s.json", {})


def test_samples_digest_ignores_order():
    assert samples_digest(["b", "a"]) == samples_digest(["a", "b"])
    assert samples_digest(["a"]) != samples_digest(["a", "b"])
