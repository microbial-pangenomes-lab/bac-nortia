"""Known 0.2.0 issues, xfail(strict=True) so a fix fails the suite until the marker goes."""

from __future__ import annotations

import pytest

from bac_nortia.config import NortiaConfig
from bac_nortia.pipeline import NortiaPipeline


def _cached_run(data_dir, out, **kw):
    config = NortiaConfig(**{**dict(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[("panfeed", str(data_dir / "hashes_to_patterns.tsv"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=42,
        use_gpu=False, n_jobs=1, output_dir=str(out)), **kw})
    NortiaPipeline(config, skip_shap=True, save_variants=True).run()


@pytest.mark.parametrize("changed", [{"min_af": 0.2}, {"correlation_threshold": 0.5}, {"random_seed": 7}])
def test_cached_matrix_not_reused_after_settings_change(data_dir, tmp_path, caplog, changed):
    """A --save-variants rerun must refilter (or stop) after the AF cut, threshold or split seed change."""
    _cached_run(data_dir, tmp_path)
    caplog.clear()
    caplog.set_level("INFO", logger="bac_nortia")
    _cached_run(data_dir, tmp_path, **changed)
    assert "Found existing filtered matrix" not in caplog.text
