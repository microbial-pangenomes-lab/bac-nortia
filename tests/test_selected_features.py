"""End-to-end: a model that selects features writes them, and SHAP covers exactly them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bac_nortia.config import NortiaConfig
from bac_nortia.pipeline import NortiaPipeline
from conftest import HAS_TABICL

pytestmark = pytest.mark.skipif(not HAS_TABICL, reason="tabicl not installed or skipped in GitHub Actions")


def _run(data_dir: Path, out: Path, variant, float_rtab=False, skip_shap=False) -> Path:
    config = NortiaConfig(
        phenotype_path=str(data_dir / "data.tsv"),
        phenotype_column="phenotype",
        variant_inputs=[variant],
        model="tabicl",
        model_hyperparams={"tabicl": {"max_features": 10, "n_estimators": 2}},
        n_optuna_trials=1,
        cv_folds=2,
        random_seed=42,
        use_gpu=False,
        n_jobs=2,
        shap_max_samples=4,
        output_dir=str(out),
    )
    NortiaPipeline(config, skip_shap=skip_shap, float_rtab=float_rtab).run()
    return out


def test_selected_features_and_shap(data_dir, tmp_path, caplog):
    caplog.set_level("INFO", logger="bac_nortia")
    out = _run(data_dir, tmp_path / "rtab", ("rtab", str(data_dir / "gene_presence_absence.Rtab")))
    sel = pd.read_csv(out / "selected_features.tsv", sep="\t", keep_default_na=False)
    assert list(sel.columns) == ["rank", "feature", "mutual_information", "n_cluster_members", "cluster_members"]
    assert len(sel) == 10
    assert sel["rank"].tolist() == list(range(1, 11))
    assert sel["mutual_information"].is_monotonic_decreasing

    clusters = {}
    for line in (out / "correlation_clusters.tsv").read_text().splitlines():
        parts = line.split("\t")
        clusters[parts[0]] = parts[1:]
    for _, row in sel.iterrows():
        members = clusters.get(row["feature"], [])
        assert row["n_cluster_members"] == len(members)
        assert row["cluster_members"] == ",".join(members)

    shap = pd.read_csv(out / "shap_importance.tsv", sep="\t")
    assert set(shap["feature"]) == set(sel["feature"])
    assert (out / "shap_summary.png").exists()
    assert "Mutual information (discrete)" in caplog.text


def test_float_rtab_uses_continuous_mutual_information(data_dir, tmp_path, caplog):
    caplog.set_level("INFO", logger="bac_nortia")
    out = _run(data_dir, tmp_path / "float", ("rtab", str(data_dir / "embeddings.Rtab")),
               float_rtab=True, skip_shap=True)
    log = caplog.text
    assert "Mutual information (continuous)" in log
    assert "Mutual information (discrete)" not in log
