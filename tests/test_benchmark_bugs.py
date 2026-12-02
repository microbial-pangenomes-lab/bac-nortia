"""Regression tests for the bugs found by the benchmark suite (benchmarks/)."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

import bac_nortia.pipeline as pipeline_mod
from bac_nortia.cli import parse_args
from bac_nortia.config import NortiaConfig
from bac_nortia.io.phenotype import load_phenotypes
from bac_nortia.models.registry import get_model
from bac_nortia.models.tuning import tune_model
from bac_nortia.pipeline import NortiaPipeline
from bac_nortia.preprocessing.correlation import CorrelationFilter

CPU = {"use_gpu": False, "n_jobs": 1}


def _signal_data(n=300, p=10, seed=0, continuous=False):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, p)).astype(np.float32)
    score = X[:, 0] + X[:, 1] - X[:, 2] + rng.normal(0, 0.5, n)
    y = score if continuous else (score > 0.5).astype(int)
    return X, y


# --- sample IDs ---------------------------------------------------------------

def test_zero_padded_phenotype_ids(tmp_path):
    p = tmp_path / "pheno.tsv"
    p.write_text("strain\tCIP\n000001\t1\n000002\t0\n10\t1\n")
    assert list(load_phenotypes(str(p)).index) == ["000001", "000002", "10"]


def _split_with_clusters(tmp_path, cluster_lines, n=60):
    names = [f"{i:03d}" for i in range(n)]
    clusters = tmp_path / "clusters.tsv"
    clusters.write_text("".join(cluster_lines(names)))
    pipe = NortiaPipeline(NortiaConfig(random_seed=0), clusters_path=str(clusters))
    phenotype = pd.Series(np.arange(n) % 2, index=names, dtype=float)
    return names, pipe._split(phenotype, stratify=False, test_size=0.2)


def test_numeric_cluster_ids_group_samples(tmp_path):
    lineage = {}

    def lines(names):
        out = []
        for i, s in enumerate(names):
            lineage[s] = str(i % 12)
            out.append(f"{s}\t{i % 12}\n")
        return out

    names, (groups, idx) = _split_with_clusters(tmp_path, lines)
    seen = [{lineage[names[i]] for i in part} for part in (idx.train_idx, idx.val_idx, idx.test_idx)]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])
    assert len(set(groups)) == 12


def test_samples_missing_from_clusters_warn(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    _split_with_clusters(tmp_path, lambda names: [f"{s}\t{i % 12}\n" for i, s in enumerate(names[:50])])
    assert "10 of 60 samples not in clusters file" in caplog.text


# --- correlation filter: exact greedy -----------------------------------------

def _greedy(X, thr):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-10)
    R = np.abs(Z.T @ Z / X.shape[0])
    kept, clusters = [], {}
    for j in range(X.shape[1]):
        hits = [k for k in kept if R[k, j] > thr]
        if hits:
            clusters.setdefault(hits[0], []).append(j)
        else:
            kept.append(j)
    return kept, clusters


def _chain():
    """p ~ i ~ j but p !~ j: a chunked filter must not lose j through i."""
    rng = np.random.default_rng(1)
    p = (rng.random(200) < 0.5).astype(float)
    i = p.copy()
    flip = rng.choice(200, 6, replace=False)
    i[flip] = 1 - i[flip]
    j = i.copy()
    flip = rng.choice(200, 6, replace=False)
    j[flip] = 1 - j[flip]
    x = (rng.random(200) < 0.3).astype(float)
    X = np.column_stack([p, x, i, j])
    r = np.abs(np.corrcoef(X, rowvar=False))
    assert r[0, 3] < min(r[0, 2], r[2, 3])
    thr = (r[0, 3] + min(r[0, 2], r[2, 3])) / 2
    return X, thr


def _filters():
    out = [CorrelationFilter]
    try:
        from bac_nortia.preprocessing.correlation_gpu import GPUCorrelationFilter
        out.append(lambda **kw: GPUCorrelationFilter(device="cpu", block_cols=3, **kw))
    except ImportError:
        pass
    return out


@pytest.mark.parametrize("make", _filters())
def test_chunked_filter_keeps_chain_end(make):
    X, thr = _chain()
    f = make(threshold=thr, chunk_size=2)
    f.fit_transform(X, ["p", "x", "i", "j"])
    assert f.kept_names == ["p", "x", "j"]
    assert f.clusters == {"p": ["i"]}


@pytest.mark.parametrize("make", _filters())
@pytest.mark.parametrize("chunk_size", [1, 3, 17, 1000])
def test_chunked_filter_matches_greedy(make, chunk_size):
    rng = np.random.default_rng(2)
    base = (rng.random((80, 30)) < 0.4).astype(float)
    noisy = base[:, rng.integers(0, 30, 60)]
    flips = rng.random(noisy.shape) < 0.03
    X = np.hstack([base, np.where(flips, 1 - noisy, noisy)])[:, rng.permutation(90)]
    names = [f"f{k}" for k in range(X.shape[1])]
    kept, clusters = _greedy(X, 0.9)
    f = make(threshold=0.9, chunk_size=chunk_size)
    f.fit_transform(X, names)
    assert f.kept_names == [names[k] for k in kept]
    assert f.clusters == {names[r]: [names[m] for m in ms] for r, ms in clusters.items()}
    assert set(f.clusters) <= set(f.kept_names)


def test_pipeline_passes_use_gpu_to_correlation_filter(data_dir, tmp_path, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def spy(*a, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(pipeline_mod, "fit_correlation_filter", spy)
    config = NortiaConfig(phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
                          variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
                          random_seed=0, output_dir=str(tmp_path))
    with pytest.raises(Stop):
        NortiaPipeline(config, skip_shap=True).run()
    assert seen["use_gpu"] is True


# --- model parameters ---------------------------------------------------------

def _n_trees(model):
    m = model.model
    if model.name == "XGBoostModel":
        return m.get_booster().num_boosted_rounds()
    if model.name == "LightGBMModel":
        return m.booster_.num_trees()
    return m.tree_count_


@pytest.mark.parametrize("name,key", [("xgboost", "n_estimators"), ("lightgbm", "n_estimators"),
                                      ("catboost", "iterations")])
def test_fixed_model_param_is_used(name, key):
    X, y = _signal_data()
    best, _ = tune_model(name, X, y, n_trials=1, cv_folds=2, seed=0,
                         hyperparams_config={name: {key: 7}}, **CPU)
    assert best.params[key] == 7
    best.fit(X, y)
    assert _n_trees(best) == 7


def test_fixed_param_outside_search_space():
    m = get_model("lightgbm", seed=0, hyperparams_config={"bagging_freq": 2}, **CPU)
    assert m.params["bagging_freq"] == 2


def test_cli_negative_int_param():
    args = parse_args(["train", "--phenotype", "p.tsv", "--variant", "rtab:v.tsv",
                       "--model-params", "lightgbm:max_depth=-1",
                       "--model-params", "xgboost:learning_rate=0.1"])
    assert args["model_hyperparams"] == {"lightgbm": {"max_depth": -1}, "xgboost": {"learning_rate": 0.1}}
    assert isinstance(args["model_hyperparams"]["lightgbm"]["max_depth"], int)


def _proba_with(name, **params):
    X, y = _signal_data()
    m = get_model(name, seed=0, **CPU)
    m.set_params(**params)
    m.fit(X, y)
    return m.predict_proba(X)


def test_lightgbm_subsample_has_effect():
    assert not np.allclose(_proba_with("lightgbm", n_estimators=30, subsample=0.5),
                           _proba_with("lightgbm", n_estimators=30, subsample=1.0))


def test_catboost_bagging_temperature_has_effect():
    assert not np.allclose(_proba_with("catboost", iterations=30, bagging_temperature=0.0),
                           _proba_with("catboost", iterations=30, bagging_temperature=1.0))


def test_catboost_continuous_save_load(tmp_path):
    from bac_nortia.models.catboost import CatBoostModel
    X, y = _signal_data(continuous=True)
    m = get_model("catboost", task_type="continuous", seed=0, **CPU)
    m.set_params(iterations=20)
    m.fit(X, y)
    m.save(tmp_path / "model")
    loaded = CatBoostModel.load(tmp_path / "model")
    np.testing.assert_allclose(loaded.predict(X), m.predict(X))


# --- tuning -------------------------------------------------------------------

def test_continuous_tuning_picks_lowest_mse():
    X, y = _signal_data(continuous=True)
    _, study = tune_model("xgboost", X, y, task_type="continuous", n_trials=4, cv_folds=2, seed=0,
                          hyperparams_config={"xgboost": {"n_estimators": [5, 200]}}, **CPU)
    values = [t.value for t in study.trials]
    assert study.best_value == max(values)  # values are -MSE
    assert len(set(values)) > 1


def test_every_trial_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="bac_nortia")
    X, y = _signal_data()
    tune_model("xgboost", X, y, n_trials=3, cv_folds=2, seed=0,
               hyperparams_config={"xgboost": {"n_estimators": 10}}, **CPU)
    for k in (1, 2, 3):
        assert f"Trial {k}/3:" in caplog.text


def test_skip_test_split_removed(capsys):
    with pytest.raises(SystemExit):
        parse_args(["train", "--phenotype", "p.tsv", "--variant", "rtab:v.tsv", "--skip-test-split"])


@pytest.mark.parametrize("flag,value", [("--n-optuna-trials", "0"), ("--cv-folds", "1")])
def test_cli_rejects_too_small(flag, value, capsys):
    with pytest.raises(SystemExit):
        parse_args(["train", "--phenotype", "p.tsv", "--variant", "rtab:v.tsv", flag, value])
    assert "must be at least" in capsys.readouterr().err


@pytest.mark.parametrize("changed", [{"n_optuna_trials": 0}, {"cv_folds": 1}, {"val_size": -0.1},
                                     {"test_size": 0.5, "val_size": 0.5}])
def test_pipeline_rejects_bad_settings(tmp_path, changed):
    with pytest.raises(ValueError, match="must be"):
        NortiaPipeline(NortiaConfig(output_dir=str(tmp_path), **changed)).run()


@pytest.mark.parametrize("test_size", [0.2, 0.0])
def test_zero_val_size_trains(data_dir, tmp_path, test_size, caplog):
    caplog.set_level(logging.INFO, logger="bac_nortia")
    config = NortiaConfig(phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
                          variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
                          model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=0,
                          val_size=0.0, test_size=test_size, threshold_strategy="val_mcc",
                          output_dir=str(tmp_path), **CPU)
    NortiaPipeline(config).run()
    assert "fitting without early stopping" in caplog.text
    assert not (tmp_path / "predictions_val.tsv").exists()
    assert "val" not in pd.read_csv(tmp_path / "metrics.tsv", sep="\t").iloc[:, 0].tolist()
    meta = json.loads((tmp_path / "training_metadata.json").read_text())
    assert meta["threshold_strategy"] == "fixed" and meta["decision_threshold"] == 0.5
    assert (tmp_path / "shap_importance.tsv").exists()


def test_default_threshold_is_fixed():
    assert NortiaConfig().threshold_strategy == "fixed"
    args = parse_args(["train", "--phenotype", "p.tsv", "--variant", "rtab:v.tsv"])
    assert args.get("threshold_strategy", "fixed") == "fixed"
