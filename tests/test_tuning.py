"""Tuning metric, constant-model handling and data-sized leaf ranges."""

from __future__ import annotations

import inspect
import logging

import numpy as np
import optuna
import pytest

import bac_nortia.models.tuning as tuning
from bac_nortia.models.lightgbm import LightGBMModel
from bac_nortia.models.tuning import tune_model
from bac_nortia.models.xgboost import XGBoostModel

CPU = {"use_gpu": False, "n_jobs": 1}


def _staph_like(n=100, p=30, seed=0):
    """Staph-like: ~75% positives, one weak column."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.75).astype(int)
    X = rng.integers(0, 2, (n, p)).astype(np.float32)
    X[:, 0] = np.where(rng.random(n) < 0.75, y, 1 - y)
    return X, y


def _tune(hyperparams, **kwargs):
    X, y = kwargs.pop("data", None) or _staph_like()
    kwargs = {"n_trials": 2, "cv_folds": 3, "seed": 0, **kwargs}
    return tune_model("lightgbm", X, y, hyperparams_config={"lightgbm": hyperparams}, **kwargs, **CPU)


def _spy(monkeypatch, name):
    calls = []
    real = getattr(tuning, name)
    monkeypatch.setattr(tuning, name, lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


# --- metric -------------------------------------------------------------------

def test_default_metric_is_mcc(monkeypatch):
    assert inspect.signature(tune_model).parameters["metric"].default == "mcc"
    calls = _spy(monkeypatch, "matthews_corrcoef")
    _tune({"n_estimators": 10})
    assert len(calls) == 2 * 3


@pytest.mark.parametrize("metric,fn", [("auc", "roc_auc_score"), ("f1", "f1_score"), ("MCC", "matthews_corrcoef")])
def test_other_metrics(monkeypatch, metric, fn):
    calls = _spy(monkeypatch, fn)
    _, study = _tune({"n_estimators": 10}, metric=metric)
    assert calls
    if metric != "MCC":
        assert all(0 <= t.value <= 1 for t in study.trials)


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="tuning metric"):
        _tune({"n_estimators": 10}, metric="accuracy")


def test_auc_skips_single_class_folds():
    y = np.ones(5, dtype=int)
    assert tuning._binary_score("auc", y, y, np.linspace(0, 1, 5)) is None
    y = np.array([0, 1, 1, 0])
    assert tuning._binary_score("auc", y, y, np.array([0.1, 0.9, 0.8, 0.2])) == 1.0


def test_regression_scores_negative_mse():
    rng = np.random.default_rng(0)
    X = rng.random((60, 5))
    y = X[:, 0] + 0.1 * rng.standard_normal(60)
    _, study = tune_model("lightgbm", X, y, task_type="continuous", n_trials=2, cv_folds=3, seed=0,
                          hyperparams_config={"lightgbm": {"n_estimators": 10}}, **CPU)
    assert all(t.value < 0 for t in study.trials)


# --- constant models ------------------------------------------------------------

def test_constant_trials_are_flagged_and_skipped(caplog):
    """F1's best trial is constant and must not be chosen."""
    caplog.set_level(logging.INFO, logger="bac_nortia")
    # uncapped user range: single-leaf trees
    _, study = _tune({"min_child_samples": [5, 100], "n_estimators": 20}, n_trials=10, metric="f1")
    constant = [t for t in study.trials if t.user_attrs["constant"]]
    usable = [t for t in study.trials if not t.user_attrs["constant"]]
    assert constant and usable
    chosen = study.trials[study.user_attrs["best_trial_number"]]
    assert not chosen.user_attrs["constant"]
    assert chosen.value == max(t.value for t in usable)
    assert max(t.value for t in constant) > chosen.value  # optuna's own best is constant
    assert study.user_attrs["all_constant"] is False
    assert f"{len(constant)} of 10 tuning trials gave a constant model" in caplog.text
    assert "(constant)" in caplog.text


def test_all_constant_warns_and_returns_model(caplog):
    caplog.set_level(logging.INFO, logger="bac_nortia")
    model, study = _tune({"min_child_samples": 500, "n_estimators": 10})
    assert study.user_attrs["all_constant"] is True
    assert all(t.user_attrs["constant"] for t in study.trials)
    assert study.user_attrs["best_trial_number"] in (0, 1)
    assert model.model is None and model.params["min_child_samples"] == 500
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("All 2 tuning trials gave a constant model" in r.getMessage() for r in warnings)
    assert any("min_child_samples=500" in r.getMessage() for r in warnings)


# --- leaf-size caps -------------------------------------------------------------

def _suggest(model):
    trial = optuna.create_study().ask()
    return model.get_optuna_params(trial), trial.distributions


def test_lightgbm_default_range_is_capped(caplog):
    caplog.set_level(logging.INFO, logger="bac_nortia")
    m = LightGBMModel(seed=0, **CPU)
    m.set_tuning_data(94, np.ones(94))
    params, dists = _suggest(m)
    assert dists["min_child_samples"].high == 11  # 94 * 0.5 / 4
    assert 5 <= params["min_child_samples"] <= 11
    assert "min_child_samples search range capped to 5-11" in caplog.text


def test_lightgbm_cap_uses_fixed_subsample():
    m = LightGBMModel(seed=0, hyperparams_config={"subsample": 1.0}, **CPU)
    m.set_tuning_data(94, np.ones(94))
    assert _suggest(m)[1]["min_child_samples"].high == 23


def test_lightgbm_cap_collapses_to_fixed_value():
    m = LightGBMModel(seed=0, **CPU)
    m.set_tuning_data(30, np.ones(30))
    params, dists = _suggest(m)
    assert params["min_child_samples"] == 5
    assert "min_child_samples" not in dists


def test_user_range_is_not_capped(caplog):
    m = LightGBMModel(seed=0, hyperparams_config={"min_child_samples": [5, 100]}, **CPU)
    m.set_tuning_data(94, np.ones(94))
    assert _suggest(m)[1]["min_child_samples"].high == 100
    assert any(r.levelno == logging.WARNING and "min_child_samples" in r.getMessage() for r in caplog.records)


def test_large_data_is_not_capped(caplog):
    caplog.set_level(logging.INFO, logger="bac_nortia")
    m = LightGBMModel(seed=0, **CPU)
    m.set_tuning_data(1000, np.ones(1000))
    assert _suggest(m)[1]["min_child_samples"].high == 100
    assert "capped" not in caplog.text


@pytest.mark.parametrize("n,n_neg,task,expected", [
    (94, 24, "binary", None),      # hessian 12 -> 1: fixed
    (200, 100, "binary", 6),       # 50 * 0.5 / 4
    (400, 200, "binary", 10),      # cap 12 is above the default range
    (40, 0, "continuous", 5),      # hessian = n for squared error
])
def test_xgboost_min_child_weight_cap(n, n_neg, task, expected):
    m = XGBoostModel(task_type=task, seed=0, **CPU)
    y = np.r_[np.zeros(n_neg), np.ones(n - n_neg)] if task == "binary" else np.zeros(n)
    m.set_tuning_data(n, y)
    params, dists = _suggest(m)
    if expected is None:
        assert params["min_child_weight"] == 1 and "min_child_weight" not in dists
    else:
        assert dists["min_child_weight"].high == expected


def test_capped_value_reaches_final_model():
    """A cap to one value still reaches the returned model."""
    X, y = _staph_like(n=36)
    model, study = _tune({"n_estimators": 10}, data=(X, y))
    assert "min_child_samples" not in study.trials[0].params
    assert model.params["min_child_samples"] == 5  # wrapper default is 20
    assert study.user_attrs["best_params"]["min_child_samples"] == 5
