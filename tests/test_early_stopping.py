"""Early stopping is always on; early_stopping_rounds sets the patience."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from bac_nortia.config import NortiaConfig
from bac_nortia.models.catboost import CatBoostModel
from bac_nortia.models.registry import get_model
from bac_nortia.models.tuning import tune_model
from bac_nortia.pipeline import NortiaPipeline
from test_cli import TestUseGpuConfigPrecedence


@pytest.mark.parametrize("flag", ["--early-stopping", "--no-early-stopping"])
def test_option_removed(tmp_path, capsys, flag):
    from bac_nortia.__main__ import main
    args = TestUseGpuConfigPrecedence._train_args(None, tmp_path, flag)
    with patch("sys.argv", ["bac-nortia"] + args):
        with pytest.raises(SystemExit):
            main()
    assert "unrecognized arguments" in capsys.readouterr().err


def test_config_has_no_switch():
    assert not hasattr(NortiaConfig(), "early_stopping")
    assert NortiaConfig().early_stopping_rounds == 50


def test_every_fit_gets_validation_data(data_dir: Path, tmp_path, monkeypatch, caplog):
    calls = []
    real_fit = CatBoostModel.fit

    def spy(self, X_train, y_train, X_val=None, y_val=None):
        calls.append((X_val is not None, self.early_stopping_rounds))
        return real_fit(self, X_train, y_train, X_val, y_val)

    monkeypatch.setattr(CatBoostModel, "fit", spy)
    caplog.set_level("INFO", logger="bac_nortia")
    config = NortiaConfig(
        phenotype_path=str(data_dir / "data.tsv"),
        phenotype_column="phenotype",
        variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
        model="catboost",
        model_hyperparams={"catboost": {"iterations": 20}},
        n_optuna_trials=1,
        cv_folds=2,
        random_seed=42,
        use_gpu=False,
        n_jobs=2,
        early_stopping_rounds=7,
        output_dir=str(tmp_path),
    )
    NortiaPipeline(config, skip_shap=True).run()

    # 2 CV folds plus the final fit (no separate fit on the training split)
    assert calls == [(True, 7)] * 3
    meta = json.loads((tmp_path / "training_metadata.json").read_text())
    assert meta["early_stopping_rounds"] == 7
    assert "early_stopping" not in meta
    assert "Fitting the best model with the validation split for early stopping" in caplog.text


def test_tune_model_returns_unfitted_model(binary_small):
    X, y = binary_small
    model, study = tune_model("xgboost", X, y, n_trials=1, cv_folds=2, seed=0,
                              use_gpu=False, n_jobs=1)
    assert model.model is None
    assert set(study.best_trial.params) <= set(model.params)


def _trees(name, model):
    m = model.model
    if name == "catboost":
        return m.tree_count_
    if name == "xgboost":
        return m.get_booster().num_boosted_rounds()
    return m.booster_.num_trees()


def _rounds_run(name, model):
    """Rounds trained, including patience (CatBoost and LightGBM keep trees up to the best)."""
    if name == "catboost":
        return len(next(iter(model.model.get_evals_result()["validation"].values())))
    if name == "lightgbm":
        return len(next(iter(model.model.evals_result_["valid_0"].values())))
    return _trees(name, model)


def _noise(seed=1):
    rng = np.random.default_rng(seed)
    X, y = rng.integers(0, 2, (400, 40)).astype(float), rng.integers(0, 2, 400)
    Xv, yv = rng.integers(0, 2, (100, 40)).astype(float), rng.integers(0, 2, 100)
    return X, y, Xv, yv


@pytest.mark.parametrize("name", ["catboost", "xgboost", "lightgbm"])
class TestBoostingModels:
    def test_validation_set_stops_early(self, name):
        """A noise target must not grow all 500 trees."""
        X, y, Xv, yv = _noise()
        model = get_model(name, task_type="binary", seed=0, use_gpu=False, n_jobs=2)
        model.fit(X, y, Xv, yv)
        assert _trees(name, model) < 500

    def test_rounds_are_honoured(self, name):
        """More patience grows more trees on the same data."""
        X, y, Xv, yv = _noise()
        trees = []
        for rounds in (5, 100):
            model = get_model(name, task_type="binary", seed=0, use_gpu=False, n_jobs=2,
                              early_stopping_rounds=rounds)
            model.fit(X, y, Xv, yv)
            trees.append(_rounds_run(name, model))
        assert trees[0] < trees[1]

    def test_without_validation_data_runs_all_rounds(self, name):
        X, y, _, _ = _noise()
        model = get_model(name, task_type="binary", seed=0, use_gpu=False, n_jobs=2)
        model.fit(X, y)
        assert _trees(name, model) == 500

    def test_regression(self, name):
        X, y, Xv, yv = _noise(2)
        model = get_model(name, task_type="continuous", seed=0, use_gpu=False, n_jobs=2,
                          early_stopping_rounds=5)
        model.fit(X, y.astype(float), Xv, yv.astype(float))
        assert _trees(name, model) < 500
        assert model.predict(Xv).shape == (100,)
