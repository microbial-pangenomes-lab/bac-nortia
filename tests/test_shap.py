"""SHAP is computed on the columns a model uses, and on the rows it explains."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("shap")

from bac_nortia.interpretation.shap_analysis import compute_shap_values, plot_shap_summary
from bac_nortia.models.base import BaseModel
from bac_nortia.models.xgboost import XGBoostModel


class _Linear(BaseModel):
    """Probability from a fixed linear score, optionally on a subset of columns."""

    def __init__(self, columns=None, n_features=10):
        super().__init__(task_type="binary", seed=0)
        self.columns = None if columns is None else np.asarray(columns)
        self.w = np.linspace(1.0, 2.0, n_features if columns is None else len(columns))

    def _proba(self, X):
        return 1 / (1 + np.exp(-(np.asarray(X) @ self.w - self.w.sum() / 2)))

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        pass

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def predict_proba(self, X):
        X = np.asarray(X)
        return self._proba(X if self.columns is None else X[:, self.columns])

    def explain_columns(self):
        return self.columns

    def predict_for_explain(self, X_selected):
        return self._proba(X_selected)

    def get_optuna_params(self, trial):
        return {}

    def set_params(self, **params):
        pass

    def save(self, path):
        pass

    @classmethod
    def load(cls, path):
        return cls()


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = (rng.random((40, 10)) < 0.5).astype(np.float64)
    return X, [f"f{i}" for i in range(10)]


def test_selected_columns_only(data):
    X, names = data
    model = _Linear(columns=[2, 5, 7])
    values, used, X_explained = compute_shap_values(model, X, names, max_samples=15)
    assert used == ["f2", "f5", "f7"]
    assert values.shape == X_explained.shape == (15, 3)
    rows = {tuple(r) for r in X[:, [2, 5, 7]]}
    assert all(tuple(r) in rows for r in X_explained)
    # local accuracy: SHAP values add up to prediction minus the expected value
    pred = model.predict_for_explain(X_explained)
    spread = (values.sum(axis=1) - pred)
    assert np.ptp(spread) < 1e-6


def test_all_columns_without_selection(data):
    X, names = data
    values, used, X_explained = compute_shap_values(_Linear(), X, names, max_samples=15)
    assert used == names
    assert values.shape == X_explained.shape == (15, 10)


def test_summary_plot_gets_matching_rows(data, tmp_path):
    # more rows than max_samples: the plot must receive the explained rows only
    X, names = data
    values, used, X_explained = compute_shap_values(_Linear(columns=[1, 3, 4, 8]), X, names, max_samples=12)
    plot_shap_summary(values, X_explained, used, tmp_path / "summary.png", top_n=3)
    assert (tmp_path / "summary.png").stat().st_size > 0


@pytest.fixture
def kernel_spy(monkeypatch):
    """Record the background and the shap_values kwargs of every KernelExplainer."""
    import shap

    seen = {"background": [], "kwargs": []}

    class Spy(shap.KernelExplainer):
        def __init__(self, model, data, **kw):
            seen["background"].append(np.array(data, copy=True))
            super().__init__(model, data, **kw)

        def shap_values(self, X, **kw):
            seen["kwargs"].append(kw)
            return super().shap_values(X, **kw)

    monkeypatch.setattr(shap, "KernelExplainer", Spy)
    return seen


def test_background_from_given_rows_and_columns(data, kernel_spy):
    X, names = data
    train = np.random.default_rng(1).random((50, 10))  # distinct rows, unlike X
    cols = [2, 5, 7]
    compute_shap_values(_Linear(columns=cols), X, names, max_samples=4,
                        background=train, n_background=6, nsamples=30, seed=0)
    bg = kernel_spy["background"][0]
    assert bg.shape == (6, 3)
    candidates = {tuple(r) for r in train[:, cols]}
    assert all(tuple(r) in candidates for r in bg)
    assert len({tuple(r) for r in bg}) == 6  # drawn without replacement


def test_background_defaults_to_explained_data(data, kernel_spy):
    X, names = data
    compute_shap_values(_Linear(), X, names, max_samples=4, n_background=5, nsamples=30, seed=0)
    bg = kernel_spy["background"][0]
    assert bg.shape == (5, 10)
    assert all(tuple(r) in {tuple(x) for x in X} for r in bg)


def test_small_data_uses_all_background_rows(data, kernel_spy):
    X, names = data
    compute_shap_values(_Linear(), X, names, max_samples=4, background=X[:7],
                        n_background=20, nsamples=30, seed=0)
    np.testing.assert_array_equal(kernel_spy["background"][0], X[:7])


def test_seed_makes_values_reproducible(data):
    X, names = data
    train = np.random.default_rng(2).random((60, 10))
    run = lambda seed: compute_shap_values(_Linear(columns=[0, 3, 4, 9]), X, names, max_samples=5,
                                           background=train, n_background=8, nsamples=40, seed=seed)[0]
    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))


def test_nsamples_reaches_the_explainer(data, kernel_spy):
    X, names = data
    compute_shap_values(_Linear(), X, names, max_samples=3, n_background=4, nsamples=37, seed=0)
    assert kernel_spy["kwargs"][0]["nsamples"] == 37


def test_pipeline_passes_shap_settings(data_dir, tmp_path, monkeypatch):
    """The pipeline draws the background from the training split with the config settings."""
    import bac_nortia.pipeline as pipeline_mod
    from bac_nortia.config import NortiaConfig
    from bac_nortia.pipeline import NortiaPipeline

    seen = {}
    real = pipeline_mod.compute_shap_values

    def spy(model, X, names, **kw):
        seen.update(kw, X_rows=X.shape[0])
        return real(model, X, names, **kw)

    monkeypatch.setattr(pipeline_mod, "compute_shap_values", spy)
    config = NortiaConfig(
        phenotype_path=str(data_dir / "data.tsv"), phenotype_column="phenotype",
        variant_inputs=[("rtab", str(data_dir / "gene_presence_absence.Rtab"))],
        model="xgboost", n_optuna_trials=1, cv_folds=2, random_seed=11, use_gpu=False, n_jobs=1,
        shap_background_samples=7, shap_nsamples=99, output_dir=str(tmp_path))
    NortiaPipeline(config).run()
    assert (seen["n_background"], seen["nsamples"], seen["seed"]) == (7, 99, 11)
    assert seen["background"].shape[0] > seen["X_rows"]  # training split, not the test split


def test_tree_models_unchanged(data):
    X, names = data
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = XGBoostModel(task_type="binary", seed=0)
    m.fit(X, y)
    values, used, X_explained = compute_shap_values(m, X, names)
    assert used == names
    assert values.shape == X.shape
    assert X_explained is X


def test_explained_rows_are_a_seeded_random_subset(data, kernel_spy):
    """Explained rows are a seeded random subset."""
    _, names = data
    X = np.arange(400, dtype=float).reshape(40, 10) / 400  # row i starts with i / 40
    run = lambda seed: compute_shap_values(_Linear(), X, names, max_samples=5, n_background=4,
                                           nsamples=20, seed=seed)[2]
    a = run(1)
    np.testing.assert_array_equal(a, run(1))
    assert a.shape == (5, 10)
    rows = (a[:, 0] * 40).round().astype(int).tolist()
    np.testing.assert_array_equal(a, X[rows])
    assert rows == sorted(rows) and rows != list(range(5))
