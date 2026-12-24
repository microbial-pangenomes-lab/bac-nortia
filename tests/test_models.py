"""Tests for bac_nortia.models and the model registry."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pytest
import torch
import warnings
from scipy.sparse import csr_matrix, issparse

from bac_nortia.models.xgboost import XGBoostModel
from bac_nortia.models.catboost import CatBoostModel
from bac_nortia.models.lightgbm import LightGBMModel
from bac_nortia.models.tabnet import TabNetModel
from bac_nortia.models.registry import get_model
from conftest import HAS_TABICL, HAS_TABPFN


def _train_test_split(X, y, train_frac=0.8, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    split = int(n * train_frac)
    return X[idx[:split]], y[idx[:split]], X[idx[split:]], y[idx[split:]]


@pytest.mark.parametrize(
    "model_cls",
    [XGBoostModel, CatBoostModel, LightGBMModel],
    ids=["xgboost", "catboost", "lightgbm"],
)
class TestTreeModels:
    """Smoke tests shared by XGBoost, CatBoost, LightGBM."""

    def _make_model(self, model_cls, task_type="binary"):
        return model_cls(task_type=task_type, seed=42, n_jobs=1)
        
    def test_use_gpu_flag_configuration(self, model_cls, binary_small):
        if torch.cuda.is_available(): 
            
            m = model_cls(task_type="binary", seed=42, use_gpu=True)
            
            print(f"\n[DEVICE INFO] {model_cls.__name__} requested with use_gpu=True.")
            print(f"              Generated internal params: {m.params}")
            
            params_str = str(m.params).lower()
            has_gpu_param = "gpu" in params_str or "cuda" in params_str
            
            assert has_gpu_param, (
                f"Error: {model_cls.__name__} did not configure GPU parameters. "
                f"Current params: {m.params}"
            )
                
        else: 
            warnings.warn("\n[INFO] Your system does not support CUDA, skipping the actual GPU training test.", UserWarning)
            
    def test_binary_fit_predict(self, model_cls, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model(model_cls)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)
        assert set(preds.tolist()).issubset({0, 1, 0.0, 1.0})

    def test_binary_predict_proba(self, model_cls, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model(model_cls)
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)
        assert proba is not None
        assert proba.shape == (len(y_te),)
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    def test_continuous_fit_predict(self, model_cls, continuous_small):
        X, y = continuous_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model(model_cls, task_type="continuous")
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)
        assert preds.dtype in [np.float32, np.float64]

    def test_continuous_predict_proba_none(self, model_cls, continuous_small):
        X, y = continuous_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model(model_cls, task_type="continuous")
        m.fit(X_tr, y_tr)
        assert m.predict_proba(X_te) is None

    def test_save_load_roundtrip(self, model_cls, binary_small, tmp_path):
        X, y = binary_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model(model_cls)
        m.fit(X_tr, y_tr)
        preds_before = m.predict(X_te)

        save_path = tmp_path / "model"
        m.save(str(save_path))
        m2 = model_cls.load(str(save_path))
        preds_after = m2.predict(X_te)
        np.testing.assert_array_equal(preds_before, preds_after)

    def test_with_validation_set(self, model_cls, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_val, y_val = _train_test_split(X, y)
        m = self._make_model(model_cls)
        m.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
        preds = m.predict(X_val)
        assert preds.shape == (len(y_val),)

    def test_supports_sparse_flag(self, model_cls, binary_small):
        """XGBoost and LightGBM should support sparse; CatBoost should not."""
        m = self._make_model(model_cls)
        if model_cls in (XGBoostModel, LightGBMModel):
            assert m.supports_sparse is True
        elif model_cls is CatBoostModel:
            assert m.supports_sparse is False


class TestTabNet:
    @pytest.fixture(autouse=True)
    def fast_tabnet(self, monkeypatch):
        """2 epochs so tests run quickly."""
        monkeypatch.setattr(TabNetModel, "max_epochs", 2)
        monkeypatch.setattr(TabNetModel, "patience", 2)

    def _make_model(self, task_type="binary", **kwargs):
        return TabNetModel(task_type=task_type, seed=42, **kwargs)

    @staticmethod
    def _group_matrix(m):
        return m.model.network.tabnet.encoder.group_attention_matrix

    def test_no_dense_identity_matrices(self, binary_small):
        from bac_nortia.models.tabnet import _IdentityGroups
        X, y = binary_small
        m = self._make_model()
        m.fit(X, y)
        assert isinstance(self._group_matrix(m), _IdentityGroups)
        assert issparse(m.model.reducing_matrix)

    def test_patch_keeps_predictions(self, binary_small, monkeypatch):
        import pytorch_tabnet.abstract_model as abstract_model
        import pytorch_tabnet.utils as tabnet_utils
        X, y = binary_small
        with monkeypatch.context() as mp:  # pytorch-tabnet's own dense matrices
            mp.setattr(abstract_model, "create_group_matrix", tabnet_utils.create_group_matrix)
            mp.setattr(abstract_model, "create_explain_matrix", tabnet_utils.create_explain_matrix)
            mp.setattr(abstract_model, "_bac_nortia_patched", True, raising=False)
            dense = self._make_model()
            dense.fit(X, y)
            assert isinstance(self._group_matrix(dense), torch.Tensor)
        patched = self._make_model()
        patched.fit(X, y)
        assert not isinstance(self._group_matrix(patched), torch.Tensor)
        np.testing.assert_array_equal(dense.predict_proba(X), patched.predict_proba(X))

    def test_grouped_features_keep_original_matrix(self, binary_small):
        X, y = binary_small
        m = self._make_model(grouped_features=[[0, 1]])
        m.fit(X, y)
        assert isinstance(self._group_matrix(m), torch.Tensor)
        assert m.predict_proba(X).shape == (len(y),)

    def test_categorical_features_rejected(self):
        with pytest.raises(ValueError, match="categorical"):
            self._make_model(cat_idxs=[0], cat_dims=[2])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
    def test_gpu_fit_predict(self, binary_small):
        X, y = binary_small
        m = self._make_model(use_gpu=True)
        m.fit(X, y)
        assert m.model.device.type == "cuda"
        assert m.predict_proba(X).shape == (len(y),)

    def test_binary_fit_predict(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)

    def test_binary_predict_proba(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)
        assert proba is not None
        assert proba.shape == (len(y_te),)
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    def test_continuous_fit_predict(self, continuous_small):
        X, y = continuous_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model(task_type="continuous")
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)

    def test_continuous_predict_proba_none(self, continuous_small):
        X, y = continuous_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model(task_type="continuous")
        m.fit(X_tr, y_tr)
        assert m.predict_proba(X_te) is None

    def test_save_load_roundtrip(self, binary_small, tmp_path):
        X, y = binary_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        preds_before = m.predict(X_te)

        save_path = tmp_path / "tabnet_model"
        m.save(str(save_path))
        m2 = TabNetModel.load(str(save_path))
        preds_after = m2.predict(X_te)
        np.testing.assert_array_equal(preds_before, preds_after)
        assert not isinstance(self._group_matrix(m2), torch.Tensor)


@pytest.mark.skipif(not HAS_TABPFN, reason="tabpfn not installed, not authenticated, or skipped in GitHub Actions")
class TestTabPFN:
    def _make_model(self, **kwargs):
        from bac_nortia.models.tabpfn import TabPFNModel
        return TabPFNModel(task_type="binary", seed=42, **kwargs)

    def test_unknown_task_raises(self):
        from bac_nortia.models.tabpfn import TabPFNModel
        with pytest.raises(ValueError, match="binary"):
            TabPFNModel(task_type="multiclass", seed=42)

    def test_uses_v3_5_weights(self, binary_small):
        X, y = binary_small
        m = self._make_model(max_features=5)
        m.fit(X, y)
        assert "v3.5" in str(m.model.model_path) or "3_5" in str(m.model.model_path)

    def test_continuous_fit_predict(self, continuous_small):
        from bac_nortia.models.tabpfn import TabPFNModel
        X, y = continuous_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = TabPFNModel(task_type="continuous", seed=42, max_features=10)
        m.fit(X_tr, y_tr)
        assert type(m.model).__name__ == "TabPFNRegressor"
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),) and np.issubdtype(preds.dtype, np.floating)
        assert m.predict_proba(X_te) is None
        assert m.predict_for_explain(X_te[:, m.selected_features]).shape == (len(y_te),)

    def test_continuous_save_load_roundtrip(self, continuous_small, tmp_path):
        from bac_nortia.models.tabpfn import TabPFNModel
        X, y = continuous_small
        m = TabPFNModel(task_type="continuous", seed=42, max_features=10)
        m.fit(X, y)
        m.save(tmp_path / "m")
        # weights stay in the TabPFN cache, not in the saved model
        assert (tmp_path / "m.tabpfn_fit").exists()
        assert (tmp_path / "m.pkl").stat().st_size + (tmp_path / "m.tabpfn_fit").stat().st_size < 20e6
        m2 = TabPFNModel.load(tmp_path / "m")
        assert m2.task_type == "continuous" and m2.device_used == m.device_used
        np.testing.assert_allclose(m.predict(X), m2.predict(X), rtol=1e-6)

    def test_feature_selection_truncates(self, binary_small):
        X, y = binary_small
        m = self._make_model(max_features=5)
        m.fit(X, y)
        assert m.selected_features is not None
        assert len(m.selected_features) == 5

    def test_feature_selection_keeps_all(self, binary_small):
        X, y = binary_small
        m = self._make_model(max_features=100)
        m.fit(X, y)
        assert m.selected_features is not None
        assert len(m.selected_features) == 20

    def test_fit_predict(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)
        assert set(preds.tolist()).issubset({0, 1, 0.0, 1.0})

    def test_predict_proba(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)
        assert proba is not None
        assert proba.shape == (len(y_te),)
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    def test_save_load_roundtrip(self, binary_small, tmp_path):
        X, y = binary_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        preds_before = m.predict(X_te)

        save_path = tmp_path / "tabpfn_model"
        m.save(str(save_path))
        from bac_nortia.models.tabpfn import TabPFNModel
        m2 = TabPFNModel.load(str(save_path))
        preds_after = m2.predict(X_te)
        np.testing.assert_array_equal(preds_before, preds_after)

    def test_sparse_input(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        sp_tr = csr_matrix(X_tr)
        sp_te = csr_matrix(X_te)
        m = self._make_model()
        m.fit(sp_tr, y_tr)
        preds = m.predict(sp_te)
        assert preds.shape == (len(y_te),)


class TestTabICLSettings:
    def _model(self, **kwargs):
        from bac_nortia.models.tabicl import TabICLModel
        return TabICLModel(task_type="binary", seed=0, **kwargs)

    def test_rejects_unknown_task(self):
        from bac_nortia.models.tabicl import TabICLModel
        with pytest.raises(ValueError, match="binary"):
            TabICLModel(task_type="multiclass")

    def test_default_search_space(self):
        import optuna
        m = self._model()
        params = m.get_optuna_params(optuna.trial.FixedTrial({"max_features": 120, "n_estimators": 16}))
        assert params == {"max_features": 120, "n_estimators": 16}
        m.set_params(**params)
        assert (m.max_features, m.n_estimators) == (120, 16)

    def test_fixed_values_skip_tuning(self):
        import optuna
        m = self._model(hyperparams_config={"max_features": 30, "n_estimators": 4})
        assert (m.max_features, m.n_estimators) == (30, 4)
        params = m.get_optuna_params(optuna.trial.FixedTrial({}))
        assert params == {"max_features": 30, "n_estimators": 4}
        m.set_params(max_features=999, n_estimators=32)
        assert (m.max_features, m.n_estimators) == (30, 4)

    def test_range_and_list(self):
        import optuna
        m = self._model(hyperparams_config={"max_features": [10, 20], "n_estimators": [2, 4]})
        params = m.get_optuna_params(optuna.trial.FixedTrial({"max_features": 15, "n_estimators": 2}))
        assert params == {"max_features": 15, "n_estimators": 2}
        with pytest.raises(ValueError):
            m.get_optuna_params(optuna.trial.FixedTrial({"max_features": 15, "n_estimators": 8}))

    def test_device_follows_use_gpu(self):
        assert self._model(use_gpu=False).device == "cpu"
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert self._model(use_gpu=True).device == expected

    def test_max_features_from_pipeline_kwarg(self):
        assert self._model(max_features=77).max_features == 77


class TestFeatureSelectionInModels:
    """TabICL and TabPFN select with feature_selection.select_top (no model install needed)."""

    @pytest.fixture
    def binary_kmers(self):
        rng = np.random.default_rng(0)
        X = (rng.random((60, 30)) < 0.3).astype(np.int8)
        y = X[:, 4] | X[:, 9]
        return X, y

    @pytest.mark.parametrize("name", ["tabicl", "tabpfn"])
    @pytest.mark.parametrize("discrete", [True, False])
    def test_discrete_flag_reaches_selection(self, name, discrete, binary_kmers, monkeypatch):
        import bac_nortia.models.feature_selection as fs
        X, y = binary_kmers
        seen = []
        real = fs.mutual_info

        def spy(X, y, task_type="binary", discrete=True, seed=None, n_jobs=None):
            seen.append(discrete)
            return real(X, y, task_type, discrete, seed, n_jobs)

        monkeypatch.setattr(fs, "mutual_info", spy)
        m = get_model(name, task_type="binary", seed=0, max_features=5, discrete_features=discrete)
        Xs = m._select_features(X, y)
        assert seen == [discrete]
        assert Xs.shape == (60, 5)
        assert m.selection_scores.shape == (5,)
        np.testing.assert_array_equal(m.explain_columns(), m.selected_features)

    def test_selected_are_the_informative_columns(self, binary_kmers):
        X, y = binary_kmers
        m = get_model("tabicl", task_type="binary", seed=0, max_features=2)
        m._select_features(X, y)
        np.testing.assert_array_equal(m.selected_features, [4, 9])

    def test_default_models_explain_all_columns(self):
        assert get_model("xgboost").explain_columns() is None

    def test_tabpfn_model_saved_by_0_1_0_loads(self, tmp_path):
        import pickle
        from bac_nortia.models.tabpfn import TabPFNModel
        with open(tmp_path / "model.pkl", "wb") as f:
            pickle.dump({"model": None, "selected_features": np.arange(3), "max_features": 3}, f)
        m = TabPFNModel.load(tmp_path / "model")
        np.testing.assert_array_equal(m.selected_features, np.arange(3))
        assert m.selection_scores is None
        assert m.discrete_features is False


@pytest.mark.skipif(not HAS_TABICL, reason="tabicl not installed or skipped in GitHub Actions")
class TestTabICL:
    def _make_model(self, task_type="binary", **kwargs):
        from bac_nortia.models.tabicl import TabICLModel
        kwargs.setdefault("n_jobs", 2)
        kwargs.setdefault("discrete_features", False)
        m = TabICLModel(task_type=task_type, seed=42, **kwargs)
        m.n_estimators = 4
        return m

    def test_binary_fit_predict(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model()
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        proba = m.predict_proba(X_te)
        assert preds.shape == proba.shape == (len(y_te),)
        assert set(preds.tolist()).issubset({0, 1})
        assert np.all((proba >= 0.0) & (proba <= 1.0))

    def test_continuous_fit_predict(self, continuous_small):
        X, y = continuous_small
        X_tr, y_tr, X_te, y_te = _train_test_split(X, y)
        m = self._make_model("continuous")
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        assert preds.shape == (len(y_te),)
        assert np.all(np.isfinite(preds))
        assert m.predict_proba(X_te) is None

    @pytest.mark.parametrize("task_type,fixture", [("binary", "binary_small"), ("continuous", "continuous_small")])
    def test_chunked_prediction_is_unchanged(self, task_type, fixture, request, monkeypatch):
        """Large inputs (SHAP) go to tabicl in chunks, with the same predictions."""
        import bac_nortia.models.tabicl as tabicl_mod
        X, y = request.getfixturevalue(fixture)
        m = self._make_model(task_type, max_features=8)
        m.fit(X[:30], y[:30])
        X_new = np.vstack([X, X[::-1]])  # 100 rows
        whole = (m.predict_proba(X_new) if task_type == "binary" else m.predict(X_new),
                 m.predict_for_explain(X_new[:, m.selected_features]))

        sizes = []
        real = m.model.predict_proba if task_type == "binary" else m.model.predict
        name = "predict_proba" if task_type == "binary" else "predict"
        monkeypatch.setattr(m.model, name, lambda Z: sizes.append(len(Z)) or real(Z))
        monkeypatch.setattr(tabicl_mod, "PREDICT_CHUNK_ROWS", 7)
        chunked = (m.predict_proba(X_new) if task_type == "binary" else m.predict(X_new),
                   m.predict_for_explain(X_new[:, m.selected_features]))

        assert max(sizes) == 7 and sum(sizes) == 200
        for a, b in zip(whole, chunked):
            np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("task_type,fixture", [("binary", "binary_small"), ("continuous", "continuous_small")])
    def test_feature_cap(self, task_type, fixture, request):
        X, y = request.getfixturevalue(fixture)
        m = self._make_model(task_type, max_features=5)
        m.fit(X, y)
        assert len(m.selected_features) == 5
        assert np.all(np.diff(m.selected_features) > 0)
        assert m.model.n_features_in_ == 5
        m_all = self._make_model(task_type, max_features=100)
        m_all.fit(X, y)
        np.testing.assert_array_equal(m_all.selected_features, np.arange(20))

    def test_sparse_input(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        dense = self._make_model()
        dense.fit(X_tr, y_tr)
        sparse = self._make_model()
        sparse.fit(csr_matrix(X_tr), y_tr)
        np.testing.assert_allclose(sparse.predict_proba(csr_matrix(X_te)), dense.predict_proba(X_te))

    def test_same_seed_same_predictions(self, binary_small):
        X, y = binary_small
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        a, b = self._make_model(), self._make_model()
        a.fit(X_tr, y_tr)
        b.fit(X_tr, y_tr)
        np.testing.assert_array_equal(a.predict_proba(X_te), b.predict_proba(X_te))

    @pytest.mark.parametrize("task_type,fixture", [("binary", "binary_small"), ("continuous", "continuous_small")])
    def test_save_load_roundtrip(self, task_type, fixture, request, tmp_path):
        from bac_nortia.models.tabicl import TabICLModel
        X, y = request.getfixturevalue(fixture)
        X_tr, y_tr, X_te, _ = _train_test_split(X, y)
        m = self._make_model(task_type, max_features=10, use_gpu=True)
        m.fit(X_tr, y_tr)
        m.save(str(tmp_path / "tabicl_model"))
        assert m.model.device == m.device  # save leaves the fitted model untouched
        m2 = TabICLModel.load(str(tmp_path / "tabicl_model"))
        assert m2.task_type == task_type
        np.testing.assert_array_equal(m2.selected_features, m.selected_features)
        np.testing.assert_allclose(m2.predict(X_te), m.predict(X_te), rtol=1e-5, atol=1e-6)
        if task_type == "binary":
            np.testing.assert_allclose(m2.predict_proba(X_te), m.predict_proba(X_te), rtol=1e-5, atol=1e-6)

    def test_load_through_registry_instance(self, binary_small, tmp_path):
        # prediction.py calls load() on an instance made by get_model
        X, y = binary_small
        m = self._make_model()
        m.fit(X, y)
        m.save(str(tmp_path / "model"))
        loaded = get_model("tabicl", task_type="binary").load(tmp_path / "model")
        np.testing.assert_allclose(loaded.predict_proba(X), m.predict_proba(X), rtol=1e-5, atol=1e-6)

    def test_selection_scores_saved(self, binary_small, tmp_path):
        from bac_nortia.models.tabicl import TabICLModel
        X, y = binary_small
        m = self._make_model(max_features=5)
        m.fit(X, y)
        m.save(str(tmp_path / "m"))
        m2 = TabICLModel.load(str(tmp_path / "m"))
        np.testing.assert_array_equal(m2.selection_scores, m.selection_scores)
        assert m2.discrete_features is False

    @pytest.mark.parametrize("task_type,fixture", [("binary", "binary_small"), ("continuous", "continuous_small")])
    def test_predict_for_explain_matches_predict(self, task_type, fixture, request):
        X, y = request.getfixturevalue(fixture)
        m = self._make_model(task_type, max_features=6)
        m.fit(X, y)
        Xs = X[:, m.explain_columns()]
        expected = m.predict_proba(X) if task_type == "binary" else m.predict(X)
        np.testing.assert_allclose(m.predict_for_explain(Xs), expected, rtol=1e-6, atol=1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_runs_on_cuda(self, binary_small):
        X, y = binary_small
        m = self._make_model(use_gpu=True)
        m.fit(X, y)
        assert m.model.device_.type == "cuda"
        assert m.predict_proba(X).shape == (len(y),)


class TestRegistry:
    def test_get_xgboost(self):
        m = get_model("xgboost", task_type="binary", seed=0)
        assert isinstance(m, XGBoostModel)

    def test_get_catboost(self):
        m = get_model("catboost", task_type="binary", seed=0)
        assert isinstance(m, CatBoostModel)

    def test_get_lightgbm(self):
        m = get_model("lightgbm", task_type="binary", seed=0)
        assert isinstance(m, LightGBMModel)

    def test_get_tabnet(self):
        m = get_model("tabnet", task_type="binary", seed=0)
        assert isinstance(m, TabNetModel)

    def test_get_tabpfn(self):
        from bac_nortia.models.tabpfn import TabPFNModel
        m = get_model("tabpfn", task_type="binary", seed=0)
        assert isinstance(m, TabPFNModel)

    def test_get_tabicl(self):
        from bac_nortia.models.tabicl import TabICLModel
        m = get_model("tabicl", task_type="continuous", seed=0)
        assert isinstance(m, TabICLModel)
        assert m.task_type == "continuous"

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="(?i)unknown"):
            get_model("not_a_model")

    def test_task_type_and_seed_passed(self):
        m = get_model("xgboost", task_type="continuous", seed=123)
        assert m.task_type == "continuous"
        assert m.seed == 123


class TestDeviceDefaults:
    """GPU precision defaults, seeds and recorded device."""

    @pytest.mark.parametrize("name", ["xgboost", "catboost", "lightgbm"])
    def test_device_used_after_fit(self, name, binary_small):
        X, y = binary_small
        m = get_model(name, seed=0, use_gpu=False, n_jobs=1)
        assert m.device_used is None
        m.set_params(**({"iterations": 5} if name == "catboost" else {"n_estimators": 5}))
        m.fit(X, y)
        assert m.device_used == "cpu"

    def test_lightgbm_gpu_use_dp_default(self):
        m = LightGBMModel(seed=0)
        assert m.params["gpu_use_dp"] is True
        m._build_model()
        assert m.model.get_params()["gpu_use_dp"] is True
        assert LightGBMModel(seed=0, hyperparams_config={"gpu_use_dp": False}).params["gpu_use_dp"] is False

    @pytest.mark.parametrize("has_eval_x", [True, False])
    def test_lightgbm_validation_argument(self, has_eval_x, binary_small, monkeypatch):
        import bac_nortia.models.lightgbm as lgb_mod
        seen = {}
        monkeypatch.setattr(lgb_mod, "_HAS_EVAL_X", has_eval_x)
        monkeypatch.setattr(lgb_mod.lgb.LGBMClassifier, "fit", lambda self, X, y, **kw: seen.update(kw))
        X, y = binary_small
        LightGBMModel(seed=0, use_gpu=False, n_jobs=1).fit(X, y, X, y)
        if has_eval_x:
            assert "eval_set" not in seen and len(seen["eval_X"]) == len(seen["eval_y"]) == 1
        else:
            assert "eval_X" not in seen and len(seen["eval_set"]) == 1

    @staticmethod
    def _fake_module(monkeypatch, module, names, params):
        """Fake module whose estimators record their kwargs."""
        import sys
        import types
        calls = []

        def make(name):
            ns = {}
            exec(f"def __init__(self, {', '.join(p + '=None' for p in params)}):\n"
                 f"    calls.append(dict(locals()))", {"calls": calls}, ns)
            return type(name, (), {"__init__": ns["__init__"], "fit": lambda self, X, y: None})

        fake = types.ModuleType(module)
        for name in names:
            setattr(fake, name, make(name))
        monkeypatch.setitem(sys.modules, module, fake)
        return calls

    @staticmethod
    def _fake_tabpfn(monkeypatch, with_v3_5=True):
        """Fake tabpfn whose create_default_for_version records (class, version, kwargs)."""
        import enum
        import sys
        import types
        calls = []

        def make(name):
            @classmethod
            def create(cls, version, **kwargs):
                calls.append((name, version.value, kwargs))
                return cls()
            return type(name, (), {"create_default_for_version": create, "fit": lambda self, X, y: None})

        fake, constants = types.ModuleType("tabpfn"), types.ModuleType("tabpfn.constants")
        fake.TabPFNClassifier, fake.TabPFNRegressor = make("TabPFNClassifier"), make("TabPFNRegressor")
        constants.ModelVersion = enum.Enum("ModelVersion", {"V2_5": "v2.5", **({"V3_5": "v3.5"} if with_v3_5 else {})})
        fake.__version__ = "10.3.0" if with_v3_5 else "6.4.1"
        monkeypatch.setitem(sys.modules, "tabpfn", fake)
        monkeypatch.setitem(sys.modules, "tabpfn.constants", constants)
        return calls

    @pytest.mark.parametrize("config,expected", [
        ({}, torch.float32),
        ({"inference_precision": "float64"}, torch.float64),
        ({"inference_precision": "auto"}, None),
    ])
    def test_tabpfn_seed_and_precision(self, config, expected, binary_small, monkeypatch):
        from bac_nortia.models.tabpfn import TabPFNModel
        calls = self._fake_tabpfn(monkeypatch)
        X, y = binary_small
        m = TabPFNModel(seed=7, max_features=5, hyperparams_config=config)
        m.fit(X, y)
        _, _, kwargs = calls[-1]
        assert kwargs["random_state"] == 7
        assert kwargs.get("inference_precision") == expected
        assert m.device_used == "cpu"

    def test_tabpfn_cpu_sample_limit(self, monkeypatch):
        from bac_nortia.models import tabpfn
        calls = self._fake_tabpfn(monkeypatch)
        rng = np.random.default_rng(0)
        X = rng.integers(0, 2, (tabpfn.CPU_SAMPLE_LIMIT + 1, 5)).astype(float)
        y = rng.integers(0, 2, len(X))
        with pytest.raises(RuntimeError, match="needs a GPU.*--no-use-gpu"):
            tabpfn.TabPFNModel(use_gpu=False, max_features=5).fit(X, y)
        assert not calls
        # at the limit it runs
        tabpfn.TabPFNModel(use_gpu=False, max_features=5).fit(X[:-1], y[:-1])
        assert calls
        monkeypatch.setattr(tabpfn.torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="no usable GPU"):
            tabpfn.check_cpu_samples(len(X), tabpfn.select_device(True), True)

    @pytest.mark.parametrize("task_type,fixture,cls", [
        ("binary", "binary_small", "TabPFNClassifier"),
        ("continuous", "continuous_small", "TabPFNRegressor"),
    ])
    def test_tabpfn_v3_5_per_task(self, task_type, fixture, cls, request, monkeypatch):
        from bac_nortia.models.tabpfn import TabPFNModel
        calls = self._fake_tabpfn(monkeypatch)
        X, y = request.getfixturevalue(fixture)
        TabPFNModel(task_type=task_type, seed=0, max_features=5).fit(X, y)
        assert calls[-1][:2] == (cls, "v3.5")

    def test_tabpfn_tuned_estimators_applied(self, binary_small, monkeypatch):
        from bac_nortia.models.tabpfn import TabPFNModel
        calls = self._fake_tabpfn(monkeypatch)
        X, y = binary_small
        m = TabPFNModel(seed=0, max_features=5)
        m.set_params(max_features=3, N_ensemble_configurations=16)
        m.fit(X, y)
        assert calls[-1][2]["n_estimators"] == 16 and len(m.selected_features) == 3
        fixed = TabPFNModel(seed=0, hyperparams_config={"N_ensemble_configurations": 4})
        fixed.set_params(N_ensemble_configurations=16)
        assert fixed.n_estimators == 4

    def test_tabpfn_too_old(self, binary_small, monkeypatch):
        from bac_nortia.models.tabpfn import TabPFNModel
        self._fake_tabpfn(monkeypatch, with_v3_5=False)
        X, y = binary_small
        with pytest.raises(ImportError, match="tabpfn>=9.0.0"):
            TabPFNModel(seed=0, max_features=5).fit(X, y)

    @pytest.mark.parametrize("config,expected", [({}, False), ({"use_amp": "auto"}, "auto")])
    def test_tabicl_use_amp(self, config, expected, binary_small, monkeypatch):
        from bac_nortia.models.tabicl import TabICLModel
        calls = self._fake_module(monkeypatch, "tabicl", ["TabICLClassifier", "TabICLRegressor"],
                                  ["n_estimators", "random_state", "device", "n_jobs", "use_amp"])
        X, y = binary_small
        m = TabICLModel(seed=0, max_features=5, hyperparams_config=config)
        m.fit(X, y)
        assert calls[-1]["use_amp"] == expected
        assert m.device_used == "cpu"

    def test_tabicl_without_use_amp(self, binary_small, monkeypatch):
        from bac_nortia.models.tabicl import TabICLModel
        calls = self._fake_module(monkeypatch, "tabicl", ["TabICLClassifier", "TabICLRegressor"],
                                  ["n_estimators", "random_state", "device", "n_jobs"])
        X, y = binary_small
        TabICLModel(seed=0, max_features=5).fit(X, y)
        assert "use_amp" not in calls[-1]
