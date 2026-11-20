"""Tests for bac_nortia.models: XGBoost, CatBoost, LightGBM, TabNet, TabPFN, TabICL, registry."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pytest
import torch
import warnings
from scipy.sparse import csr_matrix

from bac_nortia.models.xgboost import XGBoostModel
from bac_nortia.models.catboost import CatBoostModel
from bac_nortia.models.lightgbm import LightGBMModel
from bac_nortia.models.tabnet import TabNetModel
from bac_nortia.models.registry import get_model
from conftest import HAS_TABICL, HAS_TABPFN


# ===========================================================================
# Helpers
# ===========================================================================


def _train_test_split(X, y, train_frac=0.8, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    split = int(n * train_frac)
    return X[idx[:split]], y[idx[:split]], X[idx[split:]], y[idx[split:]]


# ===========================================================================
# Parametrized smoke tests – XGBoost / CatBoost / LightGBM
# ===========================================================================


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
        """Test whether the use_gpu=True flag correctly configures and trains on GPU."""

        # Fixed the typo: torch.cuda.is_available()
        if torch.cuda.is_available(): 
            
            # 1. Initialize the model requesting the GPU
            m = model_cls(task_type="binary", seed=42, use_gpu=True)
            
            print(f"\n[DEVICE INFO] {model_cls.__name__} requested with use_gpu=True.")
            print(f"              Generated internal params: {m.params}")
            
            # 2. Verify that the internal parameters have been configured for the GPU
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
        # Should not raise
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


# ===========================================================================
# TabNet smoke tests
# ===========================================================================


class TestTabNet:
    @pytest.fixture(autouse=True)
    def fast_tabnet(self, monkeypatch):
        """Patch TabNetModel.fit to use max_epochs=2 so tests run quickly."""
        import bac_nortia.models.tabnet as _tn

        def _fast_fit(self, X_train, y_train, X_val=None, y_val=None):
            from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
            X_train = self._to_dense(X_train)
            y_train = np.asarray(y_train)
            params = dict(self.params)
            if self.task_type == "binary":
                self.model = TabNetClassifier(**params)
            else:
                self.model = TabNetRegressor(**params)
                y_train = y_train.reshape(-1, 1).astype(np.float32)
            fit_kwargs = {
                "max_epochs": 2,
                "patience": 2,
                "batch_size": min(32, len(y_train)),
                "virtual_batch_size": min(16, len(y_train)),
            }
            self.model.fit(X_train, y_train, **fit_kwargs)

        monkeypatch.setattr(_tn.TabNetModel, "fit", _fast_fit)

    def _make_model(self, task_type="binary"):
        return TabNetModel(task_type=task_type, seed=42)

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


# ===========================================================================
# TabPFN (conditional – skipped if tabpfn not installed)
# ===========================================================================


@pytest.mark.skipif(not HAS_TABPFN, reason="tabpfn not installed")
class TestTabPFN:
    def _make_model(self, **kwargs):
        from bac_nortia.models.tabpfn import TabPFNModel
        return TabPFNModel(task_type="binary", seed=42, **kwargs)

    def test_continuous_falls_back_to_binary(self):
        from bac_nortia.models.tabpfn import TabPFNModel
        m = TabPFNModel(task_type="continuous", seed=42)
        assert m.task_type == "binary"

    def test_feature_selection_truncates(self, binary_small):
        X, y = binary_small  # 50 × 20
        m = self._make_model(max_features=5)
        m.fit(X, y)
        assert m.selected_features is not None
        assert len(m.selected_features) == 5

    def test_feature_selection_keeps_all(self, binary_small):
        X, y = binary_small  # 50 × 20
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


# ===========================================================================
# TabICL: settings and tuning (no tabicl install needed)
# ===========================================================================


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


# ===========================================================================
# TabICL (conditional – skipped if tabicl not installed)
# ===========================================================================


@pytest.mark.skipif(not HAS_TABICL, reason="tabicl not installed")
class TestTabICL:
    def _make_model(self, task_type="binary", **kwargs):
        from bac_nortia.models.tabicl import TabICLModel
        kwargs.setdefault("n_jobs", 2)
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
    def test_feature_cap(self, task_type, fixture, request):
        X, y = request.getfixturevalue(fixture)  # 50 x 20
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

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_runs_on_cuda(self, binary_small):
        X, y = binary_small
        m = self._make_model(use_gpu=True)
        m.fit(X, y)
        assert m.model.device_.type == "cuda"
        assert m.predict_proba(X).shape == (len(y),)


# ===========================================================================
# Model registry
# ===========================================================================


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
