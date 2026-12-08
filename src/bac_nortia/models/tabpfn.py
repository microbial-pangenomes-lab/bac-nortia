"""TabPFN model wrapper with feature selection workaround."""

from __future__ import annotations

import inspect
import logging
import pickle
from pathlib import Path
import torch
import os
import numpy as np
from scipy.sparse import issparse
from bac_nortia.models.base import BaseModel
from bac_nortia.models.feature_selection import select_top

logger = logging.getLogger(__name__)


def _inference_precision(value):
    """float32 by default; "auto" keeps the library default."""
    if value is None:
        return torch.float32
    if isinstance(value, str) and isinstance(getattr(torch, value, None), torch.dtype):
        return getattr(torch, value)
    return value


class TabPFNModel(BaseModel):
    """TabPFN wrapper (binary only); keeps the max_features top-MI columns because of TabPFN's feature limit."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, max_features: int = 100, hyperparams_config: dict | None = None, discrete_features: bool = True, **kwargs):
        if task_type != "binary":
            logger.warning("TabPFN only supports binary classification. Falling back to binary.")
            task_type = "binary"
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        # n_jobs is used only by the feature selection
        self.use_gpu = kwargs.pop("use_gpu", False)
        n_jobs = kwargs.pop("n_jobs", None)
        self.n_jobs = None if n_jobs in (None, 0) else int(n_jobs)
        self.max_features = max_features
        self.discrete_features = discrete_features
        self.selected_features: np.ndarray | None = None
        self.selection_scores: np.ndarray | None = None
        self.model = None

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense())
        return np.asarray(X)

    def _select_features(self, X, y):
        """Select top features by mutual information."""
        X = self._to_dense(X)
        self.selected_features, self.selection_scores = select_top(
            X, y, self.max_features, task_type="binary",
            discrete=self.discrete_features, seed=self.seed, n_jobs=self.n_jobs)
        return X[:, self.selected_features]

    def explain_columns(self) -> np.ndarray | None:
        return self.selected_features

    def predict_for_explain(self, X_selected):
        return self.model.predict_proba(np.asarray(X_selected))[:, 1]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier

        X_train = self._select_features(X_train, y_train)

        # config key N_ensemble_configurations is TabPFN's n_estimators
        n_ens_config = self.hyperparams_config.get("N_ensemble_configurations")
        if n_ens_config is not None and not isinstance(n_ens_config, list):
            n_estimators = int(n_ens_config)
        else:
            n_estimators = 8  # TabPFN's default
        
        device = "cpu"
        if self.use_gpu and torch.cuda.is_available():
            try:

                print(torch.zeros(1).cuda(), file=open(os.devnull, 'w'))
                device = "cuda"
            except Exception as e:

                logger.warning(f"GPU test failed ({e}). Falling back to CPU for TabPFN.")
                device = "cpu"
        
        logger.info(f"Initializing TabPFN on device: {device}")
        
        kwargs = {"device": device, "n_estimators": n_estimators}
        accepted = inspect.signature(TabPFNClassifier.__init__).parameters
        if "random_state" in accepted:
            kwargs["random_state"] = self.seed
        precision = _inference_precision(self.hyperparams_config.get("inference_precision"))
        if "inference_precision" in accepted and precision != "auto":
            # float32: GPU matches CPU
            kwargs["inference_precision"] = precision
        self.model = TabPFNClassifier(**kwargs)
        self.model.fit(X_train, y_train)
        self.device_used = device

    def predict(self, X):
        X = self._to_dense(X)
        if self.selected_features is not None:
            X = X[:, self.selected_features]
        return self.model.predict(X)

    def predict_proba(self, X):
        X = self._to_dense(X)
        if self.selected_features is not None:
            X = X[:, self.selected_features]
        return self.model.predict_proba(X)[:, 1]

    def get_optuna_params(self, trial) -> dict:
        """Return Optuna-suggested hyperparameters, respecting hyperparams_config."""
        default_ranges = {
            "max_features": (50, 200),
            "N_ensemble_configurations": [4, 8, 16, 32],
        }

        params = {}

        max_features_config = self.hyperparams_config.get("max_features")
        if max_features_config is not None:
            if isinstance(max_features_config, (list, tuple)) and len(max_features_config) == 2:
                params["max_features"] = trial.suggest_int("max_features", int(max_features_config[0]), int(max_features_config[1]))
            else:
                params["max_features"] = max_features_config
        else:
            params["max_features"] = trial.suggest_int("max_features", default_ranges["max_features"][0], default_ranges["max_features"][1])

        n_ens_config = self.hyperparams_config.get("N_ensemble_configurations")
        if n_ens_config is not None:
            if isinstance(n_ens_config, list) and all(isinstance(x, int) for x in n_ens_config):
                params["N_ensemble_configurations"] = trial.suggest_categorical("N_ensemble_configurations", n_ens_config)
            else:
                params["N_ensemble_configurations"] = n_ens_config
        else:
            params["N_ensemble_configurations"] = trial.suggest_categorical("N_ensemble_configurations", default_ranges["N_ensemble_configurations"])

        return params

    def set_params(self, **params):
        """Update model parameters, but skip fixed values from hyperparams_config."""
        if "max_features" in params:
            config_value = self.hyperparams_config.get("max_features")
            if not (config_value is not None and not isinstance(config_value, (list, tuple))):
                self.max_features = params.pop("max_features")

        # N_ensemble_configurations is read from hyperparams_config in fit

    def save(self, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump({
                "model": self.model,
                "selected_features": self.selected_features,
                "selection_scores": self.selection_scores,
                "discrete_features": self.discrete_features,
                "max_features": self.max_features,
            }, f)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
        # models saved by 0.1.0 have no selection scores
        obj = cls(max_features=data["max_features"],
                  discrete_features=data.get("discrete_features", False))
        obj.model = data["model"]
        obj.selected_features = data["selected_features"]
        obj.selection_scores = data.get("selection_scores")
        return obj
