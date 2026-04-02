"""TabPFN model wrapper with feature selection workaround."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
import torch
import os
import numpy as np
from scipy.sparse import issparse
from sklearn.feature_selection import mutual_info_classif

from bac_nortia.models.base import BaseModel

logger = logging.getLogger(__name__)


class TabPFNModel(BaseModel):
    """TabPFN wrapper. Binary classification only.

    Uses mutual information feature selection to reduce to max_features
    before fitting, since TabPFN has strict feature limits.
    """

    def __init__(self, task_type: str = "binary", seed: int | None = None, max_features: int = 100, hyperparams_config: dict | None = None, **kwargs):
        if task_type != "binary":
            logger.warning("TabPFN only supports binary classification. Falling back to binary.")
            task_type = "binary"
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        # TabPFN doesn't use n_jobs, it handles parallelization internally
        # Filter out n_jobs from kwargs if present
        self.use_gpu = kwargs.pop("use_gpu", False)
        self.max_features = max_features
        self.selected_features: np.ndarray | None = None
        self.model = None

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense())
        return np.asarray(X)

    def _select_features(self, X, y):
        """Select top features by mutual information."""
        X = self._to_dense(X)
        if X.shape[1] <= self.max_features:
            self.selected_features = np.arange(X.shape[1])
            return X
        mi = mutual_info_classif(X, y, random_state=self.seed if self.seed is not None else None)
        self.selected_features = np.argsort(mi)[-self.max_features:]
        return X[:, self.selected_features]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier

        X_train = self._select_features(X_train, y_train)

        # Get n_ensemble_configurations from hyperparams_config or use default
        # Note: TabPFN uses 'n_estimators' as the parameter name
        n_ens_config = self.hyperparams_config.get("N_ensemble_configurations")
        if n_ens_config is not None and not isinstance(n_ens_config, list):
            # Fixed value
            n_estimators = int(n_ens_config)
        else:
            n_estimators = 8  # Default (matches TabPFN default)
        
        device = "cpu"
        if self.use_gpu and torch.cuda.is_available():
            try:

                print(torch.zeros(1).cuda(), file=open(os.devnull, 'w'))
                device = "cuda"
            except Exception as e:

                logger.warning(f"GPU test failed ({e}). Falling back to CPU for TabPFN.")
                device = "cpu"
        
        logger.info(f"Initializing TabPFN on device: {device}")
        
        self.model = TabPFNClassifier(
            device=device, 
            n_estimators=n_estimators
        )
        self.model.fit(X_train, y_train)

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
        # Default parameter ranges
        default_ranges = {
            "max_features": (50, 200),
            "N_ensemble_configurations": [4, 8, 16, 32],
        }

        # Apply user-provided hyperparams config if available
        params = {}

        # Handle max_features
        max_features_config = self.hyperparams_config.get("max_features")
        if max_features_config is not None:
            if isinstance(max_features_config, (list, tuple)) and len(max_features_config) == 2:
                # Range [min, max]
                params["max_features"] = trial.suggest_int("max_features", int(max_features_config[0]), int(max_features_config[1]))
            else:
                # Fixed value
                params["max_features"] = max_features_config
        else:
            params["max_features"] = trial.suggest_int("max_features", default_ranges["max_features"][0], default_ranges["max_features"][1])

        # Handle N_ensemble_configurations (categorical) - maps to n_estimators in TabPFN
        n_ens_config = self.hyperparams_config.get("N_ensemble_configurations")
        if n_ens_config is not None:
            if isinstance(n_ens_config, list) and all(isinstance(x, int) for x in n_ens_config):
                # Custom categorical options
                params["N_ensemble_configurations"] = trial.suggest_categorical("N_ensemble_configurations", n_ens_config)
            else:
                # Fixed value
                params["N_ensemble_configurations"] = n_ens_config
        else:
            params["N_ensemble_configurations"] = trial.suggest_categorical("N_ensemble_configurations", default_ranges["N_ensemble_configurations"])

        return params

    def set_params(self, **params):
        """Update model parameters, but skip fixed values from hyperparams_config."""
        # Handle max_features specially (stored as instance attribute)
        if "max_features" in params:
            config_value = self.hyperparams_config.get("max_features")
            # Only update if not a fixed value in config
            if not (config_value is not None and not isinstance(config_value, (list, tuple))):
                self.max_features = params.pop("max_features")

        # N_ensemble_configurations is stored in hyperparams_config and used in fit
        # No need to update anything else here

    def save(self, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump({
                "model": self.model,
                "selected_features": self.selected_features,
                "max_features": self.max_features,
            }, f)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
        obj = cls(max_features=data["max_features"])
        obj.model = data["model"]
        obj.selected_features = data["selected_features"]
        return obj
