"""TabICL model wrapper (tabicl >= 2.2, TabICLv2 checkpoints)."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import issparse
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from bac_nortia.models.base import BaseModel

logger = logging.getLogger(__name__)

DEFAULT_RANGES = {
    "max_features": (50, 500),
    "n_estimators": [4, 8, 16, 32],
}


class TabICLModel(BaseModel):
    """TabICL wrapper for binary classification and regression.

    Memory grows with rows x columns, so only the max_features columns with the
    highest mutual information with the target are used.
    """

    def __init__(self, task_type: str = "binary", seed: int | None = None, max_features: int = 500,
                 hyperparams_config: dict | None = None, **kwargs):
        if task_type not in ("binary", "continuous"):
            raise ValueError(f"TabICL supports 'binary' and 'continuous' tasks, not '{task_type}'")
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        self.use_gpu = kwargs.pop("use_gpu", False)
        n_jobs = kwargs.pop("n_jobs", None)
        self.n_jobs = None if n_jobs in (None, 0) else int(n_jobs)
        self.max_features = int(self._fixed("max_features", max_features))
        self.n_estimators = int(self._fixed("n_estimators", 8))
        self.selected_features: np.ndarray | None = None
        self.model = None

    def _fixed(self, name, default):
        """The config value when it is fixed (not a range or a list), else default."""
        value = self.hyperparams_config.get(name)
        if value is None or isinstance(value, (list, tuple)):
            return default
        return value

    @property
    def device(self) -> str:
        return "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"

    @staticmethod
    def _to_dense(X) -> np.ndarray:
        if issparse(X):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def _select_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Keep the max_features columns with the highest mutual information with y."""
        if X.shape[1] <= self.max_features:
            self.selected_features = np.arange(X.shape[1])
            return X
        mi_fn = mutual_info_classif if self.task_type == "binary" else mutual_info_regression
        mi = mi_fn(X, y, random_state=self.seed)
        self.selected_features = np.sort(np.argsort(mi, kind="stable")[-self.max_features:])
        return X[:, self.selected_features]

    def _columns(self, X) -> np.ndarray:
        X = self._to_dense(X)
        return X if self.selected_features is None else X[:, self.selected_features]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabicl import TabICLClassifier, TabICLRegressor

        y_train = np.asarray(y_train)
        X_train = self._select_features(self._to_dense(X_train), y_train)
        cls = TabICLClassifier if self.task_type == "binary" else TabICLRegressor
        if self.task_type == "binary":
            y_train = y_train.astype(int)
        logger.info("TabICL on %s: %d samples x %d features, %d estimators",
                    self.device, X_train.shape[0], X_train.shape[1], self.n_estimators)
        self.model = cls(n_estimators=self.n_estimators, random_state=self.seed,
                         device=self.device, n_jobs=self.n_jobs)
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(self._columns(X))

    def predict_proba(self, X):
        if self.task_type != "binary":
            return None
        return self.model.predict_proba(self._columns(X))[:, 1]

    def get_optuna_params(self, trial) -> dict:
        """Optuna suggestions; a fixed config value skips tuning, [min, max] or a list sets the space."""
        params = {}
        mf = self.hyperparams_config.get("max_features")
        if isinstance(mf, (list, tuple)) and len(mf) == 2:
            params["max_features"] = trial.suggest_int("max_features", int(mf[0]), int(mf[1]))
        elif mf is not None:
            params["max_features"] = int(mf)
        else:
            lo, hi = DEFAULT_RANGES["max_features"]
            params["max_features"] = trial.suggest_int("max_features", lo, hi)

        ne = self.hyperparams_config.get("n_estimators")
        if isinstance(ne, (list, tuple)):
            params["n_estimators"] = trial.suggest_categorical("n_estimators", [int(v) for v in ne])
        elif ne is not None:
            params["n_estimators"] = int(ne)
        else:
            params["n_estimators"] = trial.suggest_categorical("n_estimators", DEFAULT_RANGES["n_estimators"])
        return params

    def set_params(self, **params):
        """Apply tuned values; values fixed in hyperparams_config are kept."""
        for name in ("max_features", "n_estimators"):
            if name in params and self._fixed(name, None) is None:
                setattr(self, name, int(params[name]))

    def save(self, path):
        path = Path(path)
        # saved without a device so that a GPU-fitted model loads on a CPU-only machine
        device = self.model.device
        self.model.device = None
        try:
            with open(path.with_suffix(".pkl"), "wb") as f:
                pickle.dump({
                    "model": self.model,
                    "task_type": self.task_type,
                    "selected_features": self.selected_features,
                    "max_features": self.max_features,
                    "n_estimators": self.n_estimators,
                }, f)
        finally:
            self.model.device = device

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
        obj = cls(task_type=data["task_type"], max_features=data["max_features"])
        obj.n_estimators = data["n_estimators"]
        obj.model = data["model"]
        obj.selected_features = data["selected_features"]
        return obj
