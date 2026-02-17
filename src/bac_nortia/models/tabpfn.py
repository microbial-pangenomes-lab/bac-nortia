"""TabPFN model wrapper with feature selection workaround."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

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

    def __init__(self, task_type: str = "binary", seed: int = 42, max_features: int = 100, **kwargs):
        if task_type != "binary":
            logger.warning("TabPFN only supports binary classification. Falling back to binary.")
            task_type = "binary"
        self.task_type = task_type
        self.seed = seed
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
        mi = mutual_info_classif(X, y, random_state=self.seed)
        self.selected_features = np.argsort(mi)[-self.max_features:]
        return X[:, self.selected_features]

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier

        X_train = self._select_features(X_train, y_train)
        self.model = TabPFNClassifier(device="cpu", N_ensemble_configurations=16)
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
        return {
            "max_features": trial.suggest_int("max_features", 50, 200),
            "N_ensemble_configurations": trial.suggest_categorical(
                "N_ensemble_configurations", [4, 8, 16, 32]
            ),
        }

    def set_params(self, **params):
        if "max_features" in params:
            self.max_features = params.pop("max_features")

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
