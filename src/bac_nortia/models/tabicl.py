"""TabICL model wrapper (tabicl >= 2.2, TabICLv2 checkpoints)."""

from __future__ import annotations

import inspect
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel
from bac_nortia.models.feature_selection import select_top

logger = logging.getLogger(__name__)

DEFAULT_RANGES = {
    "max_features": (50, 500),
    "n_estimators": [4, 8, 16, 32],
}
# rows per tabicl predict call; larger inputs are predicted in chunks
PREDICT_CHUNK_ROWS = 8192


class TabICLModel(BaseModel):
    """TabICL wrapper on the max_features top-MI columns, since memory grows with rows x columns."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, max_features: int = 500,
                 hyperparams_config: dict | None = None, discrete_features: bool = True, **kwargs):
        if task_type not in ("binary", "continuous"):
            raise ValueError(f"TabICL supports 'binary' and 'continuous' tasks, not '{task_type}'")
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        self.use_gpu = kwargs.pop("use_gpu", False)
        n_jobs = kwargs.pop("n_jobs", None)
        self.n_jobs = None if n_jobs in (None, 0) else int(n_jobs)
        self.max_features = int(self._fixed("max_features", max_features))
        self.n_estimators = int(self._fixed("n_estimators", 8))
        self.discrete_features = discrete_features
        self.selected_features: np.ndarray | None = None
        self.selection_scores: np.ndarray | None = None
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
    def _dense(X) -> np.ndarray:
        return X.toarray() if issparse(X) else np.asarray(X)

    def _select_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Keep the max_features columns with the highest mutual information with y."""
        self.selected_features, self.selection_scores = select_top(
            X, y, self.max_features, task_type=self.task_type,
            discrete=self.discrete_features, seed=self.seed, n_jobs=self.n_jobs)
        return X[:, self.selected_features].astype(np.float32)

    def _columns(self, X) -> np.ndarray:
        X = self._dense(X)
        if self.selected_features is not None:
            X = X[:, self.selected_features]
        return X.astype(np.float32)

    def explain_columns(self) -> np.ndarray | None:
        return self.selected_features

    def _chunked(self, fn, X: np.ndarray) -> np.ndarray:
        """Apply fn in row chunks: tabicl holds all rows' embeddings at once (~90 GB at 230k rows); test rows are independent."""
        n = PREDICT_CHUNK_ROWS
        if X.shape[0] <= n:
            return fn(X)
        return np.concatenate([fn(X[i:i + n]) for i in range(0, X.shape[0], n)])

    def _proba1(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict_for_explain(self, X_selected):
        X_selected = np.asarray(X_selected, dtype=np.float32)
        if self.task_type == "binary":
            return self._chunked(self._proba1, X_selected)
        return self._chunked(self.model.predict, X_selected)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabicl import TabICLClassifier, TabICLRegressor

        y_train = np.asarray(y_train)
        X_train = self._select_features(self._dense(X_train), y_train)
        cls = TabICLClassifier if self.task_type == "binary" else TabICLRegressor
        if self.task_type == "binary":
            y_train = y_train.astype(int)
        logger.info("TabICL on %s: %d samples x %d features, %d estimators",
                    self.device, X_train.shape[0], X_train.shape[1], self.n_estimators)
        kwargs = {"n_estimators": self.n_estimators, "random_state": self.seed,
                  "device": self.device, "n_jobs": self.n_jobs}
        if "use_amp" in inspect.signature(cls.__init__).parameters:
            # no AMP: GPU matches CPU
            kwargs["use_amp"] = self.hyperparams_config.get("use_amp", False)
        self.model = cls(**kwargs)
        self.model.fit(X_train, y_train)
        self.device_used = self.device

    def predict(self, X):
        return self._chunked(self.model.predict, self._columns(X))

    def predict_proba(self, X):
        if self.task_type != "binary":
            return None
        return self._chunked(self._proba1, self._columns(X))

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
                    "selection_scores": self.selection_scores,
                    "discrete_features": self.discrete_features,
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
        obj = cls(task_type=data["task_type"], max_features=data["max_features"],
                  discrete_features=data["discrete_features"])
        obj.n_estimators = data["n_estimators"]
        obj.model = data["model"]
        obj.selected_features = data["selected_features"]
        obj.selection_scores = data["selection_scores"]
        return obj
