"""TabNet model wrapper."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel


class TabNetModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int = 42, **kwargs):
        self.task_type = task_type
        self.seed = seed
        self.params = {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "lambda_sparse": 1e-3,
            "seed": seed,
            "verbose": 0,
        }
        self.params.update(kwargs)
        self.model = None

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense(), dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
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
            "max_epochs": 100,
            "patience": 15,
            "batch_size": min(256, len(y_train)),
            "virtual_batch_size": min(128, len(y_train)),
        }

        if X_val is not None and y_val is not None:
            X_val = self._to_dense(X_val)
            y_val_fit = np.asarray(y_val)
            if self.task_type != "binary":
                y_val_fit = y_val_fit.reshape(-1, 1).astype(np.float32)
            fit_kwargs["eval_set"] = [(X_val, y_val_fit)]
            fit_kwargs["eval_name"] = ["val"]
            if self.task_type == "binary":
                fit_kwargs["eval_metric"] = ["logloss"]
            else:
                fit_kwargs["eval_metric"] = ["rmse"]

        self.model.fit(X_train, y_train, **fit_kwargs)

    def predict(self, X):
        X = self._to_dense(X)
        preds = self.model.predict(X)
        return preds.ravel()

    def predict_proba(self, X):
        if self.task_type == "binary":
            X = self._to_dense(X)
            return self.model.predict_proba(X)[:, 1]
        return None

    def get_optuna_params(self, trial) -> dict:
        n_d = trial.suggest_int("n_d", 4, 64)
        return {
            "n_d": n_d,
            "n_a": n_d,
            "n_steps": trial.suggest_int("n_steps", 3, 10),
            "gamma": trial.suggest_float("gamma", 1.0, 2.0),
            "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-1, log=True),
        }

    def set_params(self, **params):
        self.params.update(params)

    def save(self, path):
        path = Path(path)
        self.model.save_model(str(path.with_suffix("")))

    @classmethod
    def load(cls, path):
        from pytorch_tabnet.tab_model import TabNetClassifier
        path = Path(path)
        obj = cls()
        obj.model = TabNetClassifier()
        obj.model.load_model(str(path.with_suffix(".zip")))
        return obj
