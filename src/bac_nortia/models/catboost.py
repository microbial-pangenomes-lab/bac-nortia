"""CatBoost model wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel


class CatBoostModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int = 42, n_jobs: int = 1, **kwargs):
        self.task_type = task_type
        self.seed = seed
        self.params = {
            "iterations": 500,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 3.0,
            "random_seed": seed,
            "verbose": 0,
            "allow_writing_files": False,
            "thread_count": n_jobs,
        }
        self.params.update(kwargs)
        self.model = None

    def _build_model(self):
        from catboost import CatBoostClassifier, CatBoostRegressor

        params = dict(self.params)
        if self.task_type == "binary":
            params["auto_class_weights"] = "Balanced"
            params["eval_metric"] = "Logloss"
            self.model = CatBoostClassifier(**params)
        else:
            params["eval_metric"] = "RMSE"
            self.model = CatBoostRegressor(**params)

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense())
        return np.asarray(X)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._build_model()
        X_train = self._to_dense(X_train)
        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = (self._to_dense(X_val), y_val)
            fit_params["early_stopping_rounds"] = 50
        self.model.fit(X_train, y_train, **fit_params)

    def predict(self, X):
        return self.model.predict(self._to_dense(X)).ravel()

    def predict_proba(self, X):
        if self.task_type == "binary":
            return self.model.predict_proba(self._to_dense(X))[:, 1]
        return None

    def get_optuna_params(self, trial) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "iterations": trial.suggest_int("iterations", 50, 500),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        }

    def set_params(self, **params):
        self.params.update(params)

    def save(self, path):
        path = Path(path)
        self.model.save_model(str(path.with_suffix(".cbm")))

    @classmethod
    def load(cls, path):
        from catboost import CatBoostClassifier
        path = Path(path)
        obj = cls()
        obj.model = CatBoostClassifier()
        obj.model.load_model(str(path.with_suffix(".cbm")))
        return obj
