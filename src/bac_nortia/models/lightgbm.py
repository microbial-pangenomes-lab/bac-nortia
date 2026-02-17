"""LightGBM model wrapper."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import lightgbm as lgb

from bac_nortia.models.base import BaseModel


class LightGBMModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int = 42, n_jobs: int = 1, **kwargs):
        self.task_type = task_type
        self.seed = seed
        self.params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": -1,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbosity": -1,
        }
        self.params.update(kwargs)
        self.model = None

    def _build_model(self):
        params = dict(self.params)
        if self.task_type == "binary":
            params["is_unbalance"] = True
            params["objective"] = "binary"
            params["metric"] = "binary_logloss"
            self.model = lgb.LGBMClassifier(**params)
        else:
            params["objective"] = "regression"
            params["metric"] = "rmse"
            self.model = lgb.LGBMRegressor(**params)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._build_model()
        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["callbacks"] = [lgb.log_evaluation(period=0)]
        self.model.fit(X_train, y_train, **fit_params)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.task_type == "binary":
            return self.model.predict_proba(X)[:, 1]
        return None

    def get_optuna_params(self, trial) -> dict:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        }

    def set_params(self, **params):
        self.params.update(params)

    def save(self, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump({"model": self.model, "task_type": self.task_type, "params": self.params}, f)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
        obj = cls(task_type=data["task_type"])
        obj.model = data["model"]
        obj.params = data["params"]
        return obj

    @property
    def supports_sparse(self):
        return True
