"""XGBoost model wrapper."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import xgboost as xgb

from bac_nortia.models.base import BaseModel


class XGBoostModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int = 42, n_jobs: int = 1, **kwargs):
        self.task_type = task_type
        self.seed = seed
        self.params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": n_jobs,
            "verbosity": 0,
        }
        self.params.update(kwargs)
        self.model = None

    def _build_model(self, scale_pos_weight: float | None = None):
        params = dict(self.params)
        if self.task_type == "binary":
            params["objective"] = "binary:logistic"
            params["eval_metric"] = "logloss"
            if scale_pos_weight is not None:
                params["scale_pos_weight"] = scale_pos_weight
            self.model = xgb.XGBClassifier(**params)
        else:
            params["objective"] = "reg:squarederror"
            params["eval_metric"] = "rmse"
            self.model = xgb.XGBRegressor(**params)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        scale_pos_weight = None
        if self.task_type == "binary":
            n_pos = np.sum(y_train == 1)
            n_neg = np.sum(y_train == 0)
            if n_pos > 0:
                scale_pos_weight = n_neg / n_pos

        self._build_model(scale_pos_weight)

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = False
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
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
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
