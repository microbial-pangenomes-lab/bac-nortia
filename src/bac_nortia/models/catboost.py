"""CatBoost model wrapper."""

from __future__ import annotations

import json
from pathlib import Path
import logging
import numpy as np
import torch
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel

logger = logging.getLogger(__name__)


class CatBoostModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int | None = None, n_jobs: int = 1, hyperparams_config: dict | None = None, **kwargs):
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        
        use_gpu = kwargs.pop("use_gpu", False)
        # rounds without improvement on the validation data passed to fit()
        self.early_stopping_rounds = int(kwargs.pop("early_stopping_rounds", 50))
        device = "GPU" if use_gpu and torch.cuda.is_available() else "CPU"
        
        if use_gpu and device == "CPU":
            logger.info("GPU not available, falling back to CPU")
        
        self.n_jobs = n_jobs
        self.params = {
            "iterations": 500,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 3.0,
            "bootstrap_type": "Bayesian",  # needed for bagging_temperature to have an effect
            "verbose": 0,
            "allow_writing_files": False,
            "thread_count": n_jobs,
            "task_type": device,
        }
        if seed is not None:
            self.params["random_seed"] = seed
            
        self.params.update(kwargs)
        self._apply_fixed_params()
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
            # use_best_model is on by default with an eval_set
            fit_params["early_stopping_rounds"] = self.early_stopping_rounds
        self.model.fit(X_train, y_train, **fit_params)
        self.device_used = str(self.params.get("task_type", "CPU")).lower()

    def predict(self, X):
        return self.model.predict(self._to_dense(X)).ravel()

    def predict_proba(self, X):
        if self.task_type == "binary":
            return self.model.predict_proba(self._to_dense(X))[:, 1]
        return None

    def get_optuna_params(self, trial) -> dict:
        """Return Optuna-suggested hyperparameters, respecting hyperparams_config."""
        default_ranges = {
            "learning_rate": (0.01, 0.3),
            "depth": (3, 8),
            "l2_leaf_reg": (1.0, 10.0),
            "iterations": (50, 500),
            "bagging_temperature": (0, 1),
        }

        params = {}
        for param_name, default_range in default_ranges.items():
            config_value = self.hyperparams_config.get(param_name)

            if config_value is not None:
                if not isinstance(config_value, (list, tuple)):
                    # fixed value: not tuned
                    params[param_name] = config_value
                elif len(config_value) == 2 and all(isinstance(x, (int, float)) for x in config_value):
                    min_val, max_val = config_value
                    if param_name in ["depth", "iterations"]:
                        params[param_name] = trial.suggest_int(param_name, int(min_val), int(max_val))
                    elif param_name == "learning_rate":
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=True)
                    else:
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val)
                else:
                    raise ValueError(f"Invalid config value for {param_name}: {config_value}")
            else:
                if param_name in ["depth", "iterations"]:
                    params[param_name] = trial.suggest_int(param_name, default_range[0], default_range[1])
                elif param_name == "learning_rate":
                    params[param_name] = trial.suggest_float(param_name, default_range[0], default_range[1], log=True)
                else:
                    params[param_name] = trial.suggest_float(param_name, default_range[0], default_range[1])

        return params

    def set_params(self, **params):
        self.params.update(params)

    def save(self, path):
        path = Path(path)
        metadata = {
            "task_type": self.task_type,
            "params": self.params,
        }
        with open(path.with_suffix(".metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        self.model.save_model(str(path.with_suffix(".cbm")))

    @classmethod
    def load(cls, path):
        from catboost import CatBoostClassifier, CatBoostRegressor
        path = Path(path)
        metadata_path = path.with_suffix(".metadata.json")
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
            task_type = metadata.get("task_type", "binary")
            params = metadata.get("params", {})
        else:
            # older saves have no metadata file
            task_type = "binary"
            params = {}

        obj = cls(task_type=task_type)
        if params:
            obj.params.update(params)
        obj.model = CatBoostClassifier() if task_type == "binary" else CatBoostRegressor()
        obj.model.load_model(str(path.with_suffix(".cbm")))
        obj.device_used = str(obj.params.get("task_type", "CPU")).lower()
        return obj
