"""LightGBM model wrapper."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
import torch
import numpy as np
import lightgbm as lgb
import logging
from bac_nortia.models.base import BaseModel

logger = logging.getLogger(__name__)

class LightGBMModel(BaseModel):
    def __init__(self, task_type: str = "binary", seed: int | None = None, n_jobs: int = 1, hyperparams_config: dict | None = None, **kwargs):
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        
        use_gpu = kwargs.pop("use_gpu", False)
        device = "gpu" if use_gpu and torch.cuda.is_available() else "cpu"

        if use_gpu and device == "cpu": 
            logger.info("GPU not available, falling back to CPU")
            device = "cpu"
            
        self.n_jobs = n_jobs
        self.params = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": -1,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_jobs": n_jobs,
            "verbosity": -1,
            "device": device,
        }
        if seed is not None:
            self.params["random_state"] = seed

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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return self.model.predict(X)

    def predict_proba(self, X):
            if self.task_type == "binary":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    return self.model.predict_proba(X)[:, 1]
            return None

    def get_optuna_params(self, trial) -> dict:
        """Return Optuna-suggested hyperparameters, respecting hyperparams_config."""
        # Default parameter ranges
        default_ranges = {
            "learning_rate": (0.01, 0.3),
            "num_leaves": (15, 127),
            "max_depth": (3, 12),
            "min_child_samples": (5, 100),
            "subsample": (0.5, 1.0),
            "colsample_bytree": (0.3, 1.0),
            "n_estimators": (50, 500),
        }

        # Apply user-provided hyperparams config if available
        params = {}
        for param_name, default_range in default_ranges.items():
            config_value = self.hyperparams_config.get(param_name)

            if config_value is not None:
                # Check if it's a fixed value (not a list/tuple)
                if not isinstance(config_value, (list, tuple)):
                    # Fixed value - don't tune, use exact value
                    params[param_name] = config_value
                elif len(config_value) == 2 and all(isinstance(x, (int, float)) for x in config_value):
                    # Range [min, max]
                    min_val, max_val = config_value
                    if param_name in ["num_leaves", "max_depth", "min_child_samples", "n_estimators"]:
                        params[param_name] = trial.suggest_int(param_name, int(min_val), int(max_val))
                    elif param_name == "learning_rate":
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=True)
                    else:
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val)
                else:
                    # Fallback to default config format
                    raise ValueError(f"Invalid config value for {param_name}: {config_value}")
            else:
                # Use default ranges
                if param_name in ["num_leaves", "max_depth", "min_child_samples", "n_estimators"]:
                    params[param_name] = trial.suggest_int(param_name, default_range[0], default_range[1])
                elif param_name == "learning_rate":
                    params[param_name] = trial.suggest_float(param_name, default_range[0], default_range[1], log=True)
                else:
                    params[param_name] = trial.suggest_float(param_name, default_range[0], default_range[1])

        return params

    def set_params(self, **params):
        """Update model parameters, but skip fixed values from hyperparams_config."""
        # Don't override fixed parameters from hyperparams_config
        for key, value in params.items():
            config_value = self.hyperparams_config.get(key)
            # Only update if not a fixed value in config
            if not (config_value is not None and not isinstance(config_value, (list, tuple))):
                self.params[key] = value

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
