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
        device = "GPU" if use_gpu and torch.cuda.is_available() else "CPU"
        
        if use_gpu and device == "cpu": 
            logger.info("GPU not available, falling back to CPU")
            device = "CPU"
        
        self.n_jobs = n_jobs
        self.params = {
            "iterations": 500,
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 3.0,
            "verbose": 0,
            "allow_writing_files": False,
            "thread_count": n_jobs,
            "task_type": device,
        }
        if seed is not None:
            self.params["random_seed"] = seed
            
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
        """Return Optuna-suggested hyperparameters, respecting hyperparams_config."""
        # Default parameter ranges
        default_ranges = {
            "learning_rate": (0.01, 0.3),
            "depth": (3, 8),
            "l2_leaf_reg": (1.0, 10.0),
            "iterations": (50, 500),
            "bagging_temperature": (0, 1),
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
                    if param_name in ["depth", "iterations"]:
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
                if param_name in ["depth", "iterations"]:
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
        # Save metadata
        metadata = {
            "task_type": self.task_type,
            "params": self.params,
        }
        with open(path.with_suffix(".metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        # Save model
        self.model.save_model(str(path.with_suffix(".cbm")))

    @classmethod
    def load(cls, path):
        from catboost import CatBoostClassifier
        path = Path(path)
        # Load metadata
        metadata_path = path.with_suffix(".metadata.json")
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
            task_type = metadata.get("task_type", "binary")
            params = metadata.get("params", {})
        else:
            # Backward compatibility
            task_type = "binary"
            params = {}

        obj = cls(task_type=task_type)
        if params:
            obj.params.update(params)
        obj.model = CatBoostClassifier()
        obj.model.load_model(str(path.with_suffix(".cbm")))
        return obj
