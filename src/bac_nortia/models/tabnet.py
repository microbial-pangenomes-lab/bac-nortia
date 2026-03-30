"""TabNet model wrapper."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import os
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel


class TabNetModel(BaseModel):
    # TabNet doesn't support n_jobs parameter
    _cached_device = None

    def __init__(self, task_type: str = "binary", seed: int = 42, hyperparams_config: dict | None = None, **kwargs):
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        use_gpu = kwargs.pop("use_gpu", False)
        
        if TabNetModel._cached_device is None:
            if use_gpu and torch.cuda.is_available():
                try:
                    with open(os.devnull, 'w') as fnull:
                        print(torch.zeros(1).cuda(), file=fnull)
                    TabNetModel._cached_device = "cuda"
                except Exception as e:
                    from logging import getLogger
                    getLogger(__name__).warning(f"TabNet GPU test failed ({e}). Falling back to CPU.")
                    TabNetModel._cached_device = "cpu"
            else:
                TabNetModel._cached_device = "cpu"

        device = TabNetModel._cached_device
                
        # TabNet doesn't support n_jobs, filter it out
        kwargs = {k: v for k, v in kwargs.items() if k != 'n_jobs'}
        self.params = {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "lambda_sparse": 1e-3,
            "seed": seed,
            "verbose": 0,
            "device_name": device,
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
        """Return Optuna-suggested hyperparameters, respecting hyperparams_config."""
        # Default parameter ranges (using nested dict for dependent params)
        default_ranges = {
            "n_d": (4, 64),
            "n_a": None,  # Same as n_d
            "n_steps": (3, 10),
            "gamma": (1.0, 2.0),
            "lambda_sparse": (1e-6, 1e-1),
        }

        # Determine n_d first (either from config or trial)
        n_d_config = self.hyperparams_config.get("n_d")
        if n_d_config is not None:
            if isinstance(n_d_config, (list, tuple)) and len(n_d_config) == 2:
                # It's a range, need to sample
                n_d = trial.suggest_int("n_d", int(n_d_config[0]), int(n_d_config[1]))
            else:
                # Fixed value
                n_d = n_d_config
        else:
            n_d = trial.suggest_int("n_d", default_ranges["n_d"][0], default_ranges["n_d"][1])

        # Apply user-provided hyperparams config if available
        params = {"n_d": n_d, "n_a": n_d}  # n_a always equals n_d

        # Only override n_a if explicitly configured
        n_a_config = self.hyperparams_config.get("n_a")
        if n_a_config is not None and not isinstance(n_a_config, (list, tuple)):
            params["n_a"] = n_a_config

        for param_name in ["n_steps", "gamma", "lambda_sparse"]:
            config_value = self.hyperparams_config.get(param_name)

            if config_value is not None:
                # Check if it's a fixed value (not a list/tuple)
                if not isinstance(config_value, (list, tuple)):
                    # Fixed value - don't tune, use exact value
                    params[param_name] = config_value
                elif len(config_value) == 2 and all(isinstance(x, (int, float)) for x in config_value):
                    # Range [min, max]
                    min_val, max_val = config_value
                    if param_name == "n_steps":
                        params[param_name] = trial.suggest_int(param_name, int(min_val), int(max_val))
                    elif param_name == "lambda_sparse":
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=True)
                    else:
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val)
                else:
                    # Fallback to default config format
                    raise ValueError(f"Invalid config value for {param_name}: {config_value}")
            else:
                # Use default ranges
                if param_name == "n_steps":
                    params[param_name] = trial.suggest_int(param_name, default_ranges[param_name][0], default_ranges[param_name][1])
                elif param_name == "lambda_sparse":
                    params[param_name] = trial.suggest_float(param_name, default_ranges[param_name][0], default_ranges[param_name][1], log=True)
                else:
                    params[param_name] = trial.suggest_float(param_name, default_ranges[param_name][0], default_ranges[param_name][1])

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
        self.model.save_model(str(path.with_suffix("")))

    @classmethod
    def load(cls, path):
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
        path = Path(path)
        # Load metadata
        metadata_path = path.with_suffix(".metadata.json")
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
            task_type = metadata.get("task_type", "binary")
            params = metadata.get("params", {})
        else:
            # Backward compatibility - try to infer from model
            task_type = "binary"
            params = {}

        obj = cls(task_type=task_type)
        if params:
            obj.params.update(params)
        # Initialize the appropriate model class
        if task_type == "binary":
            obj.model = TabNetClassifier()
        else:
            obj.model = TabNetRegressor()
        obj.model.load_model(str(path.with_suffix(".zip")))
        return obj
