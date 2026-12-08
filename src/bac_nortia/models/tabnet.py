"""TabNet model wrapper."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse
import torch
from scipy.sparse import issparse

from bac_nortia.models.base import BaseModel


class _IdentityGroups:
    """Stands in for TabNet's features x features identity group matrix."""

    def __init__(self, n: int):
        self.shape = torch.Size([n, n])
        self.device = torch.device("cpu")

    def to(self, *args, **kwargs):
        return self

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # M @ I == M; any other torch call fails loudly
        if func is torch.matmul and len(args) == 2 and isinstance(args[1], cls) and not kwargs:
            return args[0]
        return NotImplemented


def _patch_tabnet():
    """Skip pytorch-tabnet's dense features x features matrices (quadratic memory)."""
    import pytorch_tabnet.abstract_model as abstract_model

    if getattr(abstract_model, "_bac_nortia_patched", False):
        return
    # abstract_model holds its own references, so patch there, not in utils
    create_group_matrix = abstract_model.create_group_matrix
    create_explain_matrix = abstract_model.create_explain_matrix

    def group_matrix(list_groups, input_dim):
        if not list_groups:
            return _IdentityGroups(input_dim)
        return create_group_matrix(list_groups, input_dim)

    def explain_matrix(input_dim, cat_emb_dim, cat_idxs, post_embed_dim):
        if not cat_idxs and post_embed_dim == input_dim:
            return scipy.sparse.identity(input_dim, format="csc")
        return create_explain_matrix(input_dim, cat_emb_dim, cat_idxs, post_embed_dim)

    abstract_model.create_group_matrix = group_matrix
    abstract_model.create_explain_matrix = explain_matrix
    abstract_model._bac_nortia_patched = True


class TabNetModel(BaseModel):
    max_epochs = 100
    patience = 15

    def __init__(self, task_type: str = "binary", seed: int | None = None, hyperparams_config: dict | None = None, **kwargs):
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)

        self.use_gpu = kwargs.pop("use_gpu", False)

        # TabNet takes neither n_jobs nor early_stopping_rounds (it stops after `patience` epochs)
        kwargs = {k: v for k, v in kwargs.items() if k not in ("n_jobs", "early_stopping_rounds")}
        # the identity group matrix stand-in can't be indexed by the categorical embedder
        if kwargs.get("cat_idxs") or kwargs.get("cat_dims"):
            raise ValueError("TabNet: categorical features (cat_idxs/cat_dims) are not supported")

        self.params = {
            "n_d": 8,
            "n_a": 8,
            "n_steps": 3,
            "gamma": 1.3,
            "lambda_sparse": 1e-3,
            "verbose": 0,
        }
        if seed is not None:
            self.params["seed"] = seed
        self.params.update(kwargs)
        self._apply_fixed_params()
        self.model = None

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense(), dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

        _patch_tabnet()
        X_train = self._to_dense(X_train)
        y_train = np.asarray(y_train)

        params = dict(self.params)
        
        if self.use_gpu and torch.cuda.is_available():
            params["device_name"] = "cuda"
        else:
            params["device_name"] = "cpu"

        if self.task_type == "binary":
            self.model = TabNetClassifier(**params)
        else:
            self.model = TabNetRegressor(**params)
            y_train = y_train.reshape(-1, 1).astype(np.float32)

        fit_kwargs = {
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "batch_size": min(128, len(y_train)),
            "virtual_batch_size": min(64, len(y_train)),
            # importances come from SHAP; this pass is dense samples x features per step
            "compute_importance": False,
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
        self.device_used = params["device_name"]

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
        default_ranges = {
            "n_d": (4, 64),
            "n_a": None,  # tied to n_d
            "n_steps": (3, 10),
            "gamma": (1.0, 2.0),
            "lambda_sparse": (1e-6, 1e-1),
        }

        n_d_config = self.hyperparams_config.get("n_d")
        if n_d_config is not None:
            if isinstance(n_d_config, (list, tuple)) and len(n_d_config) == 2:
                n_d = trial.suggest_int("n_d", int(n_d_config[0]), int(n_d_config[1]))
            else:
                n_d = n_d_config
        else:
            n_d = trial.suggest_int("n_d", default_ranges["n_d"][0], default_ranges["n_d"][1])

        params = {"n_d": n_d, "n_a": n_d}

        # n_a follows n_d unless fixed in config
        n_a_config = self.hyperparams_config.get("n_a")
        if n_a_config is not None and not isinstance(n_a_config, (list, tuple)):
            params["n_a"] = n_a_config

        for param_name in ["n_steps", "gamma", "lambda_sparse"]:
            config_value = self.hyperparams_config.get(param_name)

            if config_value is not None:
                if not isinstance(config_value, (list, tuple)):
                    # fixed value: not tuned
                    params[param_name] = config_value
                elif len(config_value) == 2 and all(isinstance(x, (int, float)) for x in config_value):
                    min_val, max_val = config_value
                    if param_name == "n_steps":
                        params[param_name] = trial.suggest_int(param_name, int(min_val), int(max_val))
                    elif param_name == "lambda_sparse":
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=True)
                    else:
                        params[param_name] = trial.suggest_float(param_name, min_val, max_val)
                else:
                    raise ValueError(f"Invalid config value for {param_name}: {config_value}")
            else:
                if param_name == "n_steps":
                    params[param_name] = trial.suggest_int(param_name, default_ranges[param_name][0], default_ranges[param_name][1])
                elif param_name == "lambda_sparse":
                    params[param_name] = trial.suggest_float(param_name, default_ranges[param_name][0], default_ranges[param_name][1], log=True)
                else:
                    params[param_name] = trial.suggest_float(param_name, default_ranges[param_name][0], default_ranges[param_name][1])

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
        self.model.save_model(str(path.with_suffix("")))

    @classmethod
    def load(cls, path):
        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

        _patch_tabnet()  # load_model rebuilds the network too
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
        if task_type == "binary":
            obj.model = TabNetClassifier()
        else:
            obj.model = TabNetRegressor()
        obj.model.load_model(str(path.with_suffix(".zip")))
        return obj
