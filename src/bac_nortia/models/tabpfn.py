"""TabPFN v3.5 wrapper (binary and continuous) on the top-MI features."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
import torch
import numpy as np
from scipy.sparse import issparse
from bac_nortia.models.base import BaseModel
from bac_nortia.models.feature_selection import select_top

logger = logging.getLogger(__name__)

# TabPFN v3.5 limit for training samples on the CPU
CPU_SAMPLE_LIMIT = 5000

DEFAULT_RANGES = {
    "max_features": (50, 200),
    "N_ensemble_configurations": [4, 8, 16, 32],
}


def select_device(use_gpu):
    """"cuda" if requested and usable, else "cpu"."""
    if use_gpu and torch.cuda.is_available():
        try:
            torch.zeros(1).cuda()
            return "cuda"
        except Exception as e:
            logger.warning(f"GPU test failed ({e}). Falling back to CPU for TabPFN.")
    return "cpu"


def check_cpu_samples(n_samples, device, use_gpu):
    """Stop if TabPFN would run on the CPU with too many training samples."""
    if device == "cpu" and n_samples > CPU_SAMPLE_LIMIT:
        reason = "no usable GPU was found" if use_gpu else "--no-use-gpu was given"
        raise RuntimeError(
            f"TabPFN needs a GPU for more than {CPU_SAMPLE_LIMIT} training samples "
            f"({n_samples} here), but {reason}; run on a GPU node with --use-gpu")


def _inference_precision(value):
    """float32 by default; "auto" keeps the library default."""
    if value is None:
        return torch.float32
    if isinstance(value, str) and isinstance(getattr(torch, value, None), torch.dtype):
        return getattr(torch, value)
    return value


def _v3_5(cls, **kwargs):
    """A TabPFN estimator with the v3.5 weights (tabpfn >= 9)."""
    try:
        from tabpfn.constants import ModelVersion
        version = ModelVersion.V3_5
    except (ImportError, AttributeError):
        import tabpfn
        raise ImportError(f"TabPFN v3.5 needs tabpfn>=9.0.0, found {getattr(tabpfn, '__version__', 'an older version')}; "
                          "run: pip install -U 'tabpfn>=9.0.0'") from None
    return cls.create_default_for_version(version, **kwargs)


class TabPFNModel(BaseModel):
    """TabPFN v3.5 on the max_features top-MI columns (TabPFN's feature limit)."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, max_features: int = 100,
                 hyperparams_config: dict | None = None, discrete_features: bool = True, **kwargs):
        if task_type not in ("binary", "continuous"):
            raise ValueError(f"TabPFN supports 'binary' and 'continuous' tasks, not '{task_type}'")
        super().__init__(task_type=task_type, seed=seed, hyperparams_config=hyperparams_config)
        # n_jobs is used only by the feature selection
        self.use_gpu = kwargs.pop("use_gpu", False)
        n_jobs = kwargs.pop("n_jobs", None)
        self.n_jobs = None if n_jobs in (None, 0) else int(n_jobs)
        self.max_features = max_features
        # config key N_ensemble_configurations is TabPFN's n_estimators
        self.n_estimators = int(self._fixed("N_ensemble_configurations", 8))
        self.discrete_features = discrete_features
        self.selected_features: np.ndarray | None = None
        self.selection_scores: np.ndarray | None = None
        self.model = None

    def _fixed(self, name, default):
        """The config value when fixed (not a range or list), else default."""
        value = self.hyperparams_config.get(name)
        if value is None or isinstance(value, (list, tuple)):
            return default
        return value

    def _to_dense(self, X):
        if issparse(X):
            return np.asarray(X.todense())
        return np.asarray(X)

    def _select_features(self, X, y):
        """Select top features by mutual information."""
        X = self._to_dense(X)
        self.selected_features, self.selection_scores = select_top(
            X, y, self.max_features, task_type=self.task_type,
            discrete=self.discrete_features, seed=self.seed, n_jobs=self.n_jobs)
        return X[:, self.selected_features]

    def _columns(self, X):
        # select before densifying: X can be wide and sparse
        if self.selected_features is not None:
            X = X[:, self.selected_features]
        return self._to_dense(X)

    def explain_columns(self) -> np.ndarray | None:
        return self.selected_features

    def predict_for_explain(self, X_selected):
        X_selected = np.asarray(X_selected)
        if self.task_type == "binary":
            return self.model.predict_proba(X_selected)[:, 1]
        return self.model.predict(X_selected)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        y_train = np.asarray(y_train)
        X_train = self._select_features(X_train, y_train)
        if self.task_type == "binary":
            cls, y_train = TabPFNClassifier, y_train.astype(int)
        else:
            cls, y_train = TabPFNRegressor, y_train.astype(float)

        device = select_device(self.use_gpu)
        check_cpu_samples(X_train.shape[0], device, self.use_gpu)

        logger.info("TabPFN v3.5 %s on %s: %d samples x %d features, %d estimators", cls.__name__,
                    device, X_train.shape[0], X_train.shape[1], self.n_estimators)
        kwargs = {"device": device, "n_estimators": self.n_estimators, "random_state": self.seed}
        precision = _inference_precision(self.hyperparams_config.get("inference_precision"))
        if precision != "auto":
            # float32: GPU matches CPU
            kwargs["inference_precision"] = precision
        self.model = _v3_5(cls, **kwargs)
        self.model.fit(X_train, y_train)
        self.device_used = device

    def predict(self, X):
        return self.model.predict(self._columns(X))

    def predict_proba(self, X):
        if self.task_type != "binary":
            return None
        return self.model.predict_proba(self._columns(X))[:, 1]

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

        ne = self.hyperparams_config.get("N_ensemble_configurations")
        if isinstance(ne, (list, tuple)):
            params["N_ensemble_configurations"] = trial.suggest_categorical(
                "N_ensemble_configurations", [int(v) for v in ne])
        elif ne is not None:
            params["N_ensemble_configurations"] = int(ne)
        else:
            params["N_ensemble_configurations"] = trial.suggest_categorical(
                "N_ensemble_configurations", DEFAULT_RANGES["N_ensemble_configurations"])
        return params

    def set_params(self, **params):
        """Apply tuned values; values fixed in hyperparams_config are kept."""
        if "max_features" in params and self._fixed("max_features", None) is None:
            self.max_features = int(params["max_features"])
        if "N_ensemble_configurations" in params and self._fixed("N_ensemble_configurations", None) is None:
            self.n_estimators = int(params["N_ensemble_configurations"])

    def save(self, path):
        path = Path(path)
        # fitted state without the ~900 MB weights, which load from the TabPFN cache
        self.model.save_fit_state(path.with_suffix(".tabpfn_fit"))
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump({
                "task_type": self.task_type,
                "device": self.device_used,
                "selected_features": self.selected_features,
                "selection_scores": self.selection_scores,
                "discrete_features": self.discrete_features,
                "max_features": self.max_features,
                "n_estimators": self.n_estimators,
            }, f)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
        # older models: binary, pickled whole, maybe without selection scores
        obj = cls(task_type=data.get("task_type", "binary"), max_features=data["max_features"],
                  discrete_features=data.get("discrete_features", False))
        obj.n_estimators = data.get("n_estimators", obj.n_estimators)
        obj.selected_features = data["selected_features"]
        obj.selection_scores = data.get("selection_scores")
        if "model" in data:
            obj.model = data["model"]
        else:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
            estimator = TabPFNClassifier if obj.task_type == "binary" else TabPFNRegressor
            # the training device when available, so predictions match the training run
            device = "cuda" if data.get("device") == "cuda" and torch.cuda.is_available() else "cpu"
            obj.model = estimator.load_from_fit_state(path.with_suffix(".tabpfn_fit"), device=device)
            obj.device_used = device
        return obj
