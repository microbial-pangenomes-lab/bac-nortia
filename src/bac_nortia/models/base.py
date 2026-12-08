"""Base model ABC for all model wrappers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all bac-nortia model wrappers."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, hyperparams_config: dict | None = None):
        """task_type is "binary" or "continuous"; hyperparams_config maps names to fixed values or [min, max] Optuna ranges."""
        self.task_type = task_type
        self.seed = seed
        self.hyperparams_config = hyperparams_config or {}
        # device used by fit ("cpu", "cuda" or "gpu")
        self.device_used: str | None = None
        # default ranges capped by set_tuning_data
        self._range_caps: dict[str, tuple] = {}

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        """Train the model."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class predictions (classification) or values (regression)."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray | None:
        """Return probability of positive class. None if regression."""

    @abstractmethod
    def get_optuna_params(self, trial) -> dict:
        """Return Optuna-suggested hyperparameters for a trial."""

    @abstractmethod
    def set_params(self, **params) -> None:
        """Set model hyperparameters."""

    def _apply_fixed_params(self) -> None:
        """Copy fixed (non-range) hyperparams_config values into self.params."""
        for key, value in self.hyperparams_config.items():
            if not isinstance(value, (list, tuple)):
                self.params[key] = value

    def set_tuning_data(self, n_rows: int, y: np.ndarray) -> None:
        """Fit the search space to the smallest CV fold; no-op by default."""

    def _tuned_low(self, name: str, default: float) -> float:
        """Lowest value tuning can give a param."""
        value = self.hyperparams_config.get(name)
        if value is None:
            return default
        return value[0] if isinstance(value, (list, tuple)) else value

    def _cap_range(self, name: str, default_range: tuple, cap: int, n_rows: int) -> None:
        """Cap a default range; user values are kept (warns if above cap)."""
        value = self.hyperparams_config.get(name)
        if value is not None:
            high = value[-1] if isinstance(value, (list, tuple)) else value
            if isinstance(high, (int, float)) and high > cap:
                logger.warning("%s: %s=%s is above %d for %d-row CV training folds; trees may not split "
                               "and the model may be constant", self.name, name, value, cap, n_rows)
            return
        low, high = default_range
        if cap >= high:
            return
        self._range_caps[name] = (low, max(low, cap))
        if cap <= low:
            logger.info("%s: %s fixed at %s for %d-row CV training folds", self.name, name, low, n_rows)
        else:
            logger.info("%s: %s search range capped to %s-%s for %d-row CV training folds",
                        self.name, name, low, cap, n_rows)

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save model to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseModel":
        """Load model from disk."""

    def explain_columns(self) -> np.ndarray | None:
        """Columns the fitted model uses, if it selects a subset; None means all."""
        return None

    def predict_for_explain(self, X_selected: np.ndarray) -> np.ndarray:
        """Probability (binary) or value (continuous) for rows that hold only explain_columns()."""
        raise NotImplementedError

    @property
    def supports_sparse(self) -> bool:
        """Whether the model supports sparse input natively."""
        return False

    @property
    def name(self) -> str:
        return self.__class__.__name__
