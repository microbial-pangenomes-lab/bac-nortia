"""Base model ABC for all model wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseModel(ABC):
    """Abstract base class for all bac-nortia model wrappers."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, hyperparams_config: dict | None = None):
        """task_type is "binary" or "continuous"; hyperparams_config maps names to fixed values or [min, max] Optuna ranges."""
        self.task_type = task_type
        self.seed = seed
        self.hyperparams_config = hyperparams_config or {}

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
