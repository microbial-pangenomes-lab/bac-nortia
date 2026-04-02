"""Base model ABC for all model wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseModel(ABC):
    """Abstract base class for all bac-nortia model wrappers."""

    def __init__(self, task_type: str = "binary", seed: int | None = None, hyperparams_config: dict | None = None):
        """Initialize model base.

        Args:
            task_type: "binary" or "continuous" (regression).
            seed: Random seed for reproducibility.
            hyperparams_config: Optional dict with custom hyperparameter ranges or fixed values.
                           Can contain fixed values (exact values to use) or ranges [min, max] for Optuna.
        """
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

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save model to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseModel":
        """Load model from disk."""

    @property
    def supports_sparse(self) -> bool:
        """Whether the model supports sparse input natively."""
        return False

    @property
    def name(self) -> str:
        return self.__class__.__name__
