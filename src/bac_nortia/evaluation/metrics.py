"""Evaluation metrics for binary classification and continuous regression."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    matthews_corrcoef,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)
from scipy.stats import pearsonr


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    task_type: str = "binary",
) -> dict[str, float]:
    """Compute evaluation metrics.

    Args:
        y_true: Ground truth.
        y_pred: Predictions (class labels or values).
        y_proba: Predicted probability of positive class (binary only).
        task_type: "binary" or "continuous".

    Returns:
        Dict of metric_name → value.
    """
    if task_type == "binary":
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "mcc": matthews_corrcoef(y_true, y_pred),
        }
        if y_proba is not None and len(np.unique(y_true)) > 1:
            metrics["auc_roc"] = roc_auc_score(y_true, y_proba)
        return metrics
    else:
        r, p = pearsonr(y_true, y_pred)
        return {
            "r2": r2_score(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": mean_absolute_error(y_true, y_pred),
            "pearson_r": r,
            "pearson_p": p,
        }
