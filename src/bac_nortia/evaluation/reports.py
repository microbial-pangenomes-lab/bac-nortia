"""Reporting utilities: save predictions, confusion matrix, metrics summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    sample_names: list[str],
    path: str | Path,
) -> None:
    """Save predictions to TSV."""
    df = pd.DataFrame({
        "sample": sample_names,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    if y_proba is not None:
        df["y_proba"] = y_proba
    df.to_csv(path, sep="\t", index=False)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: str | Path,
) -> None:
    """Save confusion matrix as PNG."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_metrics_summary(
    metrics: dict[str, dict[str, float]],
    path: str | Path,
) -> None:
    """Save consolidated metrics across splits.

    Args:
        metrics: {split_name: {metric: value, ...}, ...}
        path: Output TSV path.
    """
    rows = []
    for split_name, metric_dict in metrics.items():
        for metric_name, value in metric_dict.items():
            rows.append({"split": split_name, "metric": metric_name, "value": value})
    df = pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False)
