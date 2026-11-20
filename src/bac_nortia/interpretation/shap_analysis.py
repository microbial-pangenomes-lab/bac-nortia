"""SHAP-based model interpretation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bac_nortia.models.base import BaseModel

logger = logging.getLogger(__name__)


def compute_shap_values(
    model: BaseModel,
    X: np.ndarray,
    feature_names: list[str],
    max_samples: int = 100,
) -> tuple[np.ndarray, list[str]]:
    """Compute SHAP values for the model.

    Uses TreeExplainer for tree-based models (XGBoost, CatBoost, LightGBM)
    and KernelExplainer for others (TabPFN, TabNet, TabICL).

    Args:
        model: Fitted model.
        X: Feature matrix (dense).
        feature_names: Feature names.
        max_samples: Max background samples for KernelExplainer.

    Returns:
        (shap_values, feature_names) where shap_values is (n_samples, n_features).
    """
    import shap

    tree_models = {"XGBoostModel", "CatBoostModel", "LightGBMModel"}

    if model.name in tree_models:
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X)
    else:
        # KernelExplainer for TabPFN, TabNet, TabICL
        background = X
        if X.shape[0] > max_samples:
            idx = np.random.choice(X.shape[0], max_samples, replace=False)
            background = X[idx]

        def predict_fn(x):
            proba = model.predict_proba(x)
            if proba is not None:
                return proba
            return model.predict(x)

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X[:max_samples])

    # Handle multi-class output from some tree models
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

    return shap_values, feature_names


def get_shap_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Rank features by mean |SHAP| value.

    Returns:
        DataFrame with columns: feature, mean_abs_shap, rank.
    """
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    })
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list[str],
    path: str | Path,
    top_n: int = 20,
) -> None:
    """Save a SHAP beeswarm summary plot."""
    import shap

    fig, ax = plt.subplots(figsize=(10, 8))

    # Use top_n features
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs)[-top_n:][::-1]

    shap.summary_plot(
        shap_values[:, top_idx],
        X[:, top_idx],
        feature_names=[feature_names[i] for i in top_idx],
        show=False,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
