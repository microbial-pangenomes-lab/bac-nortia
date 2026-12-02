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
    background: np.ndarray | None = None,
    n_background: int = 20,
    nsamples: int | str = "auto",
    seed: int | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return (shap_values, feature_names, X_explained): TreeExplainer for boosting models, else KernelExplainer on explain_columns()."""
    import shap

    tree_models = {"XGBoostModel", "CatBoostModel", "LightGBMModel"}

    if model.name in tree_models:
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X)
    else:
        source = X if background is None else background
        # KernelExplainer runs ~nsamples x n_background model rows per explained row
        if source.shape[0] > n_background:
            rows = np.sort(np.random.default_rng(seed).choice(source.shape[0], n_background, replace=False))
            source = source[rows]
        X = X[:max_samples]

        columns = model.explain_columns()
        if columns is not None:
            X = X[:, columns]
            source = source[:, columns]
            feature_names = [feature_names[i] for i in columns]
            predict_fn = model.predict_for_explain
        else:
            def predict_fn(x):
                proba = model.predict_proba(x)
                if proba is not None:
                    return proba
                return model.predict(x)

        logger.info("KernelExplainer: %d rows explained, %d background rows, nsamples %s",
                    X.shape[0], source.shape[0], nsamples)
        explainer = shap.KernelExplainer(predict_fn, np.asarray(source))
        shap_values = explainer.shap_values(X, nsamples=nsamples)

    # some tree explainers return one array per class
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

    return shap_values, feature_names, X


def get_shap_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Rank features by mean |SHAP| (columns: feature, mean_abs_shap, rank)."""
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
