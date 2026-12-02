"""Decision threshold selection for binary classification."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics import matthews_corrcoef

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5


def select_threshold(
    y_val: np.ndarray,
    proba_val: np.ndarray | None,
    strategy: str = "val_mcc",
    fixed: float = DEFAULT_THRESHOLD,
) -> float:
    """Pick the decision threshold on validation ("val_mcc") or return `fixed`, which is also every fallback."""
    fixed = float(fixed)

    if strategy == "fixed":
        return fixed
    if strategy != "val_mcc":
        raise ValueError(f"Unknown threshold strategy '{strategy}'. Use 'val_mcc' or 'fixed'.")

    if proba_val is None:
        logger.info("No probabilities available; keeping threshold %.4f", fixed)
        return fixed

    y_val = np.asarray(y_val)
    proba_val = np.asarray(proba_val, dtype=np.float64)

    if len(y_val) == 0:
        logger.info("Empty validation split; keeping threshold %.4f", fixed)
        return fixed
    if len(np.unique(y_val)) < 2:
        logger.warning(
            "Validation split holds a single class; keeping threshold %.4f", fixed,
        )
        return fixed

    # Midpoints of gaps between observed probabilities are the most robust candidates.
    observed = np.unique(proba_val)
    candidates = np.concatenate([
        [fixed], (observed[:-1] + observed[1:]) / 2.0,
    ]) if len(observed) > 1 else np.array([fixed])

    scores = [matthews_corrcoef(y_val, (proba_val >= t).astype(int)) for t in candidates]
    best = int(np.argmax(scores))
    threshold = float(candidates[best])

    logger.info(
        "Decision threshold tuned on validation: %.4f (val MCC %.4f, %.4f at %.2f)",
        threshold, scores[best], scores[0], fixed,
    )
    return threshold
