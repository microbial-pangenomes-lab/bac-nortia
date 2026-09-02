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
    """Choose the probability cut-off separating the two classes.

    A model trained on an imbalanced target is well calibrated when it puts the
    positives well below 0.5, so a fixed cut-off can predict a single class even
    with perfect ranking. The cut-off is picked on the validation split, never on
    test.

    Args:
        y_val: Validation labels.
        proba_val: Validation probabilities of the positive class.
        strategy: "val_mcc" to maximise MCC on validation, "fixed" to keep `fixed`.
        fixed: Cut-off used by the "fixed" strategy and by every fallback.

    Returns:
        The threshold to apply to predicted probabilities.
    """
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

    # Midpoints between consecutive observed probabilities: any cut-off inside a
    # gap gives the same predictions, and the midpoint is the most robust of them.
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
