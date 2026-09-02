"""Optuna-based hyperparameter tuning with cross-validation."""

from __future__ import annotations

import logging
import torch
import gc
import numpy as np
import optuna
from sklearn.metrics import f1_score, make_scorer, mean_squared_error
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score

from bac_nortia.models.base import BaseModel
from bac_nortia.models.registry import get_model

logger = logging.getLogger(__name__)


def tune_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str = "binary",
    n_trials: int = 50,
    cv_folds: int = 5,
    seed: int | None = None,
    hyperparams_config: dict | None = None,
    **model_kwargs,
) -> tuple[BaseModel, optuna.Study]:
    """Tune hyperparameters with Optuna cross-validation.

    Args:
        model_name: Name from model registry.
        X_train: Training features.
        y_train: Training targets.
        task_type: "binary" or "continuous".
        n_trials: Number of Optuna trials.
        cv_folds: Number of CV folds.
        seed: Random seed.
        hyperparams_config: Optional dict with custom hyperparameter ranges or fixed values.
                           Can contain fixed values (exact values to use) or ranges [min, max] for Optuna.

    Returns:
        (best_model, study) — fitted model with best params and the Optuna study.
    """
    if task_type == "binary":
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        scoring = make_scorer(f1_score)
        direction = "maximize"
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        scoring = make_scorer(mean_squared_error, greater_is_better=False)
        direction = "minimize"

    # Extract model-specific hyperparams configuration
    model_hyperparams = hyperparams_config.get(model_name) if hyperparams_config else None

    def objective(trial):
        model = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
        params = model.get_optuna_params(trial)
        model.set_params(**params)

        # For models that need fit/predict (not sklearn-compatible), do manual CV
        scores = []
        for train_idx, val_idx in cv.split(X_train, y_train if task_type == "binary" else None):
            X_tr, X_vl = X_train[train_idx], X_train[val_idx]
            y_tr, y_vl = y_train[train_idx], y_train[val_idx]

            model_cv = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
            model_cv.set_params(**params)
            model_cv.fit(X_tr, y_tr, X_vl, y_vl)

            if task_type == "binary":
                preds = model_cv.predict(X_vl)
                scores.append(f1_score(y_vl, preds))
            else:
                preds = model_cv.predict(X_vl)
                scores.append(-mean_squared_error(y_vl, preds))
            
            del model_cv
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        try:
            del model_cv
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except: pass

        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Seed the sampler too, not just the CV splitter and the model: without it
    # two runs at the same --random-seed pick different hyperparameters.
    study = optuna.create_study(
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)

    logger.info(f"Best trial: {study.best_trial.value:.4f} with params: {study.best_trial.params}")

    # Refit with best params on full training set
    best_model = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
    best_model.set_params(**study.best_trial.params)
    best_model.fit(X_train, y_train)

    return best_model, study
