"""Optuna-based hyperparameter tuning with cross-validation."""

from __future__ import annotations

import logging
import torch
import gc
import numpy as np
import optuna
from sklearn.metrics import f1_score, mean_squared_error

from bac_nortia.models.base import BaseModel
from bac_nortia.models.registry import get_model
from bac_nortia.preprocessing.splitting import cv_scheme_and_splits

logger = logging.getLogger(__name__)


def _free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tune_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str = "binary",
    n_trials: int = 50,
    cv_folds: int = 5,
    seed: int | None = None,
    hyperparams_config: dict | None = None,
    groups: np.ndarray | None = None,
    stratify: bool = True,
    **model_kwargs,
) -> tuple[BaseModel, optuna.Study]:
    """Optuna CV tuning (folds also serve as early-stopping sets); returns an unfitted best-param model and the study."""
    binary = task_type == "binary"
    cv_scheme, folds = cv_scheme_and_splits(y_train, cv_folds, groups=groups, stratify=stratify and binary,
                                            seed=seed, binary=binary)

    model_hyperparams = hyperparams_config.get(model_name) if hyperparams_config else None

    def objective(trial):
        model = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
        params = model.get_optuna_params(trial)
        model.set_params(**params)

        scores = []
        for train_idx, val_idx in folds:
            X_tr, X_vl = X_train[train_idx], X_train[val_idx]
            y_tr, y_vl = y_train[train_idx], y_train[val_idx]

            model_cv = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
            model_cv.set_params(**params)
            model_cv.fit(X_tr, y_tr, X_vl, y_vl)

            preds = model_cv.predict(X_vl)
            if binary:
                scores.append(f1_score(y_vl, preds))
            else:
                scores.append(-mean_squared_error(y_vl, preds))

            del model_cv
            _free_memory()

        return float(np.mean(scores))

    def log_trial(study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            logger.info("Trial %d/%d: %.4f (best %.4f, %.1fs)", trial.number + 1, n_trials,
                        trial.value, study.best_value, trial.duration.total_seconds())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Score is F1 or -MSE: higher is better for both.
    # Seed the sampler too, or runs with the same --random-seed pick different params.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.set_user_attr("cv_scheme", cv_scheme)
    study.optimize(objective, n_trials=n_trials, callbacks=[log_trial])

    logger.info("Best trial: %.4f, params: %s", study.best_trial.value, study.best_trial.params)

    # unfitted: the caller fits it with the validation split for early stopping
    best_model = get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams, **model_kwargs)
    best_model.set_params(**study.best_trial.params)

    return best_model, study
