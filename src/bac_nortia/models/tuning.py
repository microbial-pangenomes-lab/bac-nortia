"""Optuna-based hyperparameter tuning with cross-validation."""

from __future__ import annotations

import logging
import torch
import gc
import numpy as np
import optuna
from sklearn.metrics import f1_score, matthews_corrcoef, mean_squared_error, roc_auc_score

from bac_nortia.models.base import BaseModel
from bac_nortia.models.registry import get_model
from bac_nortia.preprocessing.splitting import cv_scheme_and_splits

logger = logging.getLogger(__name__)

TUNING_METRICS = ("mcc", "auc", "f1")
# output spread below this = constant model
CONSTANT_RANGE = 1e-6


def _free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _binary_score(metric: str, y_true: np.ndarray, preds: np.ndarray, proba: np.ndarray) -> float | None:
    """Binary fold score; None if AUC is undefined."""
    if metric == "mcc":
        return matthews_corrcoef(y_true, preds)
    if metric == "auc":
        if len(np.unique(y_true)) < 2:
            return None
        return roc_auc_score(y_true, proba)
    return f1_score(y_true, preds, zero_division=0)


def _is_constant(trial: optuna.trial.FrozenTrial) -> bool:
    return bool(trial.user_attrs.get("constant", False))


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
    metric: str = "mcc",
    **model_kwargs,
) -> tuple[BaseModel, optuna.Study]:
    """Optuna CV tuning, skipping constant trials; returns (model, study)."""
    metric = str(metric).lower()
    if metric not in TUNING_METRICS:
        raise ValueError(f"Unknown tuning metric '{metric}'. Available: {list(TUNING_METRICS)}")
    binary = task_type == "binary"
    cv_scheme, folds = cv_scheme_and_splits(y_train, cv_folds, groups=groups, stratify=stratify and binary,
                                            seed=seed, binary=binary)

    model_hyperparams = hyperparams_config.get(model_name) if hyperparams_config else None

    def new_model():
        return get_model(model_name, task_type=task_type, seed=seed, hyperparams_config=model_hyperparams,
                         **model_kwargs)

    # size ranges to the smallest fold
    smallest = min((train_idx for train_idx, _ in folds), key=len)
    space = new_model()
    space.set_tuning_data(len(smallest), y_train[smallest])

    def objective(trial):
        params = space.get_optuna_params(trial)

        scores = []
        constant = False
        for train_idx, val_idx in folds:
            X_tr, X_vl = X_train[train_idx], X_train[val_idx]
            y_tr, y_vl = y_train[train_idx], y_train[val_idx]

            model_cv = new_model()
            model_cv.set_params(**params)
            model_cv.fit(X_tr, y_tr, X_vl, y_vl)

            preds = np.asarray(model_cv.predict(X_vl))
            if binary:
                proba = model_cv.predict_proba(X_vl)
                proba = preds if proba is None else np.asarray(proba)
                score = _binary_score(metric, y_vl, preds, proba)
                if score is not None:
                    scores.append(score)
                outputs = proba
            else:
                scores.append(-mean_squared_error(y_vl, preds))
                outputs = preds
            constant |= bool(np.ptp(outputs.astype(float)) < CONSTANT_RANGE)

            del model_cv
            _free_memory()

        trial.set_user_attr("constant", constant)
        # no fold had both classes
        return float(np.mean(scores)) if scores else 0.5

    def log_trial(study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            usable = [t.value for t in study.trials
                      if t.state == optuna.trial.TrialState.COMPLETE and not _is_constant(t)]
            best = max(usable) if usable else study.best_value
            logger.info("Trial %d/%d: %.4f%s (best %.4f, %.1fs)", trial.number + 1, n_trials, trial.value,
                        " (constant)" if _is_constant(trial) else "", best, trial.duration.total_seconds())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # higher is better for every metric
    # Seed the sampler too, or runs with the same --random-seed pick different params.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.set_user_attr("cv_scheme", cv_scheme)
    study.optimize(objective, n_trials=n_trials, callbacks=[log_trial])

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    usable = [t for t in completed if not _is_constant(t)]
    n_constant = len(completed) - len(usable)
    all_constant = not usable
    if all_constant:
        best = max(completed, key=lambda t: t.value)
        logger.warning("All %d tuning trials gave a constant model, so the final model may predict a single "
                       "value. The CV training folds likely have too few samples for the search space or "
                       "the regularisation is too strong; try --model-params or more trials.", len(completed))
    else:
        best = max(usable, key=lambda t: t.value)
        if n_constant:
            logger.info("%d of %d tuning trials gave a constant model and were not considered",
                        n_constant, len(completed))

    # replay to include fixed and capped params
    best_params = space.get_optuna_params(optuna.trial.FixedTrial(best.params))
    study.set_user_attr("all_constant", all_constant)
    study.set_user_attr("best_trial_number", best.number)
    study.set_user_attr("best_params", best_params)
    logger.info("Best trial: %.4f, params: %s", best.value, best_params)

    # unfitted: the caller fits it with the validation split for early stopping
    best_model = new_model()
    best_model.set_params(**best_params)

    return best_model, study
