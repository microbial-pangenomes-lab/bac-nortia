"""Helpers shared by probes."""

from __future__ import annotations

import functools
import re

import numpy as np
import pandas as pd

from common import BASE_MODEL, Finding, Run
from reference import af_keep, read_panfeed

TREE_MODELS = ("xgboost", "lightgbm", "catboost")


def base(ctx, seed: int = 1, **kw) -> Run:
    """The shared baseline: the default model (BASE_MODEL), real phenotype, MLST clusters, no SHAP."""
    return ctx.train(f"base_s{seed}", seed=seed, **kw)


def crash(probe: str, check: str, run: Run, ctx, what: str, status: str = "BUG") -> Finding:
    return Finding(probe, check, status, f"{what} fails (rc={run.rc}{', timeout' if run.timed_out else ''})",
                   {"tail": run.tail[-1500:], "out": str(run.out)}, run.repro, ctx.tier)


def proba(run: Run, split: str = "test") -> pd.Series:
    df = run.preds(split)
    return pd.Series(df["y_proba"].values, index=df["sample"].astype(str))


def max_diff(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """(max |a-b| on shared samples, number of samples not shared)."""
    common = a.index.intersection(b.index)
    unshared = len(a.index.symmetric_difference(b.index))
    if len(common) == 0:
        return float("inf"), unshared
    return float(np.nanmax(np.abs(a[common].values - b[common].values))), unshared


def common_samples(run: Run) -> int | None:
    m = re.search(r"Common samples across all inputs: (\d+)", run.log)
    return int(m.group(1)) if m else None


def split_samples(run: Run) -> dict:
    return {s: list(run.preds(s)["sample"].astype(str)) for s in ("train", "val", "test")
            if (run.out / f"predictions_{s}.tsv").exists()}


def cv_best(run: Run) -> float | None:
    m = re.search(r"Best trial: ([-\d.]+)", run.log)
    return float(m.group(1)) if m else None


@functools.lru_cache(maxsize=4)
def tier_matrix(path: str):
    return read_panfeed(path)


@functools.lru_cache(maxsize=4)
def small_data(variant: str, phenotype: str, col: str, n_features: int = 3000, seed: int = 0):
    """Real labels + up to n_features common patterns, split 75/25: (Xtr, ytr, Xte, yte, names)."""
    names, samples, M = tier_matrix(variant)
    ph = pd.read_csv(phenotype, sep="\t", dtype={0: str})
    ph = ph.set_index(ph.columns[0])[col].dropna()
    idx = {s: i for i, s in enumerate(samples)}
    keep_s = [s for s in ph.index.astype(str) if s in idx]
    cols = [idx[s] for s in keep_s]
    af = M[:, cols].mean(axis=1)
    feats = np.flatnonzero(af_keep(M[:, cols], 0.05, 0.95))[:n_features]
    X = M[feats][:, cols].T.astype(np.float32)
    y = ph.loc[keep_s].values.astype(int) if set(ph.unique()) <= {0, 1} else ph.loc[keep_s].values.astype(float)
    order = np.random.default_rng(seed).permutation(len(y))
    cut = int(0.75 * len(y))
    tr, te = order[:cut], order[cut:]
    return X[tr], y[tr], X[te], y[te], [names[i] for i in feats]


class RecTrial:
    """Optuna trial stand-in: records the search space and returns lo/mid/hi values (or overrides)."""

    def __init__(self, pick: str = "mid", override: dict | None = None):
        self.pick, self.override, self.space = pick, override or {}, {}

    def _v(self, name, lo, hi, is_int, log=False):
        self.space[name] = (lo, hi, "int" if is_int else "float", log)
        if name in self.override:
            return self.override[name]
        if self.pick == "lo":
            return lo
        if self.pick == "hi":
            return hi
        v = float(np.sqrt(lo * hi)) if log and lo > 0 else (lo + hi) / 2
        return int(round(v)) if is_int else v

    def suggest_int(self, name, low, high, step=1, log=False):
        return self._v(name, low, high, True, log)

    def suggest_float(self, name, low, high, step=None, log=False):
        return self._v(name, low, high, False, log)

    def suggest_categorical(self, name, choices):
        self.space[name] = (choices, None, "cat", False)
        return self.override.get(name, choices[len(choices) // 2])


def get_model(name, **kw):
    from bac_nortia.models.registry import get_model as gm
    return gm(name, **kw)


def load_model(name: str, out):
    from bac_nortia.models.registry import MODEL_REGISTRY, _register
    if not MODEL_REGISTRY:
        _register()
    return MODEL_REGISTRY[name].load(out / "model")


def model_available(name: str) -> bool:
    try:
        get_model(name, task_type="binary", seed=1)
        return True
    except Exception:
        return False
