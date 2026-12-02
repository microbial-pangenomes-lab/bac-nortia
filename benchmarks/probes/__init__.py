"""Probe registry: each probe is a generator yielding Finding / Measure objects for one tier."""

from __future__ import annotations

PROBES: dict[str, dict] = {}


def probe(pid: str, group: str, tiers=("smoke", "10k"), title: str = ""):
    def deco(fn):
        PROBES[pid] = {"fn": fn, "group": group, "tiers": tuple(tiers), "title": title or fn.__doc__ or pid}
        return fn
    return deco


def load_all():
    from probes import logic_corr, logic_io, logic_model, logic_shap, logic_split, perf  # noqa: F401
    return PROBES
