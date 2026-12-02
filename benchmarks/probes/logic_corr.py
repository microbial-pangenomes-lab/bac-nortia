"""L10: correlation filter vs brute-force oracle, chunk-size invariance, GPU vs CPU, end-to-end kept set."""

from __future__ import annotations

import time

import numpy as np

from common import Finding, Measure
from probes import probe
from probes._util import base, split_samples, tier_matrix
from reference import af_keep, greedy_corr

T = 0.95
NEAR = 1e-6


def _fit(X, names, chunk, gpu=False):
    from bac_nortia.preprocessing.correlation import fit_correlation_filter
    t0 = time.perf_counter()
    f = fit_correlation_filter(X, names, threshold=T, chunk_size=chunk, use_gpu=gpu)
    return f, time.perf_counter() - t0


def _judge(kept_got, kept_exp, margin):
    """Disagreements, excusing features whose oracle margin is within NEAR of the threshold."""
    diff = np.setxor1d(kept_got, kept_exp)
    hard = [int(j) for j in diff if abs(margin[j] - T) > NEAR]
    return len(diff), hard


@probe("L10", "corr", tiers=("smoke", "10k", "100k"))
def correlation_filter(ctx):
    """Package filter == greedy oracle on slices; chunking must not matter; GPU == CPU; pipeline fits on train only."""
    names, samples, M = tier_matrix(str(ctx.variant))
    keep = np.flatnonzero(af_keep(M, 0.01, 0.99))
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(samples), int(0.7 * len(samples)), replace=False))
    width = min(len(keep), 4000)
    starts = sorted({0, max(0, len(keep) // 2 - width // 2)})
    for s in starts:
        cols = keep[s:s + width]
        X = M[cols][:, rows].T.astype(np.int8)
        nm = [names[i] for i in cols]
        kept_exp, margin = greedy_corr(X, T)
        for chunk in (1000, 37, 4096):
            f, dt = _fit(X, nm, chunk)
            n, hard = _judge(f.kept_indices, kept_exp, margin)
            yield Finding("L10", f"oracle_chunk{chunk}", "OK" if not hard else "BUG",
                          f"CPU filter (chunk {chunk}) vs oracle on {width} features: {n} disagreements, {len(hard)} not near the threshold",
                          {"slice_start": int(s), "kept": len(f.kept_indices), "kept_oracle": len(kept_exp),
                           "hard_examples": [nm[j] for j in hard[:5]], "seconds": round(dt, 2)},
                          f"fit_correlation_filter(X, names, threshold={T}, chunk_size={chunk}, use_gpu=False)", ctx.tier)
        if ctx.gpu:
            g, dt = _fit(X, nm, 1000, gpu=True)
            n, hard = _judge(g.kept_indices, kept_exp, margin)
            yield Finding("L10", "gpu_vs_oracle", "OK" if not hard else "BUG",
                          f"GPU filter vs oracle on {width} features: {n} disagreements, {len(hard)} not near the threshold",
                          {"slice_start": int(s), "kept": len(g.kept_indices), "seconds": round(dt, 2)},
                          "fit_correlation_filter(X, names, use_gpu=True)", ctx.tier)
        # clusters: every dropped feature belongs to exactly one representative that was kept
        f, _ = _fit(X, nm, 1000)
        kept = set(f.kept_names)
        members = [m for reps in f.clusters.values() for m in reps]
        bad_rep = [r for r in f.clusters if r not in kept]
        dropped = set(nm) - kept
        ok = not bad_rep and sorted(members) == sorted(dropped)
        yield Finding("L10", "cluster_map", "OK" if ok else "BUG",
                      "correlation clusters " + ("cover every dropped feature exactly once" if ok else "are inconsistent"),
                      {"representatives_not_kept": bad_rep[:5], "members": len(members), "dropped": len(dropped),
                       "duplicated_members": len(members) - len(set(members))},
                      "fit_correlation_filter(...).clusters", ctx.tier)
    # end to end: the pipeline's kept features == oracle on the training rows of the AF-filtered matrix
    if len(keep) <= 15000:
        a = base(ctx)
        if a.ok:
            train = split_samples(a)["train"]
            ci = {s: i for i, s in enumerate(samples)}
            X = M[keep][:, [ci[s] for s in train]].T
            kept_exp, margin = greedy_corr(X, T)
            exp_names = {names[keep[j]] for j in kept_exp}
            got = set(a.meta()["feature_names"])
            pos = {names[keep[j]]: j for j in range(len(keep))}
            diff = got ^ exp_names
            hard = [d for d in diff if d in pos and abs(margin[pos[d]] - T) > NEAR]
            yield Finding("L10", "pipeline_train_only", "OK" if not hard else "BUG",
                          f"pipeline keeps {len(got)} features, oracle on training rows {len(exp_names)} "
                          f"({len(diff)} differ, {len(hard)} not near the threshold)",
                          {"examples": sorted(hard)[:5]}, a.repro, ctx.tier)
    yield Measure("L10", "af_kept_features", float(len(keep)), "features", ctx.tier)
