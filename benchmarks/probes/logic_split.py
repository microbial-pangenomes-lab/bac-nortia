"""L04-L08, L11, L15-L17: alignment, lineage leakage, permuted labels, determinism, seeds, cache, edge settings."""

from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np

from common import BASE_MODEL, Finding, auc, auc_null_sd, cli_env, rotate_log, warnings_in
from probes import probe
from probes._util import (TREE_MODELS, RecTrial, base, common_samples, crash, cv_best, get_model, load_model,
                          max_diff, proba, small_data, split_samples)
from reference import lineage_map, shared_lineages

TOL = 1e-6


@probe("L04", "split")
def alignment(ctx):
    """Same data in another encoding/order must give identical results; renamed samples must not be lost."""
    a, a2 = base(ctx), ctx.train("base_s1_again", seed=1)
    if not a.ok:
        yield crash("L04", "baseline", a, ctx, "baseline training")
        return
    det = a2.ok and max_diff(proba(a), proba(a2))[0] <= TOL
    p = ctx.train("perm_cols_s1", variant=ctx.fx("perm_cols.tsv"))
    if not p.ok:
        yield crash("L04", "perm_cols", p, ctx, "training on column-permuted panfeed")
    else:
        d, unshared = max_diff(proba(a), proba(p))
        same = d <= TOL and unshared == 0
        status = "OK" if same else ("BUG" if det else "NOTE")
        yield Finding("L04", "perm_cols", status,
                      "permuting panfeed sample columns " + ("changes nothing" if same else "changes test predictions"
                                                             + ("" if det else " (but reruns differ too, see L07)")),
                      {"max_abs_diff": d, "unshared_test_samples": unshared}, p.repro, ctx.tier)
    r = ctx.train("rows_rev_s1", variant=ctx.fx("rows_reversed.tsv"))
    if r.ok:
        fa, fr = set(a.meta()["feature_names"]), set(r.meta()["feature_names"])
        yield Finding("L04", "feature_order", "NOTE",
                      "kept features depend on pattern order in the file (greedy correlation filter)",
                      {"kept_base": len(fa), "kept_reversed": len(fr),
                       "jaccard": round(len(fa & fr) / max(1, len(fa | fr)), 4),
                       "test_auc": [a.metrics().get("test", {}).get("auc_roc"), r.metrics().get("test", {}).get("auc_roc")]},
                      r.repro, ctx.tier)
    q = ctx.train("pheno_rows_perm_s1", phenotype=ctx.fx("pheno_rows_perm.tsv"))
    if q.ok:
        same = sorted(split_samples(a)["test"]) == sorted(split_samples(q)["test"])
        yield Finding("L04", "pheno_order", "NOTE" if not same else "OK",
                      "the split " + ("depends on" if not same else "does not depend on") + " phenotype row order",
                      {"test_set_identical": same}, q.repro, ctx.tier)
    n_base = common_samples(a)
    for kind in ("pad", "plain"):
        d = ctx.fx(f"numeric_{kind}")
        n = ctx.train(f"numeric_{kind}_s1", variant=d / "variants.tsv", phenotype=d / "pheno.tsv",
                      clusters=d / "clusters.txt")
        label = "zero-padded numeric" if kind == "pad" else "numeric"
        if not n.ok:
            yield crash("L04", f"numeric_{kind}_ids", n, ctx, f"training with {label} sample IDs")
            continue
        got = common_samples(n)
        yield Finding("L04", f"numeric_{kind}_ids", "OK" if got == n_base else "BUG",
                      f"{label} sample IDs: {got} of {n_base} samples used",
                      {"samples_used": got, "baseline": n_base, "warnings": warnings_in(n.log)[:5]}, n.repro, ctx.tier)
    m = ctx.train("pheno_nan_s1", phenotype=ctx.fx("pheno_nan.tsv"))
    if not m.ok:
        yield crash("L04", "pheno_nan", m, ctx, "training with NaN phenotypes")
    else:
        yield Finding("L04", "pheno_nan", "OK", "NaN phenotypes are dropped",
                      {"samples_used": common_samples(m), "baseline": n_base}, m.repro, ctx.tier)


def _leak(probe_id, check, run, lin, ctx, title, leak_status="BUG"):
    s = split_samples(run)
    leaks = {k: sorted(shared_lineages(lin, s[x], s[y]))
             for k, (x, y) in {"train-test": ("train", "test"), "train-val": ("train", "val"),
                               "val-test": ("val", "test")}.items() if x in s and y in s}
    n_leak = sum(len(v) for v in leaks.values())
    ev = {k: {"lineages": len(v), "examples": v[:5]} for k, v in leaks.items()}
    ev["warnings"] = warnings_in(run.log)[:5]
    return Finding(probe_id, check, "OK" if n_leak == 0 else leak_status,
                   f"{title}: {'no lineage shared across splits' if n_leak == 0 else f'{n_leak} lineages shared across splits'}",
                   ev, run.repro, ctx.tier), s


@probe("L05", "split")
def lineage_leakage(ctx):
    """With --clusters no MLST lineage may span train/val/test; split sizes near 70/10/20."""
    lin = lineage_map(ctx.clusters)
    for seed in (1, 2, 3):
        r = base(ctx, seed)
        if not r.ok:
            yield crash("L05", "grouped_split", r, ctx, "baseline training")
            continue
        f, s = _leak("L05", "grouped_split", r, lin, ctx, "MLST-grouped split")
        f.seed = seed
        yield f
        n = sum(len(v) for v in s.values())
        frac = {k: round(len(v) / n, 3) for k, v in s.items()}
        off = abs(frac["test"] - 0.2) > 0.05 or abs(frac["val"] - 0.1) > 0.05
        yield Finding("L05", "split_sizes", "WEAK" if off else "OK",
                      f"grouped split fractions {frac} (target train 0.7 / val 0.1 / test 0.2)", {"fractions": frac},
                      r.repro, ctx.tier, seed)
    h = ctx.train("clusters_header_s1", clusters=ctx.fx("clusters_header.txt"))
    if h.ok:
        yield _leak("L05", "clusters_header", h, lin, ctx, "cluster file with a header row")[0]
    else:
        yield crash("L05", "clusters_header", h, ctx, "training with a headed cluster file", "WEAK")
    d = ctx.fx("numeric_plain")
    n = ctx.train("numeric_plain_s1", variant=d / "variants.tsv", phenotype=d / "pheno.tsv", clusters=d / "clusters.txt")
    if n.ok:
        yield _leak("L05", "numeric_ids_grouping", n, lineage_map(d / "clusters.txt"), ctx,
                    "numeric sample IDs in the cluster file")[0]
    m = ctx.train("clusters_missing_s1", clusters=ctx.fx("clusters_missing.txt"))
    if m.ok:
        f, _ = _leak("L05", "clusters_missing", m, lin, ctx, "10% of samples missing from the cluster file", "WEAK")
        f.evidence["note"] = "missing samples become singleton groups"
        yield f
    u = ctx.train("noclust_s1", clusters=None)
    b = base(ctx)
    if u.ok and b.ok:
        f, s = _leak("L05", "random_split", u, lin, ctx, "no --clusters (random split)", "NOTE")
        # lineage lookup baseline: score each test sample by its lineage's positive rate in train
        tr, te = u.preds("train"), u.preds("test")
        rate = tr.assign(l=tr["sample"].map(lin)).groupby("l")["y_true"].mean()
        look = te["sample"].map(lin).map(rate).fillna(tr["y_true"].mean())
        f.evidence.update({"test_auc_random_split": u.metrics()["test"].get("auc_roc"),
                           "test_auc_grouped_split": b.metrics()["test"].get("auc_roc"),
                           "lineage_lookup_auc_random_split": round(auc(te["y_true"], look), 4)})
        f.title += "; test AUC is inflated by population structure"
        yield f


@probe("L06", "split")
def permuted_labels(ctx):
    """Shuffled phenotypes must give chance-level test AUC (else information leaks into evaluation)."""
    for seed in (1, 2, 3):
        r = ctx.train(f"perm_labels_s{seed}", phenotype=ctx.fx(f"pheno_perm{seed}.tsv"), seed=seed)
        if not r.ok:
            yield crash("L06", "permuted_labels", r, ctx, "training on permuted labels", "WEAK")
            continue
        te = r.preds("test")
        npos, nneg = int(te["y_true"].sum()), int((te["y_true"] == 0).sum())
        a = auc(te["y_true"], te["y_proba"])
        z = (a - 0.5) / auc_null_sd(npos, nneg)
        yield Finding("L06", "permuted_labels", "BUG" if z > 2.576 else "OK",
                      f"permuted labels: test AUC {a:.3f} (z = {z:.2f} vs chance)",
                      {"auc": round(a, 4), "z": round(z, 2), "pos": npos, "neg": nneg,
                       "val_auc": r.metrics().get("val", {}).get("auc_roc")}, r.repro, ctx.tier, seed)


@probe("L07", "split")
def determinism(ctx):
    """Same seed twice must give identical outputs; n_jobs and missing seed are reported."""
    for m in TREE_MODELS:
        a = base(ctx) if m == BASE_MODEL else ctx.train(f"det_{m}_a", model=m)
        b = ctx.train("base_s1_again") if m == BASE_MODEL else ctx.train(f"det_{m}_b", model=m)
        c = ctx.train(f"det_{m}_nj1", model=m, n_jobs=1)
        if not (a.ok and b.ok):
            yield crash("L07", f"rerun_{m}", a if not a.ok else b, ctx, f"{m} training")
            continue
        d, un = max_diff(proba(a), proba(b))
        pa, pb = a.best_params(), b.best_params()
        same = d <= TOL and un == 0 and pa == pb
        yield Finding("L07", f"rerun_{m}", "OK" if same else "BUG",
                      f"{m}: two runs with the same seed {'are identical' if same else 'differ'}",
                      {"max_abs_diff": d, "unshared": un, "params_equal": pa == pb}, a.repro, ctx.tier)
        if c.ok:
            d, un = max_diff(proba(a), proba(c))
            yield Finding("L07", f"n_jobs_{m}", "OK" if d <= TOL and un == 0 else "WEAK",
                          f"{m}: n_jobs 1 vs {ctx.n_jobs} " + ("identical" if d <= TOL else f"differ (max {d:.2g})"),
                          {"max_abs_diff": d, "unshared": un}, c.repro, ctx.tier)
    x, y = ctx.train("noseed_a", seed=None), ctx.train("noseed_b", seed=None)
    if x.ok and y.ok:
        same = sorted(split_samples(x)["test"]) == sorted(split_samples(y)["test"])
        yield Finding("L07", "default_unseeded", "NOTE" if not same else "OK",
                      "without --random-seed two runs " + ("use different splits" if not same else "are identical"),
                      {"same_test_set": same}, x.repro, ctx.tier)


@probe("L08", "split")
def seed_propagation(ctx):
    """--random-seed must reach the split, Optuna and every model's own RNG."""
    a, b = base(ctx, 1), base(ctx, 2)
    if a.ok and b.ok:
        same = sorted(split_samples(a)["test"]) == sorted(split_samples(b)["test"])
        yield Finding("L08", "seed_split", "BUG" if same else "OK",
                      "seeds 1 and 2 give " + ("the same split" if same else "different splits"), {}, b.repro, ctx.tier)
        yield Finding("L08", "seed_optuna", "WEAK" if a.best_params() == b.best_params() else "OK",
                      "seeds 1 and 2 " + ("tune to identical parameters" if a.best_params() == b.best_params()
                                          else "tune to different parameters"), {}, b.repro, ctx.tier)
    Xtr, ytr, Xte, yte, _ = small_data(str(ctx.variant), str(ctx.phenotype), ctx.pheno_col, 1500)
    for m in TREE_MODELS:
        preds = {}
        for tag, seed in (("a", 1), ("b", 1), ("c", 2)):
            t = RecTrial("mid")
            mdl = get_model(m, task_type="binary", seed=seed, n_jobs=4)
            params = mdl.get_optuna_params(t)
            # force row/feature subsampling so the model RNG matters
            for k in ("subsample", "colsample_bytree", "rsm", "bagging_fraction"):
                if k in t.space:
                    params[k] = 0.6
            if m == "lightgbm":
                params["bagging_freq"] = 1
            # let the trees actually split on small tiers
            for k, v in (("min_child_samples", 5), ("min_child_weight", 1), ("min_data_in_leaf", 5)):
                if k in t.space:
                    params[k] = v
            mdl.set_params(**params)
            mdl.fit(Xtr, ytr)
            preds[tag] = mdl.predict_proba(Xte)
        same_seed = np.allclose(preds["a"], preds["b"], atol=TOL, rtol=0)
        diff_seed = not np.allclose(preds["a"], preds["c"], atol=TOL, rtol=0)
        status = "OK" if same_seed and diff_seed else ("BUG" if not diff_seed else "WEAK")
        if np.ptp(preds["a"]) < 1e-9:
            status = "SKIP"  # constant model: the data cannot show whether the seed matters
        yield Finding("L08", f"model_seed_{m}", status,
                      f"{m}: same seed {'reproduces' if same_seed else 'does not reproduce'}, other seed "
                      f"{'changes' if diff_seed else 'does not change'} predictions (with subsampling)",
                      {"params": {k: v for k, v in params.items() if not isinstance(v, (list, dict))}},
                      f"get_model({m!r}, seed=1/2).fit(...)", ctx.tier)


@probe("L11", "split")
def cache_reuse(ctx):
    """--save-variants: an unchanged rerun reuses the matrix and reproduces results; a new seed refilters."""
    out = ctx.runs / "cache"
    r1 = ctx.train("cache", extra=["--save-variants"], reuse=False)
    if not r1.ok:
        yield crash("L11", "cache", r1, ctx, "training with --save-variants")
        return
    p1, t1 = proba(r1), r1.stages()
    snap = ctx.runs / "cache_run1_predictions_test.tsv"
    shutil.copy(out / "predictions_test.tsv", snap)
    rotate_log(out, "run1")
    r2 = ctx.train("cache", extra=["--save-variants"], fresh=False, reuse=False)
    if not r2.ok:
        yield crash("L11", "cache_rerun", r2, ctx, "rerun reusing the saved matrix")
        return
    hit = "Found existing filtered matrix" in r2.log
    d, un = max_diff(p1, proba(r2))
    yield Finding("L11", "cache_rerun", "OK" if hit and d <= TOL else ("BUG" if hit else "WEAK"),
                  f"unchanged rerun: cache {'used' if hit else 'NOT used'}, predictions "
                  f"{'identical' if d <= TOL else f'differ by {d:.3g}'}",
                  {"max_abs_diff": d, "unshared": un, "first_run_s": t1.get("total"), "rerun_s": r2.stages().get("total"),
                   "read_af_s": t1.get("read_af"), "correlation_s": t1.get("correlation")}, r2.repro, ctx.tier)
    rotate_log(out, "run2")
    r3 = ctx.train("cache", seed=2, extra=["--save-variants"], fresh=False, reuse=False)
    if r3.ok:
        hit = "Found existing filtered matrix" in r3.log
        yield Finding("L11", "cache_new_seed", "BUG" if hit else "OK",
                      f"rerun with a new seed {'reused the stale matrix' if hit else 'refiltered'}", {}, r3.repro, ctx.tier)


@probe("L15", "split")
def optimism(ctx):
    """Gap between CV score, validation and test (val is early-stopping + threshold set)."""
    rows = []
    for seed in (1, 2, 3):
        r = base(ctx, seed)
        if not r.ok:
            continue
        m = r.metrics()
        rows.append({"seed": seed, "cv_f1": cv_best(r), "val_f1": m["val"]["f1"], "test_f1": m["test"]["f1"],
                     "val_mcc": m["val"]["mcc"], "test_mcc": m["test"]["mcc"],
                     "val_auc": m["val"].get("auc_roc"), "test_auc": m["test"].get("auc_roc"),
                     "threshold": m.get("model", {}).get("decision_threshold")})
    if not rows:
        return
    gaps = [r["val_mcc"] - r["test_mcc"] for r in rows]
    consistent = len(rows) == 3 and all(g > 0.05 for g in gaps)
    yield Finding("L15", "val_vs_test", "WEAK" if consistent else "NOTE",
                  f"validation MCC minus test MCC: {', '.join(f'{g:+.3f}' for g in gaps)}",
                  {"runs": rows}, base(ctx).repro, ctx.tier)


@probe("L16", "split")
def edge_settings(ctx):
    """Unusual but legal settings: must work or fail with a clear message; never give wrong output."""
    a = base(ctx)
    if a.ok:
        thr = a.meta()["decision_threshold"]
        te = a.preds("test")
        bad = int(((te["y_proba"] >= thr).astype(int) != te["y_pred"]).sum())
        yield Finding("L16", "threshold_applied", "OK" if bad == 0 else "BUG",
                      f"y_pred follows the saved threshold {thr:.4f} ({bad} mismatches)", {}, a.repro, ctx.tier)
    f = ctx.train("thr_fixed", extra=["--threshold-strategy", "fixed", "--decision-threshold", "0.3"])
    if f.ok:
        te = f.preds("test")
        bad = int(((te["y_proba"] >= 0.3).astype(int) != te["y_pred"]).sum())
        saved = f.meta()["decision_threshold"]
        yield Finding("L16", "threshold_fixed", "OK" if bad == 0 and abs(saved - 0.3) < 1e-12 else "BUG",
                      f"fixed threshold 0.3: saved {saved}, {bad} mismatching predictions", {}, f.repro, ctx.tier)
    else:
        yield crash("L16", "threshold_fixed", f, ctx, "--threshold-strategy fixed")
    cases = [
        ("trials0", {"trials": 0}, "--n-optuna-trials 0"),
        ("cv_folds_huge", {"cv": 1000}, "--cv-folds 1000 (more folds than groups)"),
        ("lgbm_negative_param", {"model": "lightgbm", "extra": ["--model-params", "lightgbm:max_depth=-1"]},
         "--model-params lightgbm:max_depth=-1 (LightGBM's 'no limit')"),
    ]
    for name, kw, desc in cases:
        r = ctx.train(f"edge_{name}", timeout=3600, **kw)
        tb = "Traceback (most recent call last)" in r.output
        if r.timed_out:
            fallback = [w for w in warnings_in(r.log) if "folds" in w]
            yield Finding("L16", name, "WEAK", f"{desc}: accepted, still running after 1 h"
                          + (" (falls back to random folds: lineages leak across CV folds)" if fallback else ""),
                          {"warnings": fallback[:4]}, r.repro, ctx.tier)
            continue
        if r.ok:
            yield Finding("L16", name, "OK", f"{desc}: runs", {"warnings": warnings_in(r.log)[:3]}, r.repro, ctx.tier)
        else:
            status = "WEAK" if name in ("trials0", "cv_folds_huge") else "BUG"
            yield Finding("L16", name, status, f"{desc}: fails{' with a raw traceback' if tb else ''}",
                          {"tail": r.tail[-800:]}, r.repro, ctx.tier)
    r = ctx.train("edge_param_range", model="xgboost", extra=["--model-params", "xgboost:max_depth=[3,4]",
                                             "--model-params", "xgboost:n_estimators=7"])
    if r.ok:
        md = r.best_params().get("max_depth")
        rounds = load_model("xgboost", r.out).model.get_booster().num_boosted_rounds()
        ok = md in (3, 4) and rounds <= 7
        yield Finding("L16", "model_params_respected", "OK" if ok else "BUG",
                      f"max_depth=[3,4] tuned to {md}; n_estimators=7 gave {rounds} trees", {}, r.repro, ctx.tier)
    else:
        yield crash("L16", "model_params_respected", r, ctx, "--model-params range + fixed value")


@probe("L17", "split", tiers=("smoke",))
def cli_surface(ctx):
    """Help text vs real defaults; predict logging."""
    out = subprocess.run([sys.executable, "-m", "bac_nortia", "train", "--help"], capture_output=True, text=True,
                         env=cli_env()).stdout
    from bac_nortia.config import load_config
    default_gpu = load_config().use_gpu
    i = out.find("--use-gpu")
    snippet = " ".join(out[i:i + 300].split()) if i >= 0 else ""
    says_false = "default: False" in snippet or "default False" in snippet
    yield Finding("L17", "use_gpu_help", "NOTE" if says_false and default_gpu else "OK",
                  f"--use-gpu help vs actual default (use_gpu={default_gpu})", {"help": snippet[:200]},
                  "bac-nortia train --help", ctx.tier)
    a = base(ctx)
    if a.ok:
        p = ctx.predict("predict_logging", a.out, ctx.variant)
        info_lines = sum(1 for line in p.output.splitlines() if "INFO" in line)
        yield Finding("L17", "predict_logging", "NOTE" if info_lines == 0 else "OK",
                      f"predict writes {info_lines} INFO log lines", {}, p.repro, ctx.tier)
