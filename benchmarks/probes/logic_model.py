"""L09 train->predict round trip, L12 tuned parameters take effect, L14 continuous phenotypes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import Finding
from prepare_data import _write_matrix
from probes import probe
from probes._util import TREE_MODELS, RecTrial, base, crash, get_model, max_diff, proba, small_data, tier_matrix

TOL = 1e-5  # predictions files hold float32 text


def _cohort(ctx, name, names, samples, M, cols, rows=None):
    path = ctx.scratch / f"cohort_{name}.tsv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ci = {s: i for i, s in enumerate(samples)}
        sel = M[:, [ci[c] for c in cols]]
        nm = names
        if rows is not None:
            sel, nm = sel[rows], [names[i] for i in rows]
        _write_matrix(path, nm, list(cols), sel)
    return path


@probe("L09", "model", tiers=("smoke", "10k", "100k"))
def roundtrip(ctx):
    """`predict` on the training cohort, the test samples alone, one sample, and reordered rows must
    reproduce predictions_test.tsv."""
    names, samples, M = tier_matrix(str(ctx.variant))
    for seed in (1, 2):
        a = base(ctx, seed)
        if not a.ok:
            yield crash("L09", "baseline", a, ctx, "baseline training")
            continue
        ref = pd.concat([proba(a, s) for s in ("train", "val", "test")])
        test = list(a.preds("test")["sample"].astype(str))
        feats = a.meta()["feature_names"]
        fi = {n: i for i, n in enumerate(names)}
        # a model feature that is 1 in at least 5 test samples: a cohort of those makes it constant
        ti = [samples.index(s) for s in test]
        const_feat, const_cols = None, None
        for f in feats:
            ones = [test[k] for k, v in enumerate(M[fi[f], ti]) if v == 1]
            if 5 <= len(ones) < len(test):
                const_feat, const_cols = f, ones
                break
        cohorts = {
            "full_file": ctx.variant,
            "test_samples_only": _cohort(ctx, f"test_s{seed}", names, samples, M, test),
            "single_sample": _cohort(ctx, f"single_s{seed}", names, samples, M, test[:1]),
            "rows_reversed": ctx.fx("rows_reversed.tsv") if (ctx.fixtures / "rows_reversed.tsv").exists() else None,
        }
        if const_feat:
            cohorts["feature_constant_in_cohort"] = _cohort(ctx, f"const_s{seed}", names, samples, M, const_cols)
        for label, path in cohorts.items():
            if path is None:
                continue
            p = ctx.predict(f"pred_{label}_s{seed}", a.out, path)
            flag = False
            if not p.ok:
                p2 = ctx.predict(f"pred_{label}_s{seed}_allow", a.out, path, allow_missing=True)
                flag = True
                if not p2.ok:
                    yield Finding("L09", f"predict_{label}", "BUG", f"predict on {label.replace('_', ' ')} fails",
                                  {"tail": p.tail[-600:], "with_allow_missing": p2.tail[-400:]}, p.repro, ctx.tier, seed)
                    continue
                err = p.tail.strip().splitlines()[-1] if p.tail.strip() else ""
                p = p2
            got = pd.read_csv(p.out / "predictions.tsv", sep="\t", dtype={"sample": str})
            got = pd.Series(got["y_proba"].values, index=got["sample"])
            d, _ = max_diff(ref, got)
            n_bad = int((np.abs(got - ref.reindex(got.index)) > TOL).sum())
            ok = d <= TOL and not flag
            if ok:
                status, title = "OK", f"predict on {label.replace('_', ' ')} reproduces training predictions"
            elif d <= TOL:
                status, title = "BUG", f"predict on {label.replace('_', ' ')} refuses a valid cohort (works only with --allow-missing-variants)"
            else:
                status, title = "BUG", f"predict on {label.replace('_', ' ')} gives different probabilities ({n_bad}/{len(got)} samples)"
            ev = {"max_abs_diff": d, "samples": len(got), "needed_allow_missing": flag}
            if flag:
                ev["error_without_flag"] = err[:300]
            if label == "feature_constant_in_cohort":
                ev["feature"] = const_feat
            yield Finding("L09", f"predict_{label}", status, title, ev, p.repro, ctx.tier, seed)


@probe("L12", "model")
def params_take_effect(ctx):
    """Changing one tuned hyperparameter (lo vs hi, others at mid) must change the fitted model."""
    for seed in (1, 2):
        Xtr, ytr, Xte, yte, _ = small_data(str(ctx.variant), str(ctx.phenotype), ctx.pheno_col, 1500, seed)
        for m in TREE_MODELS:
            space_t = RecTrial("mid")
            get_model(m, task_type="binary", seed=seed).get_optuna_params(space_t)
            for p, (lo, hi, kind, _) in space_t.space.items():
                if kind == "cat":
                    continue
                preds = []
                for v in (lo, hi):
                    mdl = get_model(m, task_type="binary", seed=seed, n_jobs=4)
                    mdl.set_params(**mdl.get_optuna_params(RecTrial("mid", {p: v})))
                    mdl.fit(Xtr, ytr)  # no eval set: early stopping must not mask n_estimators
                    preds.append(mdl.predict_proba(Xte))
                d = float(np.max(np.abs(preds[0] - preds[1])))
                status = "OK" if d > 1e-9 else "BUG"
                if d <= 1e-9 and max(np.ptp(preds[0]), np.ptp(preds[1])) < 1e-9:
                    status = "SKIP"  # both models constant: inconclusive
                yield Finding("L12", f"param_{m}_{p}", status,
                              f"{m}.{p}: {lo} vs {hi} " + ("changes predictions" if d > 1e-9 else "has NO effect"),
                              {"max_abs_diff": d}, f"get_model({m!r}).set_params({p}={lo}|{hi}); fit; predict_proba",
                              ctx.tier, seed)


@probe("L14", "model")
def continuous(ctx):
    """Planted continuous phenotype: every model must train, explain and round-trip through predict."""
    models = list(TREE_MODELS) + ["tabnet"]
    for m in models:
        gpu = ctx.gpu and m == "tabnet"
        # KernelSHAP over ~7k features costs ~75 min per explained row on CPU (16 cores): explain only a few
        cfg = {"shap_max_samples": 5, "shap_background_samples": 10} if m == "tabnet" else None
        r = ctx.train(f"cont_{m}", model=m, phenotype=ctx.fx("pheno_planted_cont.tsv"),
                      variant=ctx.fx("planted.tsv"), trials=2, cv=2, shap=True, gpu=gpu, config=cfg,
                      timeout=10 * 3600)
        if r.timed_out:
            yield Finding("L14", f"cont_train_{m}", "WEAK", f"{m} continuous with SHAP exceeds 10 h",
                          {"tail": r.tail[-800:]}, r.repro, ctx.tier)
            continue
        if not r.ok:
            yield crash("L14", f"cont_train_{m}", r, ctx, f"{m} on a continuous phenotype")
            continue
        r2 = r.metrics().get("test", {}).get("r2")
        yield Finding("L14", f"cont_fit_{m}", "OK" if r2 is not None and r2 > 0.5 else "WEAK",
                      f"{m} continuous: test r2 {r2}", {"metrics": r.metrics().get("test")}, r.repro, ctx.tier)
        shap_failed = "SHAP analysis failed" in r.log or not (r.out / "shap_importance.tsv").exists()
        yield Finding("L14", f"cont_shap_{m}", "BUG" if shap_failed else "OK",
                      f"{m} continuous: SHAP {'failed' if shap_failed else 'ran'}",
                      {"warnings": [w for w in r.log.splitlines() if "SHAP" in w][:3]}, r.repro, ctx.tier)
        p = ctx.predict(f"cont_pred_{m}", r.out, ctx.fx("planted.tsv"))
        if not p.ok:
            yield crash("L14", f"cont_predict_{m}", p, ctx, f"predict with a continuous {m} model")
            continue
        got = pd.read_csv(p.out / "predictions.tsv", sep="\t", dtype={"sample": str}).set_index("sample")["y_pred"]
        te = r.preds("test").set_index("sample")["y_pred"]
        d = float(np.max(np.abs(got.reindex(te.index).values - te.values)))
        yield Finding("L14", f"cont_predict_{m}", "OK" if d <= 1e-4 else "BUG",
                      f"{m} continuous predict {'matches' if d <= 1e-4 else 'differs from'} training (max {d:.3g})",
                      {"max_abs_diff": d}, p.repro, ctx.tier)
