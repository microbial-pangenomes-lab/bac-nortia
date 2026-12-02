"""L13 planted-signal recovery + L18 SHAP for every model: outputs, additivity, cluster expansion, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import BASE_MODEL, Finding, Measure, read_table
from probes import probe
from probes._util import TREE_MODELS, crash, load_model, tier_matrix

KERNEL_CFG = {"shap_max_samples": 50, "shap_background_samples": 20}


def _models(ctx):
    """(model, gpu) pairs to run on this node."""
    out = [(m, False) for m in TREE_MODELS]
    if ctx.gpu:
        out += [(m, True) for m in TREE_MODELS]
    out.append(("tabnet", ctx.gpu))
    try:
        import tabicl  # noqa: F401
        if ctx.gpu:
            out.append(("tabicl", True))
    except Exception:
        pass
    return out


def _clusters(out) -> dict:
    """member -> representative from correlation_clusters.tsv."""
    rep = {}
    p = out / "correlation_clusters.tsv"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = [x for x in line.split("\t") if x]
            for m in parts[1:]:
                rep[m] = parts[0]
    return rep


def _recovery(ranked: list[str], planted: list[str], dups: dict, rep: dict, k: int) -> float:
    top = set(ranked[:k])
    inv_dup = {v: d for d, v in dups.items()}
    hit = 0
    for p in planted:
        aliases = {p, rep.get(p), inv_dup.get(p), rep.get(inv_dup.get(p, ""), None)} - {None}
        hit += bool(aliases & top)
    return hit / len(planted)


def _test_matrix(ctx, variant, run):
    names, samples, M = tier_matrix(str(variant))
    feats = run.meta()["feature_names"]
    test = list(run.preds("test")["sample"].astype(str))
    fi = {n: i for i, n in enumerate(names)}
    ci = {s: i for i, s in enumerate(samples)}
    return M[[fi[f] for f in feats]][:, [ci[s] for s in test]].T.astype(np.float32), feats


def _margin(model, name, X):
    m = model.model
    if name == "xgboost":
        return m.predict(X, output_margin=True)
    if name == "lightgbm":
        return m.predict(X, raw_score=True)
    return m.predict(X, prediction_type="RawFormulaVal")


def _additivity(ctx, name, run, variant):
    """Recompute TreeSHAP on the test rows: base + sum(shap) == margin; mean|shap| == shap_importance.tsv."""
    import shap
    model = load_model(name, run.out)
    X, feats = _test_matrix(ctx, variant, run)
    ex = shap.TreeExplainer(model.model)
    sv = ex.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) == 2 else sv[0]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    ev = np.atleast_1d(ex.expected_value)[-1]
    add_err = float(np.max(np.abs(ev + sv.sum(1) - _margin(model, name, X))))
    imp = read_table(run.out / "shap_importance.tsv").set_index("feature")["mean_abs_shap"]
    mine = pd.Series(np.abs(sv).mean(0), index=feats)
    top = imp.sort_values(ascending=False).index[:20]
    rel = float(np.max(np.abs(mine[top] - imp[top]) / np.maximum(imp[top], 1e-12)))
    return add_err, rel


@probe("L18", "shap", tiers=("smoke", "10k", "100k"))
def shap_all_models(ctx):
    """SHAP for every model on the planted target (expand + representative) and the real phenotype."""
    info = ctx.fixture_info()["planted"]
    planted, dups = info["features"], info["duplicates"]
    variant, pheno = ctx.fx("planted.tsv"), ctx.fx("pheno_planted_bin.tsv")
    modes = ("expand", "representative") if ctx.tier != "100k" else ("expand",)
    ranked_by = {}
    for m, gpu in _models(ctx):
        tag = f"{m}_{'gpu' if gpu else 'cpu'}"
        cfg = dict(KERNEL_CFG) if m not in TREE_MODELS else {}
        for mode in modes:
            r = ctx.train(f"shap_{tag}_{mode}", model=m, gpu=gpu, variant=variant, phenotype=pheno, shap=True,
                          trials=3, cv=3, config={**cfg, "shap_cluster_handling": mode})
            if not r.ok:
                yield crash("L18", f"shap_train_{tag}", r, ctx, f"{tag} training with SHAP ({mode})")
                break
            st = r.stages()
            yield Measure("L18", f"shap_s_{tag}_{mode}", st.get("shap"), "s", ctx.tier,
                          {"total_s": st.get("total"), "peak_rss_gb": r.peak_rss_gb})
            files = ["shap_importance.tsv", "feature_importance_with_clusters.tsv"] + \
                    (["important_features.tsv"] if mode == "expand" else [])
            missing = [f for f in files if not (r.out / f).exists() or (r.out / f).stat().st_size < 30]
            failed = [w for w in r.log.splitlines() if "SHAP analysis failed" in w]
            if missing or failed:
                yield Finding("L18", f"shap_outputs_{tag}_{mode}", "BUG",
                              f"{tag} SHAP ({mode}) produced no usable output; training still exits 0",
                              {"missing": missing, "log": failed[:2]}, r.repro, ctx.tier)
                continue
            yield Finding("L18", f"shap_outputs_{tag}_{mode}", "OK", f"{tag} SHAP ({mode}) outputs present", {},
                          r.repro, ctx.tier)
            imp = read_table(r.out / "shap_importance.tsv").sort_values("mean_abs_shap", ascending=False)
            rep = _clusters(r.out)
            rec = _recovery(list(imp["feature"]), planted, dups, rep, 2 * len(planted))
            a = r.metrics().get("test", {}).get("auc_roc")
            want = 0.8 if m in TREE_MODELS else 0.5
            yield Finding("L13", f"planted_{tag}_{mode}", "OK" if rec >= want and (a or 0) >= 0.9 else "WEAK",
                          f"{tag} ({mode}): {rec:.0%} of planted patterns in the SHAP top {2 * len(planted)}, test AUC {a}",
                          {"recovered": rec, "test_auc": a}, r.repro, ctx.tier)
            if mode == "expand":
                ranked_by[tag] = imp.set_index("feature")["mean_abs_shap"]
                exp = read_table(r.out / "feature_importance_with_clusters.tsv")
                # an exact copy kept as representative must carry its dropped original along;
                # only the top shap_top_n (default 20) features are expanded
                lost = []
                for d, orig in dups.items():
                    if d in set(imp["feature"][:20]):
                        row = exp[exp["feature"] == orig]
                        if row.empty or str(row["cluster_representative"].iloc[0]) != d:
                            lost.append(orig)
                yield Finding("L18", f"expand_members_{tag}", "OK" if not lost else "BUG",
                              f"{tag}: expand mode " + ("lists dropped duplicates under their representative"
                                                        if not lost else f"loses {len(lost)} dropped duplicates"),
                              {"lost": lost}, r.repro, ctx.tier)
                if m in TREE_MODELS:
                    add_err, rel = _additivity(ctx, m, r, variant)
                    yield Finding("L18", f"additivity_{tag}", "OK" if add_err < 1e-3 else "BUG",
                                  f"{tag}: base + sum(SHAP) vs model margin, max error {add_err:.2g}",
                                  {"max_abs_error": add_err}, r.repro, ctx.tier)
                    yield Finding("L18", f"importance_matches_{tag}", "OK" if rel < 1e-3 else "BUG",
                                  f"{tag}: shap_importance.tsv vs recomputed test-row mean|SHAP|, max rel. diff {rel:.2g}",
                                  {"max_rel_diff": rel}, r.repro, ctx.tier)
    # determinism of the SHAP ranking (default model, CPU)
    a = ctx.runs / f"shap_{BASE_MODEL}_cpu_expand"
    if (a / "shap_importance.tsv").exists():
        b = ctx.train(f"shap_{BASE_MODEL}_cpu_expand_again", variant=variant, phenotype=pheno, shap=True, trials=3, cv=3,
                      config={"shap_cluster_handling": "expand"})
        if b.ok:
            ra = list(read_table(a / "shap_importance.tsv")["feature"][:20])
            rb = list(read_table(b.out / "shap_importance.tsv")["feature"][:20])
            yield Finding("L18", f"shap_rerun_{BASE_MODEL}", "OK" if ra == rb else "BUG",
                          f"{BASE_MODEL} SHAP top-20 " + ("identical" if ra == rb else "differs") + " across same-seed reruns",
                          {}, b.repro, ctx.tier)
    if len(ranked_by) > 1:
        from scipy.stats import spearmanr
        union = sorted(set().union(*[set(s.sort_values(ascending=False).index[:30]) for s in ranked_by.values()]))
        tags = sorted(ranked_by)
        corr = {f"{x}~{y}": round(float(spearmanr(ranked_by[x].reindex(union).fillna(0),
                                                  ranked_by[y].reindex(union).fillna(0))[0]), 3)
                for i, x in enumerate(tags) for y in tags[i + 1:]}
        yield Finding("L18", "model_agreement", "NOTE", "Spearman agreement of SHAP importance between models",
                      {"spearman": corr}, "", ctx.tier)
    # real phenotype: SHAP must not fail on any model
    for m, gpu in _models(ctx):
        tag = f"{m}_{'gpu' if gpu else 'cpu'}"
        cfg = dict(KERNEL_CFG) if m not in TREE_MODELS else None
        r = ctx.train(f"shap_real_{tag}", model=m, gpu=gpu, shap=True, trials=3, cv=3, config=cfg)
        if not r.ok:
            yield crash("L18", f"shap_real_{tag}", r, ctx, f"{tag} on the real phenotype with SHAP")
            continue
        failed = "SHAP analysis failed" in r.log or not (r.out / "shap_importance.tsv").exists()
        st = r.stages()
        yield Measure("L18", f"shap_real_s_{tag}", st.get("shap"), "s", ctx.tier,
                      {"total_s": st.get("total"), "peak_rss_gb": r.peak_rss_gb,
                       "test_auc": r.metrics().get("test", {}).get("auc_roc"),
                       "test_mcc": r.metrics().get("test", {}).get("mcc")})
        yield Finding("L18", f"shap_real_{tag}", "BUG" if failed else "OK",
                      f"{tag} real phenotype: SHAP {'failed' if failed else 'ran'} in {st.get('shap')} s",
                      {"test_auc": r.metrics().get("test", {}).get("auc_roc")}, r.repro, ctx.tier)
