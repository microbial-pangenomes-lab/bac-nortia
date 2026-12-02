"""P01-P08: stage profile, reader, correlation filter, hotspots, prediction, SHAP cost, model comparison, full run."""

from __future__ import annotations

import os
import pstats

from common import BASE_MODEL, Finding, Measure, rotate_log, run_py, warnings_in
from probes import probe
from probes._util import TREE_MODELS

ALL = ("smoke", "10k", "100k", "1M", "full")
HOUR = 3600
# per-run time limits; the CPU correlation filter is expected to blow past them on big tiers
LIMIT = {"smoke": 900, "10k": 2 * HOUR, "100k": 8 * HOUR, "1M": 20 * HOUR, "full": 44 * HOUR}
PERF_TRIALS = {"smoke": 2, "10k": 10, "100k": 10, "1M": 10, "full": 20}


def _devices(ctx):
    devs = os.environ.get("BENCH_DEVICES", "cpu,gpu").split(",")
    return [d for d in devs if d == "cpu" or (d == "gpu" and ctx.gpu)]


def _stage_measures(pid, ctx, run, tag):
    for stage, sec in run.stages().items():
        yield Measure(pid, f"{tag}:{stage}", sec, "s", ctx.tier)
    yield Measure(pid, f"{tag}:wall", run.wall, "s", ctx.tier)
    yield Measure(pid, f"{tag}:peak_rss", run.peak_rss_gb, "GB", ctx.tier)
    for step, mem in run.memory().items():
        yield Measure(pid, f"{tag}:mem_after_{step.replace(' ', '_')}", mem["peak_gb"], "GB", ctx.tier)


def _outcome(pid, check, ctx, run, what):
    if run.ok:
        return Finding(pid, check, "OK", f"{what}: {run.wall / 60:.1f} min, peak {run.peak_rss_gb} GB",
                       {"stages_s": run.stages(), "warnings": warnings_in(run.log)[:5]}, run.repro, ctx.tier)
    realistic = ctx.tier in ("1M", "full")
    kind = "timed out" if run.timed_out else ("was killed (OOM?)" if run.rc in (-9, 137, 9) else f"failed rc={run.rc}")
    return Finding(pid, check, "BUG" if realistic else "WEAK", f"{what} {kind} after {run.wall / 3600:.1f} h",
                   {"stages_s": run.stages(), "tail": run.tail[-1200:], "limit_h": LIMIT[ctx.tier] / 3600},
                   run.repro, ctx.tier)


@probe("P01", "perf", tiers=ALL)
def stage_profile(ctx):
    """End-to-end default-model (BASE_MODEL) train with SHAP: wall time and peak RSS per stage, CPU and GPU."""
    for dev in _devices(ctx):
        if dev == "cpu" and ctx.tier == "full":
            yield Finding("P01", f"train_{BASE_MODEL}_cpu", "SKIP",
                          "full-size CPU run skipped: projected from the smaller tiers in the report", {}, "", ctx.tier)
            continue
        r = ctx.train(f"perf_base_{dev}", gpu=dev == "gpu", shap=True, trials=PERF_TRIALS[ctx.tier], cv=3,
                      timeout=LIMIT[ctx.tier])
        yield from _stage_measures("P01", ctx, r, f"{BASE_MODEL}_{dev}")
        yield _outcome("P01", f"train_{BASE_MODEL}_{dev}", ctx, r, f"{BASE_MODEL} {dev} training")


READER = r"""
import json, sys, time
from scipy.sparse import issparse
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
t0 = time.perf_counter()
X, f, s = load_rtab_panfeed(sys.argv[1], n_jobs=int(sys.argv[2]))
dt = time.perf_counter() - t0
sp = issparse(X)
nbytes = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) if sp else X.nbytes
print("RESULT=" + json.dumps({"seconds": dt, "features": len(f), "samples": len(s), "sparse": sp,
      "matrix_gb": nbytes / 2**30, "nnz": int(X.nnz if sp else (X != 0).sum())}))
"""


@probe("P02", "perf", tiers=ALL)
def reader(ctx):
    """Panfeed reader throughput vs n_jobs and peak memory vs the size of the loaded matrix."""
    cpus = os.cpu_count() or 1
    jobs = [j for j in (1, 4, 16, 32) if j <= cpus] if ctx.tier != "full" else [j for j in (8, 32) if j <= cpus]
    gb = ctx.variant.stat().st_size / 2**30
    res = {}
    for j in jobs:
        run, out = run_py(f"reader_j{j}", READER, ctx.runs / f"reader_j{j}", [ctx.variant, j], timeout=LIMIT[ctx.tier])
        if not run.ok or out is None:
            yield Finding("P02", f"reader_j{j}", "BUG" if ctx.tier in ("1M", "full") else "WEAK",
                          f"reader with n_jobs={j} fails", {"tail": run.tail[-800:]}, run.repro, ctx.tier)
            continue
        res[j] = out
        ratio = run.peak_rss_gb / max(out["matrix_gb"], 1e-9) if run.peak_rss_gb else None
        yield Measure("P02", f"read_s_j{j}", out["seconds"], "s", ctx.tier, {"GB_per_s": gb / out["seconds"]})
        yield Measure("P02", f"read_peak_rss_j{j}", run.peak_rss_gb, "GB", ctx.tier,
                      {"matrix_gb": out["matrix_gb"], "ratio": ratio, "sparse": out["sparse"]})
        if ratio and out["matrix_gb"] > 0.5:
            yield Finding("P02", "reader_memory", "WEAK" if ratio > 2.5 else "OK",
                          f"reader peak RSS {run.peak_rss_gb:.1f} GB = {ratio:.1f}x the {out['matrix_gb']:.1f} GB matrix "
                          f"(n_jobs={j}, {'sparse' if out['sparse'] else 'dense'})", out, run.repro, ctx.tier)
    if len(res) >= 2:
        lo, hi = min(res), max(res)
        sp = res[lo]["seconds"] / res[hi]["seconds"]
        yield Finding("P02", "reader_scaling", "WEAK" if hi / lo >= 8 and sp < (hi / lo) / 4 else "OK",
                      f"reader speed-up n_jobs {lo}->{hi}: {sp:.1f}x ({gb / res[hi]['seconds']:.2f} GB/s at {hi})",
                      {k: round(v["seconds"], 1) for k, v in res.items()}, "", ctx.tier)


CORR = r"""
import json, sys, time
import numpy as np
from scipy.sparse import issparse
from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
from bac_nortia.preprocessing.correlation import fit_correlation_filter
X, f, s = load_rtab_panfeed(sys.argv[1], n_jobs=int(sys.argv[2]))
rows = np.sort(np.random.default_rng(0).choice(X.shape[0], int(0.7 * X.shape[0]), replace=False))
X = X[rows]
t0 = time.perf_counter()
filt = fit_correlation_filter(X, f, threshold=0.95, chunk_size=1000, use_gpu=sys.argv[3] == "gpu")
print("RESULT=" + json.dumps({"seconds": time.perf_counter() - t0, "features_in": len(f),
      "kept": len(filt.kept_names), "backend": type(filt).__name__}))
"""


@probe("P03", "perf", tiers=ALL)
def correlation(ctx):
    """Correlation filter time on 70% of samples, CPU (with a time limit) and GPU."""
    for dev in _devices(ctx):
        if dev == "cpu" and ctx.tier == "full":
            continue
        limit = {"1M": 12 * HOUR}.get(ctx.tier, LIMIT[ctx.tier])
        run, out = run_py(f"corr_{dev}", CORR, ctx.runs / f"corr_{dev}", [ctx.variant, ctx.n_jobs, dev], timeout=limit)
        if run.ok and out:
            yield Measure("P03", f"corr_s_{dev}", out["seconds"], "s", ctx.tier,
                          {"features_in": out["features_in"], "kept": out["kept"], "peak_rss_gb": run.peak_rss_gb,
                           "backend": out["backend"]})
            if dev == "gpu" and out["backend"] != "GPUCorrelationFilter":
                yield Finding("P03", "gpu_fallback", "WEAK", "GPU requested but the CPU filter ran",
                              {"log": run.tail[-600:]}, run.repro, ctx.tier)
        else:
            yield Measure("P03", f"corr_s_{dev}", None, "s", ctx.tier, {"timed_out": run.timed_out, "limit_s": limit})
            yield _outcome("P03", f"corr_{dev}", ctx, run, f"{dev} correlation filter")


@probe("P04", "perf", tiers=("smoke", "100k"))
def hotspots(ctx):
    """cProfile of a CPU default-model run: top functions; share of tuning spent on data preparation."""
    r = ctx.train("profile_base_cpu", profile=True, shap=True, trials=5, cv=3, timeout=LIMIT[ctx.tier])
    if not r.ok:
        yield _outcome("P04", "profile", ctx, r, "profiled training")
        return
    st = pstats.Stats(str(r.out) + ".pstats")
    rows = []
    for (fn, line, name), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append({"func": f"{os.path.basename(fn)}:{line}:{name}", "tottime": tt, "cumtime": ct, "calls": nc})
    rows.sort(key=lambda x: -x["tottime"])
    total = max(x["cumtime"] for x in rows)
    tune = next((x["cumtime"] for x in rows if x["func"].endswith(":tune_model")), None)
    prep = sum(x["tottime"] for x in rows if any(k in x["func"] for k in
                                                 ("DMatrix", "_proxy", "data.py", "_convert", "array_interface", "Pool", "_init_pool", "_catboost")))
    yield Finding("P04", "hotspots", "NOTE", f"top self-time functions of a {total / 60:.1f} min run",
                  {"top_tottime": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items()} for x in rows[:20]],
                   "tune_model_s": tune, "data_conversion_s": round(prep, 1)}, r.repro, ctx.tier)
    pyloops = [x for x in rows[:15] if "bac_nortia" in x["func"] or x["func"].startswith(("correlation.py", "prediction.py"))]
    for x in pyloops:
        if x["tottime"] > 0.1 * total:
            yield Finding("P04", f"hotspot_{x['func'].split(':')[-1]}", "WEAK",
                          f"{x['func']} spends {x['tottime'] / total:.0%} of the run in its own Python code",
                          x, r.repro, ctx.tier)


@probe("P05", "perf", tiers=("smoke", "100k", "1M", "full"))
def prediction(ctx):
    """predict on every sample with the P01 model: time/RSS vs the training read, and agreement."""
    import pandas as pd
    for dev in _devices(ctx):
        model = ctx.runs / f"perf_base_{dev}"
        if not (model / "training_metadata.json").exists():
            continue
        tr = ctx.train(f"perf_base_{dev}", gpu=dev == "gpu", shap=True, trials=PERF_TRIALS[ctx.tier], cv=3)
        p = ctx.predict(f"perf_predict_{dev}", model, ctx.variant, timeout=LIMIT[ctx.tier])
        yield Measure("P05", f"predict_wall_{dev}", p.wall, "s", ctx.tier, {"peak_rss_gb": p.peak_rss_gb})
        if not p.ok:
            yield _outcome("P05", f"predict_{dev}", ctx, p, "prediction")
            continue
        read = tr.stages().get("read_af")
        ratio = p.wall / read if read else None
        yield Finding("P05", "predict_speed", "WEAK" if ratio and ratio > 3 else "OK",
                      f"predict on {ctx.info['n_samples']} samples took {p.wall / 60:.1f} min "
                      f"({ratio:.1f}x the training read)" if ratio else f"predict took {p.wall / 60:.1f} min",
                      {"predict_s": p.wall, "train_read_s": read, "predict_peak_gb": p.peak_rss_gb,
                       "train_peak_gb": tr.peak_rss_gb}, p.repro, ctx.tier)
        got = pd.read_csv(p.out / "predictions.tsv", sep="\t", dtype={"sample": str}).set_index("sample")["y_proba"]
        te = tr.preds("test").set_index("sample")["y_proba"]
        d = float((got.reindex(te.index) - te).abs().max())
        yield Finding("P05", "predict_agrees", "OK" if d <= 1e-5 else "BUG",
                      f"full-cohort predict vs training test predictions: max diff {d:.2g}", {}, p.repro, ctx.tier)


@probe("P06", "perf", tiers=("smoke", "10k"))
def shap_cost(ctx):
    """KernelExplainer (tabnet) cost vs shap_max_samples; projected cost of explaining every test row."""
    pts = []
    for n in (10, 25, 50):
        r = ctx.train(f"shapcost_tabnet_{n}", model="tabnet", gpu=ctx.gpu, shap=True, trials=2, cv=2,
                      config={"shap_max_samples": n, "shap_background_samples": 20}, timeout=LIMIT[ctx.tier])
        if r.ok and r.stages().get("shap") is not None:
            pts.append((n, r.stages()["shap"]))
            yield Measure("P06", f"kernel_shap_s_{n}", r.stages()["shap"], "s", ctx.tier)
    if len(pts) >= 2:
        import numpy as np
        slope, icpt = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        n_test = int(0.2 * ctx.info["n_samples"])
        yield Finding("P06", "kernel_shap_projection", "NOTE",
                      f"KernelExplainer: {slope:.2f} s per explained row; all {n_test} test rows would take "
                      f"{(icpt + slope * n_test) / 60:.0f} min (default explains 100)",
                      {"points": pts}, "", ctx.tier)


@probe("P07", "perf", tiers=("smoke", "10k", "100k", "1M"))
def model_comparison(ctx):
    """Every model with SHAP: wall, SHAP share, peak RSS and test MCC/AUC (CPU and GPU)."""
    specs = []
    for dev in _devices(ctx):
        specs += [(m, dev) for m in TREE_MODELS]
        if dev == "gpu" or ctx.tier == "smoke":
            specs.append(("tabnet", dev))
            try:
                import tabicl  # noqa: F401
                if dev == "gpu":
                    specs.append(("tabicl", dev))
            except Exception:
                pass
    for m, dev in specs:
        if ctx.tier == "1M" and m not in TREE_MODELS:
            yield Finding("P07", f"model_{m}_{dev}", "SKIP", f"{m} on 1M skipped (KernelSHAP projection in report)",
                          {}, "", ctx.tier)
            continue
        cfg = {"shap_max_samples": 50} if m not in TREE_MODELS else None
        r = ctx.train(f"cmp_{m}_{dev}", model=m, gpu=dev == "gpu", shap=True, trials=PERF_TRIALS[ctx.tier] // 2 or 1,
                      cv=3, config=cfg, timeout=LIMIT[ctx.tier])
        yield from _stage_measures("P07", ctx, r, f"{m}_{dev}")
        if r.ok:
            t = r.metrics().get("test", {})
            yield Measure("P07", f"{m}_{dev}:test_mcc", t.get("mcc"), "", ctx.tier)
            yield Measure("P07", f"{m}_{dev}:test_auc", t.get("auc_roc"), "", ctx.tier)
            if "SHAP analysis failed" in r.log:
                yield Finding("P07", f"shap_{m}_{dev}", "BUG", f"{m} {dev}: SHAP failed silently",
                              {"log": [w for w in r.log.splitlines() if "SHAP" in w][:3]}, r.repro, ctx.tier)
        yield _outcome("P07", f"model_{m}_{dev}", ctx, r, f"{m} {dev}")


@probe("P08", "perf", tiers=("smoke", "full"))
def full_run(ctx):
    """Production-like run: GPU, clusters, SHAP, --save-variants; then the cached rerun."""
    gpu = "gpu" in _devices(ctx)
    r = ctx.train("full_e2e", gpu=gpu, shap=True, trials=PERF_TRIALS[ctx.tier], cv=3, extra=["--save-variants"],
                  timeout=LIMIT[ctx.tier], reuse=False)
    yield from _stage_measures("P08", ctx, r, "e2e")
    yield _outcome("P08", "full_e2e", ctx, r, "end-to-end run with --save-variants")
    if not r.ok:
        return
    rotate_log(r.out, "run1")
    r2 = ctx.train("full_e2e", gpu=gpu, shap=True, trials=PERF_TRIALS[ctx.tier], cv=3, extra=["--save-variants"],
                   timeout=LIMIT[ctx.tier], fresh=False, reuse=False)
    yield from _stage_measures("P08", ctx, r2, "e2e_cached")
    hit = "Found existing filtered matrix" in r2.log
    yield Finding("P08", "full_cached_rerun", "OK" if r2.ok and hit else ("BUG" if not r2.ok else "WEAK"),
                  f"cached rerun: cache {'used' if hit else 'not used'}, {r2.wall / 60:.1f} min vs {r.wall / 60:.1f} min",
                  {"first": r.stages(), "second": r2.stages()}, r2.repro, ctx.tier)
