"""L01-L03: panfeed reader parity, malformed input, AF boundaries."""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import issparse

from common import Finding, Measure
from probes import probe
from reference import af_keep, read_panfeed


def _load(path, n_jobs=1, min_af=0.01, max_af=0.99):
    from bac_nortia.io.rtab_panfeed import load_rtab_panfeed
    t0 = time.perf_counter()
    X, feats, samples = load_rtab_panfeed(str(path), min_af=min_af, max_af=max_af, n_jobs=n_jobs)
    dt = time.perf_counter() - t0
    X = X.toarray() if issparse(X) else np.asarray(X)
    return X, list(feats), list(samples), dt


def _compare(X, feats, samples, names, ref_samples, M, keep):
    """Diff a loaded samples x features matrix against the oracle (features x samples)."""
    exp_feats = [names[i] for i in np.flatnonzero(keep)]
    diff = {}
    if sorted(samples) != sorted(ref_samples):
        diff["samples"] = f"{len(set(samples) ^ set(ref_samples))} sample names differ"
        return diff
    if feats != exp_feats:
        missing = sorted(set(exp_feats) - set(feats))[:5]
        extra = sorted(set(feats) - set(exp_feats))[:5]
        diff["features"] = {"got": len(feats), "expected": len(exp_feats), "missing": missing, "extra": extra,
                            "same_set_other_order": set(feats) == set(exp_feats)}
        common = [f for f in exp_feats if f in set(feats)]
    else:
        common = exp_feats
    col = {s: i for i, s in enumerate(ref_samples)}
    fi = {f: i for i, f in enumerate(feats)}
    ni = {f: i for i, f in enumerate(names)}
    got = X[:, [fi[f] for f in common]]
    exp = M[[ni[f] for f in common]][:, [col[s] for s in samples]].T
    bad = int((got != exp).sum())
    if bad:
        diff["values"] = f"{bad} of {got.size} cells differ"
    return diff


@probe("L01", "io", tiers=("smoke", "10k", "100k"))
def reader_parity(ctx):
    """Fast panfeed reader vs strict oracle (values, sample/feature order, AF set), all valid encodings."""
    names, samples, M = read_panfeed(ctx.variant)
    keep = af_keep(M, 0.01, 0.99)
    cases = [("serial", ctx.variant, 1), ("parallel", ctx.variant, ctx.n_jobs)]
    if (ctx.fixtures / "tier.tsv.gz").exists():
        cases += [("gzip", ctx.fixtures / "tier.tsv.gz", 1), ("crlf", ctx.fixtures / "crlf.tsv", 1),
                  ("perm_cols", ctx.fixtures / "perm_cols.tsv", ctx.n_jobs)]
    for label, path, nj in cases:
        try:
            X, feats, got_samples, dt = _load(path, nj)
        except Exception as e:
            yield Finding("L01", f"reader_{label}", "BUG", f"reader crashes on a valid {label} file",
                          {"error": repr(e)[:400], "path": str(path)}, f"load_rtab_panfeed({str(path)!r}, n_jobs={nj})",
                          ctx.tier)
            continue
        yield Measure("L01", f"read_{label}_s", dt, "s", ctx.tier, {"bytes": path.stat().st_size, "n_jobs": nj})
        diff = _compare(X, feats, got_samples, names, samples, M, keep)
        ok = not diff
        yield Finding("L01", f"reader_{label}", "OK" if ok else "BUG",
                      f"reader output {'matches' if ok else 'differs from'} the oracle ({label})",
                      {"diff": diff, "features": len(feats), "seconds": round(dt, 2)},
                      f"load_rtab_panfeed({str(path)!r}, n_jobs={nj})", ctx.tier)


# malformed fixtures: (file, must_be_correct_or_raise, description)
MALFORMED = [
    ("trailing_tab.tsv", True, "header ends with a tab"),
    ("empty_line.tsv", True, "an empty line in the body"),
    ("value2.tsv", False, "a cell with value 2"),
    ("neg1.tsv", False, "a cell with value -1"),
    ("ragged.tsv", False, "a row 5 values short"),
    ("dup_feature.tsv", False, "a pattern name twice with different values"),
    ("dup_sample.tsv", False, "a sample column twice with different values"),
]


@probe("L02", "io", tiers=("smoke", "10k"))
def malformed_input(ctx):
    """Malformed panfeed files must raise or load correctly; silent acceptance is a missing guard."""
    names, samples, M = read_panfeed(ctx.variant)
    keep = af_keep(M, 0.01, 0.99)
    info = ctx.fixture_info()["malformed"]
    _, _, _, t_clean = _load(ctx.variant, 1)
    for fname, benign, desc in MALFORMED:
        path = ctx.fx(fname)
        repro = f"load_rtab_panfeed({str(path)!r})"
        try:
            X, feats, got_samples, dt = _load(path, 1)
        except Exception as e:
            yield Finding("L02", f"malformed_{fname}", "OK", f"rejects {desc}", {"error": repr(e)[:300]}, repro, ctx.tier)
            continue
        ev = {"seconds": round(dt, 2), "clean_seconds": round(t_clean, 2), "features": len(feats),
              "samples": len(got_samples)}
        if benign:
            if "" in got_samples:
                # an empty sample name is harmless (alignment drops it) as long as the real columns are right
                rows = [i for i, s in enumerate(got_samples) if s != ""]
                ev["empty_sample_columns"] = len(got_samples) - len(rows)
                X, got_samples = X[rows], [got_samples[i] for i in rows]
            diff =_compare(X, feats, got_samples, names, samples, M, keep) if len(got_samples) == len(samples) \
                else {"samples": f"{len(got_samples)} samples vs {len(samples)}: {sorted(set(got_samples) - set(samples))[:3]}"}
            ev["diff"] = diff
            status = "OK" if not diff else "BUG"
            title = f"{desc}: {'loaded correctly' if not diff else 'silently loaded wrong data'}"
            if not diff and dt > 5 * max(t_clean, 0.5):
                status, title = "WEAK", f"{desc}: correct but {dt / max(t_clean, 1e-3):.0f}x slower (slow path)"
            yield Finding("L02", f"malformed_{fname}", status, title, ev, repro, ctx.tier)
            continue
        # invalid input accepted: describe what it turned into
        stem = fname.split(".")[0]
        if stem in ("value2", "neg1"):
            feat, samp = info[stem]
            if feat in feats:
                ev["loaded_value"] = int(X[got_samples.index(samp), feats.index(feat)])
            ev["feature_kept"] = feat in feats
        elif stem == "ragged":
            feat = info["ragged"]
            ev["feature_kept"] = feat in feats
            if feat in feats:
                ev["ones_in_row"] = int(X[:, feats.index(feat)].sum())
        elif stem == "dup_feature":
            ev["copies_loaded"] = feats.count(info["dup_feature"][0])
        elif stem == "dup_sample":
            ev["copies_loaded"] = got_samples.count(info["dup_sample"][0])
        yield Finding("L02", f"malformed_{fname}", "WEAK", f"accepts {desc} without an error", ev, repro, ctx.tier)


@probe("L03", "io", tiers=("smoke", "10k"))
def af_boundaries(ctx):
    """AF cut-offs that land exactly on a sample count, against an exact-rational oracle."""
    info = ctx.fixture_info()["af_boundary"]
    path = ctx.fx("af_boundary.tsv")
    names, samples, M = read_panfeed(path)
    for cut in info["cuts"]:
        lo, hi = cut, round(1 - cut, 10)
        X, feats, _, _ = _load(path, 1, lo, hi)
        exp = [names[i] for i in np.flatnonzero(af_keep(M, lo, hi))]
        eng = {n: r for n, r in info["rows"].items() if r["cut"] == cut}
        wrong = {n: r["tag"] for n, r in eng.items() if (n in feats) != (n in exp)}
        mism = len(set(feats) ^ set(exp))
        yield Finding("L03", f"af_cut_{cut}", "OK" if not mism else "BUG",
                      f"AF filter [{lo}, {hi}] {'matches' if not mism else 'disagrees with'} exact arithmetic",
                      {"n": info["n"], "mismatched_features": mism, "engineered_wrong": wrong},
                      f"load_rtab_panfeed({str(path)!r}, min_af={lo}, max_af={hi})", ctx.tier)
    # which samples define AF: the whole variant file, not the phenotyped/aligned ones
    import pandas as pd
    ph = pd.read_csv(ctx.phenotype, sep="\t", dtype=str)
    n_ph = int(ph.iloc[:, 0].isin(set(read_panfeed(ctx.variant, max_rows=0)[1])).sum())
    yield Finding("L03", "af_population", "NOTE",
                  "AF is computed over every sample in the variant file (incl. unphenotyped and test samples)",
                  {"samples_in_variant_file": ctx.info["n_samples"], "phenotyped_in_file": n_ph}, "", ctx.tier)
