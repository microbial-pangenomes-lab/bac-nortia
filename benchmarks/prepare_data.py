"""Build benchmark tiers (stride-sampled from test_input/) and adversarial fixtures.

    python benchmarks/prepare_data.py tiers            # 10k/100k/1M tiers + full, one pass over the 36 GB file
    python benchmarks/prepare_data.py smoke            # tier from tests/data (minutes, for harness checks)
    python benchmarks/prepare_data.py fixtures --tier 10k [--planted-only]
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, WORK  # noqa: E402
from reference import af_keep, read_panfeed  # noqa: E402

TEST_INPUT = REPO / "test_input"
REAL = {"variant": TEST_INPUT / "hashes_to_patterns.tsv", "phenotype": TEST_INPUT / "phenotypes_CIP.tsv",
        "pheno_col": "CIP", "clusters": TEST_INPUT / "lineages_mlst.txt"}
SMOKE = {"variant": REPO / "tests/data/hashes_to_patterns.tsv", "phenotype": REPO / "tests/data/data.tsv",
         "pheno_col": "phenotype", "clusters": REPO / "tests/data/clusters.txt"}
TIER_ROWS = {"1M": 1_000_000, "100k": 100_000, "10k": 10_000}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_info(tier: str, variant: Path, base: dict, **extra):
    d = WORK / "data" / tier
    d.mkdir(parents=True, exist_ok=True)
    with open(variant, "rb") as f:
        n_samples = len(f.readline().rstrip(b"\n").split(b"\t")) - 1
    info = {"tier": tier, "variant": str(variant), "phenotype": str(base["phenotype"]),
            "pheno_col": base["pheno_col"], "clusters": str(base["clusters"]),
            "bytes": variant.stat().st_size, "n_samples": n_samples, **extra}
    (d / "tier.json").write_text(json.dumps(info, indent=1))
    log(f"{tier}: {info}")


def make_tiers():
    src = REAL["variant"]
    log(f"counting rows of {src} ({src.stat().st_size / 1e9:.1f} GB)")
    n_rows = int(subprocess.check_output(["wc", "-l", str(src)]).split()[0]) - 1
    s1 = max(1, n_rows // TIER_ROWS["1M"])
    strides = {"1M": s1, "100k": s1 * 10, "10k": s1 * 100}
    log(f"{n_rows} rows; strides {strides}")
    paths = {t: WORK / "data" / t / f"panfeed_{t}.tsv" for t in strides}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    outs = {t: open(p, "wb", buffering=1 << 24) for t, p in paths.items()}
    counts = dict.fromkeys(strides, 0)
    t0 = time.time()
    with open(src, "rb", buffering=1 << 26) as f:
        header = f.readline()
        for o in outs.values():
            o.write(header)
        for i, line in enumerate(f):
            if i % s1:
                continue
            for t, s in strides.items():
                if i % s == 0:
                    outs[t].write(line)
                    counts[t] += 1
            if i % (s1 * 200_000) == 0 and i:
                log(f"  row {i}/{n_rows} ({(time.time() - t0) / 60:.1f} min)")
    for o in outs.values():
        o.close()
    for t, p in paths.items():
        write_info(t, p, REAL, n_rows=counts[t], stride=strides[t], source_rows=n_rows)
    write_info("full", src, REAL, n_rows=n_rows, stride=1, source_rows=n_rows)


def _load_pheno(base: dict, samples: list[str]) -> pd.Series:
    df = pd.read_csv(base["phenotype"], sep="\t", dtype=str)
    s = df.set_index(df.columns[0])[base["pheno_col"]].astype(float)
    return s[s.index.isin(set(samples))]


def _rowbytes(name: str, row: np.ndarray) -> bytes:
    return name.encode() + b"\t" + b"\t".join(str(v).encode() for v in row.tolist())


def _fast_row(name: str, row: np.ndarray) -> bytes:
    buf = np.full(2 * len(row) - 1, ord("\t"), np.uint8)
    buf[0::2] = row.astype(np.uint8) + ord("0")
    return name.encode() + b"\t" + buf.tobytes()


def _write_lines(path: Path, lines: list[bytes], sep: bytes = b"\n"):
    with open(path, "wb") as f:
        f.write(sep.join(lines) + sep)


def _write_matrix(path: Path, names, samples, M, header_suffix=b""):
    lines = [b"hashed_pattern\t" + "\t".join(samples).encode() + header_suffix]
    lines += [_fast_row(n, r) for n, r in zip(names, M)]
    _write_lines(path, lines)


def _write_pheno(path: Path, col: str, index, values):
    with open(path, "w") as f:
        f.write(f"strain\t{col}\n")
        for s, v in zip(index, values):
            f.write(f"{s}\t{'' if pd.isna(v) else (int(v) if float(v).is_integer() else v)}\n")


def make_fixtures(tier: str, planted_only: bool = False, n_planted: int | None = None):
    info = json.loads((WORK / "data" / tier / "tier.json").read_text())
    base = {"phenotype": Path(info["phenotype"]), "pheno_col": info["pheno_col"], "clusters": Path(info["clusters"])}
    src = Path(info["variant"])
    fx = WORK / "data" / tier / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    log(f"reading {src}")
    names, samples, M = read_panfeed(src)
    n = len(samples)
    col = base["pheno_col"]
    pheno = _load_pheno(base, samples)
    meta: dict = {"tier": tier, "n_features": len(names), "n_samples": n}
    keep = af_keep(M, 0.01, 0.99)
    af = M.sum(1) / n

    # ---- planted signal: binary and continuous targets from known patterns
    n_planted = n_planted or (3 if n < 200 else 20)
    cand = np.flatnonzero(keep & (af >= 0.1) & (af <= 0.45))
    rng.shuffle(cand)
    si = {s: i for i, s in enumerate(samples)}
    Xs = M[:, [si[s] for s in pheno.index]].astype(np.float64)
    chosen: list[int] = []
    for c in cand:
        if len(chosen) == n_planted:
            break
        if chosen:
            r = np.corrcoef(np.vstack([Xs[c], Xs[chosen]]))[0, 1:]
            if np.nanmax(np.abs(r)) > 0.3:
                continue
        chosen.append(int(c))
    w = rng.uniform(1, 2, len(chosen)) * rng.choice([-1, 1], len(chosen))
    score = w @ Xs[chosen]
    score = (score - score.mean()) / score.std()
    noisy = score + rng.normal(0, 0.25, score.size)
    y_bin = (noisy >= np.quantile(noisy, 0.8)).astype(int)
    y_cont = score + rng.normal(0, 0.2, score.size)
    _write_pheno(fx / "pheno_planted_bin.tsv", col, pheno.index, y_bin)
    _write_pheno(fx / "pheno_planted_cont.tsv", col, pheno.index, np.round(y_cont, 5))
    # exact copies placed first so the correlation filter keeps the copy and drops the planted original
    n_dup = min(5, len(chosen))
    dup_names = [f"DUP_{names[c]}" for c in chosen[:n_dup]]
    lines = [b"hashed_pattern\t" + "\t".join(samples).encode()]
    lines += [_fast_row(d, M[c]) for d, c in zip(dup_names, chosen[:n_dup])]
    lines += [_fast_row(nm, r) for nm, r in zip(names, M)]
    _write_lines(fx / "planted.tsv", lines)
    meta["planted"] = {"features": [names[c] for c in chosen], "weights": w.round(4).tolist(),
                       "duplicates": dict(zip(dup_names, [names[c] for c in chosen[:n_dup]])),
                       "positives": int(y_bin.sum())}
    log(f"planted {len(chosen)} features, {n_dup} duplicated")
    if planted_only:
        (fx / "fixtures.json").write_text(json.dumps(meta, indent=1))
        return

    raw = src.read_bytes().split(b"\n")
    if raw[-1] == b"":
        raw.pop()
    header, body = raw[0], raw[1:]
    kept_rows = np.flatnonzero(keep)
    r_val = int(kept_rows[len(kept_rows) // 3])
    r_neg = int(kept_rows[len(kept_rows) // 2])
    r_rag = int(kept_rows[2 * len(kept_rows) // 3])
    r_dup, r_dup_src = int(kept_rows[len(kept_rows) // 4]), int(kept_rows[len(kept_rows) // 5])

    # ---- valid re-encodings: results must be identical to the tier file
    perm = rng.permutation(n)
    _write_matrix(fx / "perm_cols.tsv", names, [samples[i] for i in perm], M[:, perm])
    with open(src, "rb") as fi, gzip.open(fx / "tier.tsv.gz", "wb", compresslevel=3) as fo:
        shutil.copyfileobj(fi, fo, 1 << 24)
    _write_lines(fx / "crlf.tsv", raw, b"\r\n")
    rev = [header] + body[::-1]
    _write_lines(fx / "rows_reversed.tsv", rev)

    # ---- malformed inputs: must raise or give the right answer
    _write_lines(fx / "trailing_tab.tsv", [header + b"\t"] + body)
    mid = len(body) // 2
    _write_lines(fx / "empty_line.tsv", [header] + body[:mid] + [b""] + body[mid:])

    def edit(row, value):
        r = M[row].copy().astype(np.int16)
        j = int(np.flatnonzero(r == 0)[0])
        r[j] = value
        out = list(body)
        out[row] = _rowbytes(names[row], r)
        return out, j

    b2, j2 = edit(r_val, 2)
    _write_lines(fx / "value2.tsv", [header] + b2)
    bn, jn = edit(r_neg, -1)
    _write_lines(fx / "neg1.tsv", [header] + bn)
    rag = list(body)
    rag[r_rag] = b"\t".join(body[r_rag].split(b"\t")[:-5])
    _write_lines(fx / "ragged.tsv", [header] + rag)
    _write_lines(fx / "dup_feature.tsv", [header] + body + [_fast_row(names[r_dup], M[r_dup_src])])
    dup_col = M[:, 1:2]
    _write_matrix(fx / "dup_sample.tsv", names, samples + [samples[0]], np.hstack([M, dup_col]))
    meta["malformed"] = {"value2": [names[r_val], samples[j2]], "neg1": [names[r_neg], samples[jn]],
                         "ragged": names[r_rag], "dup_feature": [names[r_dup], names[r_dup_src]],
                         "dup_sample": [samples[0], samples[1]], "empty_line_after": names[mid - 1]}

    # ---- AF boundary: n divisible by 100 so cut-offs like 0.01 are exact sample counts
    n_af = n - n % 100 if n >= 100 else n - n % 10
    A = M[:, :n_af].copy()
    k = {0.01: n_af // 100, 0.02: n_af // 50, 0.05: n_af // 20, 0.1: n_af // 10}
    eng = {}
    rows = iter(range(len(names)))
    for cut, kk in k.items():
        for s_target, tag in ((kk, "at_min"), (kk - 1, "below_min"), (n_af - kk, "at_max"), (n_af - kk + 1, "above_max")):
            if s_target <= 0 or s_target >= n_af:
                continue
            r = next(rows)
            A[r] = 0
            A[r, rng.choice(n_af, s_target, replace=False)] = 1
            eng[names[r]] = {"cut": cut, "sum": int(s_target), "tag": tag}
    _write_matrix(fx / "af_boundary.tsv", names, samples[:n_af], A)
    meta["af_boundary"] = {"n": n_af, "cuts": list(k), "rows": eng}

    # ---- sample names and cluster files
    for kind, fmt in (("pad", "{:06d}"), ("plain", "{:d}")):
        d = fx / f"numeric_{kind}"
        d.mkdir(exist_ok=True)
        mapping = {s: fmt.format(i + 1) for i, s in enumerate(samples)}
        _write_lines(d / "variants.tsv", [b"hashed_pattern\t" + "\t".join(mapping[s] for s in samples).encode()] + body)
        _write_pheno(d / "pheno.tsv", col, [mapping[s] for s in pheno.index], pheno.values)
        with open(base["clusters"]) as fi, open(d / "clusters.txt", "w") as fo:
            for line in fi:
                p = line.rstrip("\n").split("\t")
                if p[0] in mapping:
                    fo.write(f"{mapping[p[0]]}\t{p[1]}\n")
    clines = Path(base["clusters"]).read_text().splitlines()
    (fx / "clusters_header.txt").write_text("strain\tlineage\n" + "\n".join(clines) + "\n")
    drop = set(rng.choice(len(clines), max(1, len(clines) // 10), replace=False).tolist())
    (fx / "clusters_missing.txt").write_text("\n".join(l for i, l in enumerate(clines) if i not in drop) + "\n")

    # ---- phenotypes
    for s in (1, 2, 3):
        _write_pheno(fx / f"pheno_perm{s}.tsv", col, pheno.index, np.random.default_rng(s).permutation(pheno.values))
    nan = pheno.values.astype(float).copy()
    nan[rng.choice(len(nan), max(1, len(nan) // 20), replace=False)] = np.nan
    _write_pheno(fx / "pheno_nan.tsv", col, pheno.index, nan)
    _write_pheno(fx / "pheno.tsv", col, pheno.index, pheno.values)
    rows_perm = rng.permutation(len(pheno))
    _write_pheno(fx / "pheno_rows_perm.tsv", col, pheno.index[rows_perm], pheno.values[rows_perm])
    (fx / "fixtures.json").write_text(json.dumps(meta, indent=1))
    log(f"fixtures written to {fx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tiers", "smoke", "fixtures"])
    ap.add_argument("--tier")
    ap.add_argument("--planted-only", action="store_true")
    a = ap.parse_args()
    if a.what == "tiers":
        make_tiers()
    elif a.what == "smoke":
        write_info("smoke", SMOKE["variant"], SMOKE, n_rows=sum(1 for _ in open(SMOKE["variant"])) - 1, stride=1)
        make_fixtures("smoke")
    else:
        make_fixtures(a.tier, planted_only=a.planted_only)


if __name__ == "__main__":
    main()
