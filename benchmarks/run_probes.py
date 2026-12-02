"""Run benchmark probes for one tier; results go to $BENCH_WORK/results/<tier>/<probe>.jsonl.

    python benchmarks/run_probes.py --tier 10k --groups io,split
    python benchmarks/run_probes.py --tier 100k --only P01,P03 --devices gpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import WORK, Ctx, Finding, Measure  # noqa: E402
from probes import load_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True)
    ap.add_argument("--groups", help="comma list: io,split,model,corr,shap,perf")
    ap.add_argument("--only", help="comma list of probe ids")
    ap.add_argument("--skip", default="", help="comma list of probe ids")
    ap.add_argument("--devices", default="cpu,gpu", help="cpu, gpu or cpu,gpu (perf probes)")
    ap.add_argument("--n-jobs", type=int)
    a = ap.parse_args()
    os.environ["BENCH_DEVICES"] = a.devices
    probes = load_all()
    ctx = Ctx(a.tier, gpu=None if "gpu" in a.devices else False, n_jobs=a.n_jobs)
    sel = [pid for pid in sorted(probes)
           if (not a.only or pid in a.only.split(","))
           and (not a.groups or probes[pid]["group"] in a.groups.split(","))
           and pid not in a.skip.split(",")
           and a.tier in probes[pid]["tiers"]]
    out_dir = WORK / "results" / a.tier
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"tier {a.tier}: probes {sel}; gpu={ctx.gpu}; work={WORK}", flush=True)
    for pid in sel:
        path = out_dir / f"{pid}{'_' + a.devices.replace(',', '+') if probes[pid]['group'] == 'perf' else ''}.jsonl"
        t0 = time.time()
        print(f"== {pid}: {probes[pid]['title'].strip().splitlines()[0]}", flush=True)
        with open(path, "w") as f:
            def emit(obj):
                kind = "finding" if isinstance(obj, Finding) else "measure"
                if isinstance(obj, Finding):
                    obj.tier = obj.tier or a.tier
                    print(f"   [{obj.status}] {obj.check}: {obj.title}", flush=True)
                f.write(json.dumps({"kind": kind, **asdict(obj)}, default=str) + "\n")
                f.flush()
            try:
                for obj in probes[pid]["fn"](ctx):
                    if isinstance(obj, (Finding, Measure)):
                        emit(obj)
            except Exception as e:
                tb = traceback.format_exc()
                print(tb, flush=True)
                emit(Finding(pid, "harness_error", "ERROR", f"probe crashed: {e!r}"[:300],
                             {"traceback": tb[-3000:]}, "", a.tier))
        print(f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
