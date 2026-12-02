"""Shared harness: paths, findings, CLI runs with wall/peak-RSS capture, log and output parsing."""

from __future__ import annotations

import errno
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("BENCH_WORK", REPO / "bench_work"))
STATUSES = ("BUG", "WEAK", "NOTE", "OK", "SKIP", "ERROR")
GNU_TIME = "/usr/bin/time" if Path("/usr/bin/time").exists() else None
TIMEOUT_RC = -9
BASE_MODEL = "catboost"  # bac-nortia's default model; baseline runs use it


@dataclass
class Finding:
    """One probe outcome; `check` identifies it across tiers/seeds so the report can count repeats."""
    probe: str
    check: str
    status: str
    title: str
    evidence: dict = field(default_factory=dict)
    repro: str = ""
    tier: str = ""
    seed: int | None = None

    def __post_init__(self):
        assert self.status in STATUSES, self.status


@dataclass
class Measure:
    """A performance number for the report tables."""
    probe: str
    name: str
    value: float | None
    unit: str
    tier: str = ""
    extra: dict = field(default_factory=dict)


def cli_env() -> dict:
    env = os.environ.copy()
    paths = [str(REPO / "src"), str(REPO / "pylib"), str(REPO)]
    env["PYTHONPATH"] = os.pathsep.join(paths + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def shell(cmd: list) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


# ---------------------------------------------------------------- process runs

@dataclass
class Run:
    name: str
    out: Path
    cmd: list
    rc: int
    wall: float
    peak_rss_gb: float | None
    tail: str = ""

    @property
    def ok(self) -> bool:
        return self.rc == 0

    @property
    def timed_out(self) -> bool:
        return self.rc == TIMEOUT_RC

    @property
    def repro(self) -> str:
        c = list(self.cmd)
        if "bac_nortia" in c:
            c = ["bac-nortia"] + c[c.index("bac_nortia") + 1:]
        return shell(c)

    @property
    def log(self) -> str:
        for f in ("pipeline.log", "bench_stdout.txt"):
            p = self.out / f
            if p.exists():
                return p.read_text(errors="replace")
        return ""

    @property
    def output(self) -> str:
        p = self.out / "bench_stdout.txt"
        return p.read_text(errors="replace") if p.exists() else ""

    def stages(self) -> dict:
        return parse_stages(self.log)

    def memory(self) -> dict:
        return parse_memory(self.log)

    def metrics(self) -> dict:
        return read_metrics(self.out / "metrics.tsv")

    def preds(self, split: str) -> pd.DataFrame:
        return pd.read_csv(self.out / f"predictions_{split}.tsv", sep="\t", dtype={"sample": str})

    def meta(self) -> dict:
        return json.loads((self.out / "training_metadata.json").read_text())

    def best_params(self) -> dict:
        p = self.out / "best_params.tsv"
        return pd.read_csv(p, sep="\t").iloc[0].to_dict() if p.exists() else {}

    def summary(self) -> dict:
        return {"rc": self.rc, "wall_s": round(self.wall, 1), "peak_rss_gb": self.peak_rss_gb,
                "out": str(self.out)}


def _peak_rss(time_file: Path) -> float | None:
    if not time_file.exists():
        return None
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_file.read_text(errors="replace"))
    return round(int(m.group(1)) / (1 << 20), 3) if m else None


def rotate_log(out: Path, tag: str) -> None:
    """pipeline.log is appended across reruns into one output dir; move it so the next run's log stands alone."""
    p = Path(out) / "pipeline.log"
    if p.exists():
        p.rename(p.with_name(f"pipeline.{tag}.log"))


def run_cmd(name: str, cmd: list, out: Path, timeout: float | None = None, fresh: bool = True,
            reuse: bool = True, env: dict | None = None) -> Run:
    """Run cmd with its output in out/; reuse a finished identical run unless reuse=False."""
    import fcntl

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # concurrent probe jobs may ask for the same baseline run: the second one waits and reuses it
    # lockf (POSIX) locks are honoured across NFS clients, flock ones may not be
    with open(str(out) + ".lock", "w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        for attempt in range(4):
            try:
                return _run_locked(name, [str(c) for c in cmd], out, timeout, fresh, reuse, env)
            except OSError as e:
                if e.errno != errno.ESTALE or attempt == 3:
                    raise
                time.sleep(15)


def _run_locked(name, cmd, out, timeout, fresh, reuse, env) -> Run:
    marker = out / "bench_run.json"
    if reuse and marker.exists():
        saved = json.loads(marker.read_text())
        if saved["cmd"] == cmd:
            return Run(name, out, cmd, saved["rc"], saved["wall"], saved["peak_rss_gb"], saved.get("tail", ""))
    if fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    time_file = out / "bench_time.txt"
    full = ([GNU_TIME, "-v", "-o", str(time_file)] if GNU_TIME else []) + cmd
    t0 = time.monotonic()
    with open(out / "bench_stdout.txt", "wb") as log:
        proc = subprocess.Popen(full, stdout=log, stderr=subprocess.STDOUT, env=env or cli_env(),
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = TIMEOUT_RC
    wall = time.monotonic() - t0
    text = (out / "bench_stdout.txt").read_text(errors="replace")
    tail = "\n".join(text.strip().splitlines()[-15:])
    if GNU_TIME and rc not in (0, TIMEOUT_RC):
        # GNU time reports the child's status itself
        m = re.search(r"Command exited with non-zero status (\d+)", time_file.read_text(errors="replace")
                      if time_file.exists() else "")
        rc = int(m.group(1)) if m else rc
    run = Run(name, out, cmd, rc, wall, _peak_rss(time_file), tail)
    marker.write_text(json.dumps({"cmd": cmd, "rc": rc, "wall": wall, "peak_rss_gb": run.peak_rss_gb,
                                  "tail": tail, "finished": datetime.now().isoformat()}))
    return run


def run_py(name: str, script: str, out: Path, args: list = (), timeout: float | None = None,
           reuse: bool = True) -> tuple[Run, dict | None]:
    """Run a python snippet in a fresh process; it reports by printing one JSON line starting with RESULT=."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out.parent / f"{out.name}.py"
    path.write_text(script)
    run = run_cmd(name, [sys.executable, path, *args], out, timeout=timeout, reuse=reuse)
    result = None
    for line in run.output.splitlines():
        if line.startswith("RESULT="):
            result = json.loads(line[len("RESULT="):])
    return run, result


# ---------------------------------------------------------------- log parsing

_TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) \[(\w+)\] ([\w.]+): (.*)$")

# (stage, start marker, end marker): durations come from pipeline.log timestamps
STAGES = [
    ("read_af", r"Loading variant:", r"Common samples across all inputs"),
    ("cache_load", r"Found existing filtered matrix", r"Memory after loading"),
    ("split", r"Common samples across all inputs|Loading clusters", r"Memory after loading"),
    ("correlation", r"Correlation filtering \(threshold", r"After correlation filtering"),
    ("save_variants", r"After correlation filtering", r"Filtered matrix saved"),
    ("tuning", r"Tuning \w+ with", r"Memory after tuning"),
    ("final_fit", r"Fitting the best model", r"Memory after the final fit"),
    ("evaluate", r"Memory after the final fit", r"Memory after evaluation"),
    ("shap", r"Computing SHAP values", r"Memory after SHAP"),
    ("save", r"Memory after (SHAP|evaluation)", r"Pipeline complete"),
]


def log_events(text: str) -> list[tuple[datetime, str, str, str]]:
    events = []
    for line in text.splitlines():
        m = _TS.match(line)
        if m:
            events.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f"), m.group(2), m.group(3), m.group(4)))
    return events


def parse_stages(text: str) -> dict:
    ev = log_events(text)
    if not ev:
        return {}
    out = {}
    for stage, start, end in STAGES:
        t0 = next((t for t, _, _, msg in ev if re.search(start, msg)), None)
        if t0 is None:
            continue
        t1 = next((t for t, _, _, msg in ev if t >= t0 and re.search(end, msg)), None)
        if t1 is not None:
            out[stage] = (t1 - t0).total_seconds()
    out["total"] = (ev[-1][0] - ev[0][0]).total_seconds()
    return out


def parse_memory(text: str) -> dict:
    mem = {}
    for _, _, _, msg in log_events(text):
        m = re.match(r"Memory after (.+?): (?:RSS ([\d.]+) GB, )?peak ([\d.]+) GB", msg)
        if m:
            mem[m.group(1)] = {"rss_gb": float(m.group(2)) if m.group(2) else None, "peak_gb": float(m.group(3))}
    return mem


def warnings_in(text: str) -> list[str]:
    return [f"{lg}: {msg}" for _, lvl, lg, msg in log_events(text) if lvl in ("WARNING", "ERROR")]


def read_metrics(path: Path) -> dict:
    if not Path(path).exists():
        return {}
    df = pd.read_csv(path, sep="\t")
    out: dict = {}
    for split, metric, value in df.itertuples(index=False):
        out.setdefault(split, {})[metric] = float(value)
    return out


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"sample": str, "feature": str})


# ---------------------------------------------------------------- tier context

TIER_SETTINGS = {
    # tuning budget per logic run; perf probes set their own
    "smoke": {"trials": 2, "cv": 2, "n_jobs": 2},
    "10k": {"trials": 5, "cv": 3, "n_jobs": 8},
    "100k": {"trials": 5, "cv": 3, "n_jobs": 16},
    "1M": {"trials": 10, "cv": 3, "n_jobs": 32},
    "full": {"trials": 20, "cv": 3, "n_jobs": 32},
}
TIERS = list(TIER_SETTINGS)


class Ctx:
    """Everything a probe needs for one tier: data paths, run dirs and CLI wrappers."""

    def __init__(self, tier: str, gpu: bool | None = None, n_jobs: int | None = None):
        self.tier = tier
        self.data = WORK / "data" / tier
        info_path = self.data / "tier.json"
        if not info_path.exists():
            raise SystemExit(f"{info_path} missing: run prepare_data.py --tier {tier} first")
        self.info = json.loads(info_path.read_text())
        self.variant = Path(self.info["variant"])
        self.phenotype = Path(self.info["phenotype"])
        self.pheno_col = self.info["pheno_col"]
        self.clusters = Path(self.info["clusters"])
        self.fixtures = self.data / "fixtures"
        self.runs = WORK / "runs" / tier
        self.scratch = WORK / "scratch" / tier
        s = TIER_SETTINGS[tier]
        self.trials, self.cv = s["trials"], s["cv"]
        self.n_jobs = n_jobs or s["n_jobs"]
        self.gpu = detect_gpu() if gpu is None else gpu

    def fx(self, name: str) -> Path:
        p = self.fixtures / name
        if not p.exists():
            raise FileNotFoundError(f"fixture {p} missing (prepare_data.py builds fixtures for smoke/10k/100k)")
        return p

    def fixture_info(self) -> dict:
        return json.loads(self.fx("fixtures.json").read_text())

    def train(self, name: str, *, model: str = BASE_MODEL, seed: int | None = 1, variant=None, phenotype=None,
              pheno_col: str | None = None, clusters="default", shap: bool = False, gpu: bool = False,
              trials: int | None = None, cv: int | None = None, n_jobs: int | None = None, extra: list = (),
              config: dict | None = None, fresh: bool = True, reuse: bool = True, timeout: float | None = None,
              profile: bool = False, out: Path | None = None) -> Run:
        out = Path(out) if out else self.runs / name
        variants = variant if isinstance(variant, list) else [variant or self.variant]
        cmd = [sys.executable] + (["-m", "cProfile", "-o", str(out) + ".pstats"] if profile else []) + \
              ["-m", "bac_nortia", "train", "--phenotype", phenotype or self.phenotype,
               "--phenotype-column", pheno_col or self.pheno_col]
        for v in variants:
            cmd += ["--variant", v if str(v).count(":") and not Path(str(v)).exists() else f"panfeed:{v}"]
        cmd += ["--model", model, "--n-optuna-trials", trials if trials is not None else self.trials,
                "--cv-folds", cv or self.cv, "--n-jobs", n_jobs or self.n_jobs,
                "--use-gpu" if gpu else "--no-use-gpu", "--output-dir", out]
        if seed is not None:
            cmd += ["--random-seed", seed]
        if clusters == "default":
            clusters = self.clusters
        if clusters:
            cmd += ["--clusters", clusters]
        if not shap:
            cmd += ["--no-shap"]
        if config:
            import yaml
            cfg = out.parent / f"{out.name}.config.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump(config))
            cmd += ["--config", cfg]
        cmd += list(extra)
        return run_cmd(name, cmd, out, timeout=timeout, fresh=fresh, reuse=reuse)

    def predict(self, name: str, model_dir: Path, variant: Path, allow_missing: bool = False,
                timeout: float | None = None, reuse: bool = True) -> Run:
        out = self.runs / name
        cmd = [sys.executable, "-m", "bac_nortia", "predict", "--model-path", model_dir,
               "--variant", f"panfeed:{variant}", "--output", out / "predictions.tsv"]
        if allow_missing:
            cmd.append("--allow-missing-variants")
        return run_cmd(name, cmd, out, timeout=timeout, reuse=reuse)


_GPU = None


def detect_gpu() -> bool:
    global _GPU
    if _GPU is None:
        try:
            import torch
            _GPU = bool(torch.cuda.is_available())
        except Exception:
            _GPU = False
    return _GPU


def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def auc_null_sd(n_pos: int, n_neg: int) -> float:
    """Hanley-McNeil SD of the AUC under H0 (AUC = 0.5)."""
    return float(np.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg)))
