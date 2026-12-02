# bac-nortia benchmark & weak-point suite

This suite stresses the pipeline on the real `test_input/` data. It looks for logic errors
and performance limits, and it is kept out of the normal `pytest` run.

## Bug bar

The probes are aggressive, but the verdicts are conservative:

| verdict | meaning |
|---|---|
| **BUG** | Clearly wrong and reproduced. It needs one of: an oracle or invariant that disagrees, a silently wrong result, or a crash on valid input. It must also be seen in two or more tier/seed contexts, or confirmed by hand in `triage.json`. |
| **BUG?** | A BUG outcome seen only once. It needs triage. |
| **WEAK** | Missing guard on odd input, misleading output, optimistic metrics, or slowness. |
| **NOTE** | A design property worth knowing, such as order-dependent filtering or unseeded defaults. |

A **performance BUG** means a crash, OOM or timeout on a realistic tier (1M or full).
Superlinear growth or a high memory multiple counts as WEAK.

## Data

`prepare_data.py` reads `test_input/` and writes everything to `$BENCH_WORK/data/`:

- **Tiers:** `test_input/hashes_to_patterns.tsv` (5,737 samples, about 3.3M patterns) is
  stride-sampled into the 10k, 100k and 1M tiers. Each smaller tier is a subset of the
  larger ones. The full tier is the file itself.
- **Phenotype:** `phenotypes_CIP.tsv`, column `CIP`.
- **Groups:** `lineages_mlst.txt` (MLST, no header) is passed as `--clusters`.
- **Fixtures** (10k and smoke tiers), built from the tier file:
  - re-encodings: gzip, CRLF line endings, permuted columns, reversed rows;
  - malformed files;
  - AF-boundary rows;
  - numeric sample IDs;
  - cluster-file variants;
  - permuted, NaN and planted-signal phenotypes.

## Probes

| id | what it checks |
|---|---|
| L01-L03 | Reader parity with a strict oracle; malformed input; exact AF cut-offs |
| L04 | Alignment invariance; numeric and zero-padded sample IDs; NaN phenotypes |
| L05 | No MLST lineage shared across train/val/test; split sizes; cluster-file variants |
| L06 | Permuted labels give chance-level test AUC |
| L07, L08 | Same-seed determinism, `n_jobs` effects, seed propagation to the split, Optuna and every model |
| L09 | `predict` reproduces training predictions for the full cohort, test-only, single-sample, reordered and constant-feature cohorts |
| L10 | Correlation filter against a brute-force greedy oracle; chunk size; GPU; consistency of the cluster map; fitted on train only |
| L11 | The `--save-variants` cache reproduces results and is refreshed when the seed changes |
| L12 | Every tuned hyperparameter changes the model |
| L13, L18 | Planted-signal recovery and SHAP for every model (expand and representative): outputs, TreeSHAP additivity, importance file, duplicate expansion, determinism |
| L14 | Continuous phenotype: train, SHAP and predict for every model |
| L15-L17 | Validation/test optimism; edge settings; CLI help and logging |
| P01-P08 | Per-stage time and RSS; reader throughput and memory; correlation filter scaling; cProfile hotspots; prediction cost; KernelSHAP cost; model comparison; full 36 GB run with cache |

## Running (hzi)

```bash
cd /vol/projects/amasoni/bac-nortia-devtest
bash benchmarks/slurm/submit_all.sh              # prep, then logic, SHAP and perf jobs
squeue -u $USER; ls $BENCH_WORK/logs              # progress
source benchmarks/env.sh && python benchmarks/report.py   # -> $BENCH_WORK/REPORT.md
```

`env.sh` activates the `general` conda env and handles its two traps:
- It puts this repo's `src` first on `PYTHONPATH`, because the env has another bac-nortia
  installed.
- It puts the env's `lib` first on `LD_LIBRARY_PATH`, because torch otherwise picks up the
  system libstdc++.

**Single probes:**

```bash
python benchmarks/run_probes.py --tier 10k --only L09
```

**Local harness check** (minutes, no cluster):

```bash
BENCH_WORK=/tmp/bw python benchmarks/prepare_data.py smoke
BENCH_WORK=/tmp/bw python benchmarks/run_probes.py --tier smoke --devices cpu
```

**Reruns:** runs are cached by command line in `$BENCH_WORK/runs/<tier>/<name>/bench_run.json`.
To force a rerun, delete that directory.
