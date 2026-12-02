#!/bin/bash
# Submit the whole benchmark on hzi. Usage: bash benchmarks/slurm/submit_all.sh [--skip-prep]
# Logs land in $BENCH_WORK/logs; results in $BENCH_WORK/results; run `python benchmarks/report.py` at the end.
set -euo pipefail
export REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export BENCH_WORK="${BENCH_WORK:-/vol/projects/amasoni/bac-nortia-bench}"
mkdir -p "$BENCH_WORK/logs" && cd "$BENCH_WORK/logs"
S="$REPO/benchmarks/slurm"
dep=""
if [ "${1:-}" != "--skip-prep" ]; then
    prep=$(sbatch --parsable "$S/prep.sbatch")
    dep="--dependency=afterok:$prep"
    echo "prep $prep"
fi
sub() {  # name tier args partition cpus mem time [gres]
    local extra=""; [ -n "${8:-}" ] && extra="--gres=$8"
    # TIER/ARGS go through the environment: --export=VAR=value would split ARGS at its commas
    TIER="$2" ARGS="$3" sbatch --parsable $dep --job-name="bn-$1" --partition="$4" --cpus-per-task="$5" --mem="$6" \
        --time="$7" $extra --export=ALL "$S/probes.sbatch"
}
# logic probes (CPU): 10k everything, 100k the scale-sensitive ones
for g in io split model corr; do echo "logic-$g-10k $(sub logic-$g-10k 10k "--groups $g --devices cpu --n-jobs 16" cpu 16 96G 24:00:00)"; done
echo "logic-100k $(sub logic-100k 100k "--only L01,L09,L10 --devices cpu --n-jobs 16" cpu 16 128G 24:00:00)"
# SHAP for every model needs a GPU for tabnet/tabicl and the GPU tree variants
echo "shap-10k  $(sub shap-10k 10k "--groups shap --n-jobs 16" gpu 16 128G 2-00:00:00 gpu:a100:1)"
echo "shap-100k $(sub shap-100k 100k "--groups shap --n-jobs 16" gpu 16 192G 2-00:00:00 gpu:a100:1)"
# performance: CPU and GPU node per tier (exclusive-ish allocations so timings are meaningful)
for t in 10k 100k 1M; do
    echo "perf-cpu-$t $(sub perf-cpu-$t $t "--groups perf --devices cpu --n-jobs 32" cpu 32 400G 2-00:00:00)"
    echo "perf-gpu-$t $(sub perf-gpu-$t $t "--groups perf --devices gpu --n-jobs 32" gpu 32 400G 2-00:00:00 gpu:a100:1)"
done
echo "perf-gpu-full $(sub perf-gpu-full full "--groups perf --devices gpu --n-jobs 48" gpu 48 480G 2-00:00:00 gpu:a100:1)"
echo "perf-cpu-full $(sub perf-cpu-full full "--only P02 --devices cpu --n-jobs 32" cpu 32 400G 2-00:00:00)"
