#!/bin/bash
#SBATCH --job-name=bn-probes
#SBATCH --output=%x-%j.log
# Generic probe job: TIER, ARGS (run_probes.py options) come from the environment (see submit_all.sh).
set -euo pipefail
source "${REPO:?}/benchmarks/env.sh"
cd "$REPO"
echo "node $(hostname), cpus ${SLURM_CPUS_PER_TASK:-?}, gpus ${CUDA_VISIBLE_DEVICES:-none}"
python benchmarks/run_probes.py --tier "${TIER:?}" ${ARGS:-}
