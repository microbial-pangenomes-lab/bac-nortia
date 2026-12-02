#!/bin/bash
#SBATCH --job-name=bn-prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log
# Stride-sample test_input/ into 10k/100k/1M tiers, then build fixtures (10k full set, 100k planted only).
set -euo pipefail
source "${REPO:?}/benchmarks/env.sh"
cd "$REPO"
python benchmarks/prepare_data.py tiers
python benchmarks/prepare_data.py fixtures --tier 10k
python benchmarks/prepare_data.py fixtures --tier 100k --planted-only
