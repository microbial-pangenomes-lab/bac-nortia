# Source me: sets up the hzi `general` env for the benchmark (see README.md).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO
export BENCH_WORK="${BENCH_WORK:-/vol/projects/amasoni/bac-nortia-bench}"
if [ -z "${BENCH_NO_CONDA:-}" ]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate "${BENCH_ENV:-general}"
    # torch loads the system libstdc++ (too old for numpy) unless the env's comes first
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# the env has another bac-nortia checkout installed; this repo's src must win
export PYTHONPATH="$REPO/src:$REPO/pylib:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
python - <<'EOF' || return 1 2>/dev/null || exit 1
import os, sys, bac_nortia
want = os.path.join(os.environ["REPO"], "src", "bac_nortia")
got = os.path.dirname(os.path.realpath(bac_nortia.__file__))
if os.path.realpath(want) != got:
    sys.exit(f"bac_nortia resolves to {got}, expected {want}")
EOF
