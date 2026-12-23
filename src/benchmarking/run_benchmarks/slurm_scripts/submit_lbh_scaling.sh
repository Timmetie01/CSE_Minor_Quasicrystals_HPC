#!/bin/bash
# Submits one right-sized Slurm job per worker count on compute-p2.
# Routes 1 core -> bench_lbh, and >=2 cores -> bench_lbh_parallel.
# Usage (from repo root): bash src/benchmarking/run_benchmarks/slurm_scripts/submit_lbh_scaling.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- DelftBlue account & benchmark parameters ---
ACCOUNT="education-eemcs-courses-tw3740tu"
N_ATOMS=50
POTENTIAL="OP"
SEEDS=5
STRONG_EVALS=10000            # Fixed total relaxations across the team (strong scaling)
WEAK_EVALS_PER_WORKER=2000   # Scaled relaxations per worker (weak scaling)
SAFETY_CAP_S=300             # Wall-clock safety cap per trial in seconds
# ------------------------------------------------

WORKERS_LIST=(1 2 4 8 16 32 64)

mkdir -p logs

for W in "${WORKERS_LIST[@]}"; do
    # Tiered wall-clock limits (smaller worker counts take longer for strong scaling)
    if [ "$W" -le 2 ]; then
        WALLTIME="00:25:00"
    elif [ "$W" -le 8 ]; then
        WALLTIME="00:15:00"
    else
        WALLTIME="00:10:00"
    fi

    WEAK_EVALS=$(( WEAK_EVALS_PER_WORKER * W ))

    sbatch \
        --account="$ACCOUNT" \
        --job-name="lbh_scale_${W}w" \
        --partition=compute-p2 \
        --time="$WALLTIME" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$W" \
        --mem-per-cpu=2G \
        --output="logs/lbh_scale_${W}w_%j.out" \
        --error="logs/lbh_scale_${W}w_%j.err" \
        --export=ALL,LBH_WORKERS="$W",N_ATOMS="$N_ATOMS",POTENTIAL="$POTENTIAL",SEEDS="$SEEDS",STRONG_EVALS="$STRONG_EVALS",WEAK_EVALS="$WEAK_EVALS",SAFETY_CAP_S="$SAFETY_CAP_S" \
        "$SCRIPT_DIR/slurm_lbh_worker.sh"
done

echo "Submitted LBH scaling jobs for worker counts: ${WORKERS_LIST[*]}"
