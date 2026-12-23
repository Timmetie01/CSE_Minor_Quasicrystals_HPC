#!/bin/bash
# Submits one right-sized Slurm job per thread count on compute-p2.
# Usage: bash submit_pt_scaling.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Benchmark parameters ---
N_ATOMS=50
POTENTIAL="OP"
SEEDS=5
STRONG_SWEEPS=30000          # Fixed total sweeps per replica (~2 min/seed on 1 core, ~3-6s on 64)
WEAK_SWEEPS_PER_THREAD=2000  # Scaled sweeps per replica (~8-10s/seed across all thread counts)
SAFETY_CAP_S=300             # Wall-clock safety cap per trial in seconds
M_REPLICAS=64                # Keep M >= max threads so every thread gets work
# ----------------------------

THREADS_LIST=(1 2 4 8 16 32 64)

mkdir -p logs

for T in "${THREADS_LIST[@]}"; do
    # Tiered wall-clock limits based on 7800X3D probe timing
    if [ "$T" -le 2 ]; then
        WALLTIME="00:15:00"
    elif [ "$T" -le 8 ]; then
        WALLTIME="00:10:00"
    else
        WALLTIME="00:05:00"
    fi

    WEAK_SWEEPS=$(( WEAK_SWEEPS_PER_THREAD * T ))

    sbatch \
        --account="research-eemcs-diam" \
        --job-name="pt_scale_${T}t" \
        --partition=compute-p2 \
        --time="$WALLTIME" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$T" \
        --mem-per-cpu=2G \
        --output="logs/pt_scale_${T}t_%j.out" \
        --error="logs/pt_scale_${T}t_%j.err" \
        --export=ALL,PT_THREADS="$T",N_ATOMS="$N_ATOMS",POTENTIAL="$POTENTIAL",SEEDS="$SEEDS",STRONG_SWEEPS="$STRONG_SWEEPS",WEAK_SWEEPS="$WEAK_SWEEPS",SAFETY_CAP_S="$SAFETY_CAP_S",M_REPLICAS="$M_REPLICAS" \
        "$SCRIPT_DIR/slurm_pt_worker.sh"
done

echo "Submitted scaling jobs for thread counts: ${THREADS_LIST[*]}"
