#!/bin/bash
# Worker script called by submit_pt_scaling.sh. Do not sbatch directly without env vars.

set -euo pipefail

# Load DelftBlue modules & activate your venv (adjust path if different)
module load 2024r1 python 2>/dev/null || true
source .venv/bin/activate

# Critical: set BEFORE Python starts so Numba picks up the exact Slurm allocation
export NUMBA_NUM_THREADS="$PT_THREADS"
export OMP_NUM_THREADS="$PT_THREADS"
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== PT Scaling Worker | threads=$PT_THREADS | node=$(hostname) | job=$SLURM_JOB_ID ==="

# 1. Strong scaling (seed-offset 100, fixed N_sweeps)
python -m src.benchmarking.run_benchmarks.bench_pt_numba_parallel \
    --n-atoms "$N_ATOMS" \
    --potential "$POTENTIAL" \
    --local-opt lbfgs_njit \
    --m-replicas "$M_REPLICAS" \
    --workers "$PT_THREADS" \
    --budget-evals "$STRONG_SWEEPS" \
    --budget-s "$SAFETY_CAP_S" \
    --seeds "$SEEDS" \
    --seed-offset 100

# 2. Weak scaling (seed-offset 200, N_sweeps scales with thread count)
python -m src.benchmarking.run_benchmarks.bench_pt_numba_parallel \
    --n-atoms "$N_ATOMS" \
    --potential "$POTENTIAL" \
    --local-opt lbfgs_njit \
    --m-replicas "$M_REPLICAS" \
    --workers "$PT_THREADS" \
    --budget-evals "$WEAK_SWEEPS" \
    --budget-s "$SAFETY_CAP_S" \
    --seeds "$SEEDS" \
    --seed-offset 200