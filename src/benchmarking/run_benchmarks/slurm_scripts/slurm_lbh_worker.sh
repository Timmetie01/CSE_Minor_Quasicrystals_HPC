#!/bin/bash
# Worker script called by submit_lbh_scaling.sh. Do not sbatch directly without env vars.

set -euo pipefail

module load 2024r1 python 2>/dev/null || true
source venv/bin/activate

# LBH enforces single-threaded workers inside its ProcessPool
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

if [ "$LBH_WORKERS" -eq 1 ]; then
    MODULE="src.benchmarking.run_benchmarks.bench_lbh"
else
    MODULE="src.benchmarking.run_benchmarks.bench_lbh_parallel"
fi

echo "=== LBH Scaling Worker | module=$MODULE | workers=$LBH_WORKERS | node=$(hostname) | job=$SLURM_JOB_ID ==="

# 1. Strong scaling (seed-offset 100, fixed total relaxations)
python -m "$MODULE" \
    --n-atoms "$N_ATOMS" \
    --potential "$POTENTIAL" \
    --local-opt lbfgs_njit \
    --workers "$LBH_WORKERS" \
    --nodes 1 \
    --budget-evals "$STRONG_EVALS" \
    --budget-s "$SAFETY_CAP_S" \
    --seeds "$SEEDS" \
    --seed-offset 100

# 2. Weak scaling (seed-offset 200, relaxations scale with worker count)
python -m "$MODULE" \
    --n-atoms "$N_ATOMS" \
    --potential "$POTENTIAL" \
    --local-opt lbfgs_njit \
    --workers "$LBH_WORKERS" \
    --nodes 1 \
    --budget-evals "$WEAK_EVALS" \
    --budget-s "$SAFETY_CAP_S" \
    --seeds "$SEEDS" \
    --seed-offset 200
