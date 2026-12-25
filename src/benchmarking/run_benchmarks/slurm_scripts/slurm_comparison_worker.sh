#!/bin/bash
#SBATCH --partition=compute-p2
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

METHOD="$1"          # pt | lbh | ga
POTENTIAL="$2"       # LJ | OP
N_ATOMS="$3"
BUDGET_S="$4"
SEEDS="$5"
TARGET_ENERGY="${6:-}"

CORES=$(( ${SLURM_NTASKS:-1} * ${SLURM_CPUS_PER_TASK:-1} ))

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# DelftBlue 2026 software stack + Python/MPI environment
module load 2026 cpu
module load openmpi
source venv/bin/activate

# Prevent OpenMP/BLAS thread oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

TARGET_ARG=()
if [[ -n "$TARGET_ENERGY" ]]; then
    TARGET_ARG=(--target-energy "$TARGET_ENERGY")
fi

echo "=== Job $SLURM_JOB_ID | method=$METHOD | pot=$POTENTIAL | N=$N_ATOMS | budget=${BUDGET_S}s | seeds=$SEEDS | cores=$CORES | target=${TARGET_ENERGY:-none} ==="
date

case "$METHOD" in
    pt)
        export NUMBA_NUM_THREADS="$CORES"
        python -m src.benchmarking.run_benchmarks.bench_pt_numba_parallel \
            --n-atoms "$N_ATOMS" \
            --potential "$POTENTIAL" \
            --workers "$CORES" \
            --budget-s "$BUDGET_S" \
            --seeds "$SEEDS" \
            "${TARGET_ARG[@]}"
        ;;
    lbh)
        export NUMBA_NUM_THREADS=1
        python -m src.benchmarking.run_benchmarks.bench_lbh_parallel \
            --n-atoms "$N_ATOMS" \
            --potential "$POTENTIAL" \
            --local-opt lbfgs_njit \
            --workers "$CORES" \
            --nodes 1 \
            --budget-s "$BUDGET_S" \
            --seeds "$SEEDS" \
            "${TARGET_ARG[@]}"
        ;;
    ga)
        export NUMBA_NUM_THREADS=1
        srun -n "$CORES" python -m src.benchmarking.run_benchmarks.bench_ga_parallel \
            --n-atoms "$N_ATOMS" \
            --potential "$POTENTIAL" \
            --local-opt lbfgs_njit \
            --pop-size 40 \
            --budget-s "$BUDGET_S" \
            --seeds "$SEEDS" \
            "${TARGET_ARG[@]}"
        ;;
    *)
        echo "Unknown method: $METHOD (expected pt, lbh, or ga)" >&2
        exit 1
        ;;
esac

echo "=== Finished cleanly ==="
date
