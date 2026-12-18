#!/bin/bash
#
#SBATCH --job-name="genetic_algorithm_op-potential_scaling"
#SBATCH --partition=compute-p2
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --account=education-eemcs-courses-tw3740tu
#SBATCH --output=logs/ga_scaling_%j.out
#SBATCH --error=logs/ga_scaling_%j.err

set -euo pipefail
mkdir -p logs

# DelftBlue 2026 software stack + Python/MPI environment
module load 2026 cpu
module load openmpi
# Activate your project virtualenv / conda env (adjust path as needed)
source venv/bin/activate

# Prevent OpenMP/BLAS thread oversubscription inside MPI workers
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

N_ATOMS=50
POTENTIAL="OP"
LOCAL_OPT="lbfgs_njit"
POP_SIZE=40
SEEDS=5
SAFETY_CAP_S=300

# Ranks tested: 2, 4, 8, 16, 32, 64  ->  Active workers (ranks - 1): 1, 3, 7, 15, 31, 63
RANKS_LIST=(2 4 8 16 32 64)

echo "=========================================="
echo "1. STRONG SCALING (Fixed 6,000 Evals)"
echo "=========================================="
STRONG_EVALS=6000

for RANKS in "${RANKS_LIST[@]}"; do
    WORKERS=$((RANKS - 1))
    echo "[Strong] Launching ranks=${RANKS} (workers=${WORKERS}), evals=${STRONG_EVALS}"
    srun -n "${RANKS}" python -m src.benchmarking.run_benchmarks.bench_ga_parallel \
        --n-atoms "${N_ATOMS}" \
        --potential "${POTENTIAL}" \
        --local-opt "${LOCAL_OPT}" \
        --pop-size "${POP_SIZE}" \
        --budget-evals "${STRONG_EVALS}" \
        --budget-s "${SAFETY_CAP_S}" \
        --seeds "${SEEDS}" \
        --seed-offset 100
done

echo "=========================================="
echo "2. WEAK SCALING (2,000 Evals / Worker)"
echo "=========================================="
WEAK_EVALS_PER_WORKER=2000

for RANKS in "${RANKS_LIST[@]}"; do
    WORKERS=$((RANKS - 1))
    TOTAL_EVALS=$((WORKERS * WEAK_EVALS_PER_WORKER))
    echo "[Weak] Launching ranks=${RANKS} (workers=${WORKERS}), evals=${TOTAL_EVALS}"
    srun -n "${RANKS}" python -m src.benchmarking.run_benchmarks.bench_ga_parallel \
        --n-atoms "${N_ATOMS}" \
        --potential "${POTENTIAL}" \
        --local-opt "${LOCAL_OPT}" \
        --pop-size "${POP_SIZE}" \
        --budget-evals "${TOTAL_EVALS}" \
        --budget-s "${SAFETY_CAP_S}" \
        --seeds "${SEEDS}" \
        --seed-offset 200
done

echo "Scaling sweep complete."
