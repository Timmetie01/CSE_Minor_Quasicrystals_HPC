#!/bin/bash
#SBATCH --partition=compute-p1
#SBATCH --account=research-eemcs-diam
#SBATCH --time=2-00:00:00
#SBATCH --signal=SIGINT@30
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3G

if [ -z "$SLURM_JOB_ID" ]; then
    START=${1:-51}
    END=${2:-150}
    TRIALS=${3:-50}

    JOB_NAME="ga_OP_N${START}_${END}"
    RUN_DIR="Supercomputer_logs/OP_N${START}_${END}_$(date +%Y%m%d_%H%M%S)"
    for n in $(seq "$START" "$END"); do
    mkdir -p "$RUN_DIR/N$n"
    done

    echo "Submitting $JOB_NAME -> $RUN_DIR ($TRIALS trials per N)"
    exec sbatch --job-name="$JOB_NAME" \
                --array="${START}-${END}%30" \
                --output="$RUN_DIR/N%a/slurm-%A_%a.out" \
                --error="$RUN_DIR/N%a/slurm-%A_%a.err" \
                --export=ALL,RUN_DIR="$RUN_DIR" \
                "$0" "$START" "$END" "$TRIALS"
fi

cd "$SLURM_SUBMIT_DIR"

module load 2026 cpu
module load openmpi

source venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

n_trials=${3:-50}
N=$SLURM_ARRAY_TASK_ID
export OUT_DIR="${RUN_DIR}/N${N}"

echo "Starting task $SLURM_ARRAY_TASK_ID for N=$N with n=$n_trials trials"

srun python -m src.main_code.global_optimizers.ga_parallel "$N" "$N" "$n_trials"