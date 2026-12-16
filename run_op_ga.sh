#!/bin/bash
#SBATCH --job-name="ga_OP_N30_35"
#SBATCH --partition=compute-p1
#SBATCH --account=research-eemcs-diam
#SBATCH --time=00:45:00
#SBATCH --signal=SIGINT@30
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

cd "$SLURM_SUBMIT_DIR"

module load 2026 cpu
module load openmpi

source venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

srun python -m src.main_code.global_optimizers.ga_parallel "$@"