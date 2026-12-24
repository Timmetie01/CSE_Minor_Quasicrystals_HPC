# MPI REQUIRED, USE (FOR EXAMPLE): mpiexec -n 8 python -m src.benchmarking.run_benchmarks.bench_ga_parallel --n-atoms 50 --potential OP --local-opt lbfgs_njit --workers 4 --budget-s 10 --pop-size 20 
#
# usage: src.benchmarking.run_benchmarks.bench_ga_parallel [-h] --n-atoms N_ATOMS [--potential {LJ,OP,raw_OP}] [--local-opt LOCAL_OPT] [--target-energy TARGET_ENERGY] [--budget-s BUDGET_S |
#                             --budget-evals BUDGET_EVALS] [--seeds SEEDS] [--seed-offset SEED_OFFSET] [--workers WORKERS] [--nodes NODES] [--pop-size POP_SIZE]
#                             [--p-crossover P_CROSSOVER] [--cutoff-perc CUTOFF_PERC] [--max-frac MAX_FRAC] [--box-length BOX_LENGTH]

# Benchmark MPI Parallel Genetic Algorithm (ga_parallel.py)

# options:
#   -h, --help            show this help message and exit
#   --n-atoms N_ATOMS     Number of atoms in the cluster. (default: None)
#   --potential {LJ,OP,raw_OP}
#                         Interaction potential (uses class default parameters). (default: OP)
#   --local-opt LOCAL_OPT
#                         Local optimizer name (e.g., lbfgs_njit, BFGS, FIRE). (default: lbfgs_njit)
#   --target-energy TARGET_ENERGY
#                         Known ground-state energy for gap/solve-rate metrics (auto-filled for standard LJ). (default: None)
#   --budget-s BUDGET_S   Wall-clock budget per trial in seconds. (default: None)
#   --budget-evals BUDGET_EVALS
#                         Evaluation budget per trial. (default: None)
#   --seeds SEEDS         Number of independent random seeds to run. (default: 15)
#   --seed-offset SEED_OFFSET
#                         Starting seed index (for Slurm job arrays). (default: 0)
#   --workers WORKERS     Number of parallel workers (MPI ranks or ProcessPool workers). (default: 1)
#   --nodes NODES         Number of compute nodes allocated to this run. (default: 1)
#   --pop-size POP_SIZE   GA population size (None = auto-scaled). (default: None)
#   --p-crossover P_CROSSOVER
#                         Probability of crossover vs. mutation. (default: 0.7)
#   --cutoff-perc CUTOFF_PERC
#                         Bottom fraction excluded from parent selection. (default: 0.2)
#   --max-frac MAX_FRAC   Maximum fractional displacement on mutation. (default: 0.2)
#   --box-length BOX_LENGTH
#                         Initial bounding box side length (None = auto). (default: None)



import argparse
from collections.abc import Callable
from mpi4py import MPI

from src.benchmarking.benchmark_utilities import parse_benchmark_args
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
from src.main_code.global_optimizers.ga_parallel import parallel_genetic_algorithm
from src.main_code.local_optimizers.bfgs import lbfgs_njit, BFGS
from src.main_code.local_optimizers.fire import FIRE


LOCAL_OPTIMIZER_MAP: dict[str, Callable] = {
    "lbfgs_njit": lbfgs_njit,
    "bfgs": BFGS,
    "fire": FIRE,
}


def _add_ga_args(parser: argparse.ArgumentParser):
    parser.add_argument("--pop-size", type=int, default=None, help="GA population size (None = auto-scaled).")
    parser.add_argument("--p-crossover", type=float, default=0.7, help="Probability of crossover vs. mutation.")
    parser.add_argument("--cutoff-perc", type=float, default=0.2, help="Bottom fraction excluded from parent selection.")
    parser.add_argument("--max-frac", type=float, default=0.2, help="Maximum fractional displacement on mutation.")
    parser.add_argument("--box-length", type=float, default=None, help="Initial bounding box side length (None = auto).")


def main():
    args = parse_benchmark_args(
        description="Benchmark MPI Parallel Genetic Algorithm (ga_parallel.py)",
        extra_args_fn=_add_ga_args,
    )

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpi_size = comm.Get_size()

    if mpi_size < 2:
        raise RuntimeError(
            "bench_ga_parallel.py requires at least 2 MPI processes (1 master + >=1 worker). "
            "Launch with `srun -n <N> python -m benchmarks.bench_ga_parallel ...`."
        )

    local_opt_key = args.local_opt.lower()
    if local_opt_key not in LOCAL_OPTIMIZER_MAP:
        raise ValueError(
            f"Unsupported --local-opt '{args.local_opt}'. Must be one of {list(LOCAL_OPTIMIZER_MAP.keys())}."
        )
    local_opt_fn = LOCAL_OPTIMIZER_MAP[local_opt_key]

    n_workers = mpi_size - 1
    total_evals = int(args.budget_limit) if args.budget_type == "evals" else None
    max_runtime_s = float(args.budget_limit) if args.budget_type == "time" else None

    hyperparams = {
        "pop_size": args.pop_size,
        "p_crossover": args.p_crossover,
        "cutoff_perc": args.cutoff_perc,
        "max_frac": args.max_frac,
        "box_length": args.box_length,
    }

    for seed in args.seed_list:
        if rank == 0:
            print(
                f"[GA Bench] N={args.n_atoms} | pot={args.potential} | "
                f"{args.budget_type}={args.budget_limit} | workers={n_workers} | seed={seed}",
                flush=True,
            )

        with BenchmarkRun(
            method_str="gen_alg_parallelized",
            local_optimizer=local_opt_fn,
            potential=args.potential_obj,
            n_atoms=args.n_atoms,
            budget_type=args.budget_type,
            budget_limit=args.budget_limit,
            seed=seed,
            n_workers=n_workers,
            n_nodes=args.nodes,
            target_energy=args.target_energy,
            hyperparams=hyperparams,
        ) as rec:
            population = parallel_genetic_algorithm(
                atom_count=args.n_atoms,
                potential=args.potential_obj,
                pop_size=args.pop_size,
                total_evaluations=total_evals,
                max_runtime_s=max_runtime_s,
                local_optimizer=local_opt_fn,
                p_crossover=args.p_crossover,
                cutoff_perc=args.cutoff_perc,
                max_frac=args.max_frac,
                box_length=args.box_length,
                seed=seed,
                log_info=True,
                bench_rec=rec,
                target_energy=args.target_energy,
            )

            if rank == 0:
                if not population:
                    raise RuntimeError(f"parallel_genetic_algorithm returned empty population for seed={seed}.")
                best_energy, best_coords = population[0]
                rec.set_result(best_coords=best_coords)

        # Synchronize all MPI ranks between seeds so the next seed's JIT barrier aligns cleanly
        comm.Barrier()




if __name__ == "__main__":
    main()