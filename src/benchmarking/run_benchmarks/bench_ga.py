# SEQUENTIAL EXECUTION, USE (FOR EXAMPLE): python -m src.benchmarking.run_benchmarks.bench_ga --n-atoms 50 --potential OP --local-opt lbfgs_njit --budget-s 60 --pop-size 30 --elitism 5 --seeds 10 --budget-evals None
#
# usage: src.benchmarking.run_benchmarks.bench_ga [-h] --n-atoms N_ATOMS [--potential {LJ,OP,raw_OP}] [--local-opt LOCAL_OPT] [--target-energy TARGET_ENERGY]
#                             [--budget-s BUDGET_S | --budget-evals BUDGET_EVALS] [--seeds SEEDS] [--seed-offset SEED_OFFSET] [--workers WORKERS] [--nodes NODES]
#                             [--pop-size POP_SIZE] [--elitism ELITISM] [--cutoff-perc CUTOFF_PERC] [--mutation {cdo,random_displacement}] [--mut-prob MUT_PROB]
#                             [--max-frac MAX_FRAC] [--box-length BOX_LENGTH]
#
# Benchmark Sequential Genetic Algorithm (genetic_algorithm.py)
#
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
#   --pop-size POP_SIZE   Population size Np. (default: 30)
#   --elitism ELITISM     Number of top clusters preserved unchanged (>= 1 when benchmarking). (default: 5)
#   --cutoff-perc CUTOFF_PERC
#                         Bottom fraction excluded from parent selection. (default: 0.2)
#   --mutation {cdo,random_displacement}
#                         Mutation operator. (default: cdo)
#   --mut-prob MUT_PROB   Probability of mutating an offspring. (default: 0.25)
#   --max-frac MAX_FRAC   Max fractional atomic displacement during mutation. (default: 0.1)
#   --box-length BOX_LENGTH
#                         Initial bounding cube side length (None = auto). (default: None)


import argparse
from collections.abc import Callable
import numpy as np

from src.benchmarking.benchmark_utilities import parse_benchmark_args
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
from src.main_code.classes import Potential
from src.main_code.global_optimizers.genetic_algorithm import (
    GA,
    truncation_selection,
    rcube_initial_population,
    cut_splice,
    random_displacement,
    CDO,
    make_callables,
)
from src.main_code.potentials_calculations import cluster_potential
from src.main_code.local_optimizers.bfgs import lbfgs_njit, BFGS
from src.main_code.local_optimizers.fire import FIRE


def _add_seq_ga_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pop-size", type=int, default=30, help="Population size Np.")
    parser.add_argument("--elitism", type=int, default=5, help="Number of top clusters preserved unchanged (>= 1 when benchmarking).")
    parser.add_argument("--cutoff-perc", type=float, default=0.2, help="Bottom fraction excluded from parent selection.")
    parser.add_argument("--mutation", type=str, default="cdo", choices=["cdo", "random_displacement"], help="Mutation operator.")
    parser.add_argument("--mut-prob", type=float, default=0.25, help="Probability of mutating an offspring.")
    parser.add_argument("--max-frac", type=float, default=0.1, help="Max fractional atomic displacement during mutation.")
    parser.add_argument("--box-length", type=float, default=None, help="Initial bounding cube side length (None = auto).")


def _build_local_opt_callable(local_opt_key: str, potential: Potential) -> tuple[Callable, Callable]:
    if local_opt_key == "lbfgs_njit":
        return lbfgs_njit, lambda coords: lbfgs_njit(
            coords, potential.potential_derivative_njit, potential.potential_func_njit, max_iter=2500
        )[0]
    if local_opt_key == "bfgs":
        return BFGS, lambda coords: BFGS(
            coords, potential.potential_derivative, potential.potential_func, max_iter=2500
        )
    if local_opt_key == "fire":
        return FIRE, lambda coords: FIRE(
            coords, potential.potential_derivative, Nmax=25000
        )
    raise ValueError(f"Unsupported --local-opt '{local_opt_key}'. Choose from lbfgs_njit, bfgs, fire.")


def _safe_cut_splice(parent_pair: tuple[np.ndarray, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Falls back to copying parent1 if no valid plane cut is found in 1000 attempts."""
    try:
        return cut_splice(parent_pair, max_attempts=1000, rng=rng)
    except RuntimeError:
        return parent_pair[0].copy()


def main() -> None:
    args = parse_benchmark_args(
        description="Benchmark Sequential Genetic Algorithm (genetic_algorithm.py)",
        extra_args_fn=_add_seq_ga_args,
    )

    if not (1 <= args.elitism < args.pop_size):
        raise ValueError(f"--elitism ({args.elitism}) must be in [1, --pop-size - 1] ({args.pop_size - 1}).")

    local_opt_raw, local_opt_wrapped = _build_local_opt_callable(args.local_opt.lower(), args.potential_obj)
    offspring_per_gen = args.pop_size - args.elitism

    if args.budget_type == "evals":
        total_evals_target = int(args.budget_limit)
        n_iterations = max(1, (total_evals_target - args.pop_size) // offspring_per_gen)
        max_runtime_s = None
    else:
        total_evals_target = None
        # GA currently requires an int for number_of_iterations even when max_runtime_s is set
        n_iterations = 10_000_000
        max_runtime_s = float(args.budget_limit)

    box_length = args.box_length if args.box_length is not None else 2.0 * (args.n_atoms ** (1.0 / 3.0))
    pairwise_potential_fn = args.potential_obj.potential_func

    hyperparams = {
        "pop_size": args.pop_size,
        "elitism": args.elitism,
        "cutoff_perc": args.cutoff_perc,
        "mutation": args.mutation,
        "mut_prob": args.mut_prob,
        "max_frac": args.max_frac,
        "box_length": box_length,
        "number_of_iterations": n_iterations if args.budget_type == "evals" else None,
    }

    for seed in args.seed_list:
        print(
            f"[Seq GA Bench] N={args.n_atoms} | pot={args.potential} | "
            f"{args.budget_type}={args.budget_limit} | seed={seed}",
            flush=True,
        )

        rng = np.random.default_rng(seed)
        init_pop = rcube_initial_population(Np=args.pop_size, K=args.n_atoms, r=box_length, rng=rng)

        selection_fn = make_callables(
            truncation_selection,
            potential_func=pairwise_potential_fn,
            cutoff_perc=args.cutoff_perc,
            rng=rng,
        )
        crossover_fn = make_callables(_safe_cut_splice, rng=rng)
        mut_base = CDO if args.mutation == "cdo" else random_displacement
        mutation_fn = make_callables(mut_base, prob=args.mut_prob, max_frac=args.max_frac, rng=rng)

        with BenchmarkRun(
            method_str="genetic_algorithm",
            local_optimizer=local_opt_raw,
            potential=args.potential_obj,
            n_atoms=args.n_atoms,
            budget_type=args.budget_type,
            budget_limit=args.budget_limit,
            seed=seed,
            n_workers=1,
            n_nodes=1,
            target_energy=args.target_energy,
            hyperparams=hyperparams,
        ) as rec:
            final_pop = GA(
                initial_population=init_pop,
                selection=selection_fn,
                crossover=crossover_fn,
                mutation=mutation_fn,
                local_optimizer=local_opt_wrapped,
                number_of_iterations=n_iterations,
                elitism=args.elitism,
                max_runtime_s=max_runtime_s,
                history=None,
                verbose=False,
                potential_func=pairwise_potential_fn,
                bench_rec=rec,
            )

            best_cluster = min(final_pop, key=lambda c: cluster_potential(c, pairwise_potential_fn))
            actual_evals = (
                args.pop_size + n_iterations * offspring_per_gen
                if args.budget_type == "evals"
                else None
            )
            rec.set_result(best_coords=best_cluster, total_evaluations=actual_evals)


if __name__ == "__main__":
    main()