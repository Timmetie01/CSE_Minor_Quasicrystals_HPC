# NUMBA THREADED (NO MPI). In Slurm, request 1 task and N CPUs on 1 node, e.g.:
#   #SBATCH --nodes=1
#   #SBATCH --ntasks=1
#   #SBATCH --cpus-per-task=32
#   export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
#   python -m src.benchmarking.run_benchmarks.bench_parallel_temp --n-atoms 50 --potential OP --local-opt lbfgs_njit --workers 32 --budget-s 30 --m-replicas 32
#
# NOTE: Set NUMBA_NUM_THREADS in your environment/Slurm script BEFORE launching,
# options:
#   -h, --help            show this help message and exit
#   --n-atoms N_ATOMS     Number of atoms in the cluster. (default: None)
#   --potential {LJ,OP,raw_OP}
#                         Interaction potential (uses class default parameters). (default: OP)
#   --local-opt LOCAL_OPT
#                         Local optimizer name (e.g., lbfgs_njit, BFGS, FIRE). (default: lbfgs_njit)
#   --target-energy TARGET_ENERGY
#                         Known ground-state energy for gap/solve-rate metrics (auto-filled for standard LJ). (default: None)
#   --budget-s BUDGET_S   Wall-clock limit per trial in seconds (can be combined with --budget-evals as a safety cap).
#                         (default: None)
#   --budget-evals BUDGET_EVALS
#                         Evaluation/iteration budget per trial. (default: None)
#   --seeds SEEDS         Number of independent random seeds to run. (default: 1)
#   --seed-offset SEED_OFFSET
#                         Starting seed index (for Slurm job arrays). (default: 0)
#   --workers WORKERS     Number of parallel workers (MPI ranks or ProcessPool workers). (default: 1)
#   --nodes NODES         Number of compute nodes allocated to this run. (default: 1)
#   --m-replicas M_REPLICAS
#                         Number of temperature replicas M. (default: 32)
#   --t-min T_MIN         Minimum temperature of the geometric ladder. (default: 0.08)
#   --t-max T_MAX         Maximum temperature of the geometric ladder. (default: 0.4)
#   --d-ref D_REF         Reference MC step size at T_min. (default: 0.08)
#   --d-min D_MIN         Lower bound on MC step size. (default: 0.0001)
#   --r-c R_C             Confining sphere radius (None = round(1.3 * N^(1/3), 2)). (default: None)
#   --swap-every SWAP_EVERY
#                         Sweeps between replica swap attempts. (default: 5)
#   --quench-every QUENCH_EVERY
#                         Sweeps between periodic quenches (None = 40 * N). (default: None)
#   --quench-lowest-n QUENCH_LOWEST_N
#                         Number of lowest-T slots to quench (None = max(2, round(0.35 * M))). (default: None)
#   --adapt-fraction ADAPT_FRACTION
#                         Fraction of sweeps to adapt temperatures (0 to 1). (default: 1.0)
#   --temp-update-method {equal_accept,feedback,feedback_exact,constant}
#                         Temperature ladder adaptation method. (default: feedback_exact)
#   --feedback-damping FEEDBACK_DAMPING
#                         Damping factor per epoch for 'feedback' method. (default: 0.5)
#   --target-accept-rate TARGET_ACCEPT_RATE
#                         Target MC step acceptance rate. (default: 0.234)
#   --gamma-scale GAMMA_SCALE
#                         Robbins-Monro gamma scale. (default: 0.5)
#   --gamma-offset GAMMA_OFFSET
#                         Robbins-Monro gamma offset. (default: 50.0)
#   --gamma-decay GAMMA_DECAY
#                         Robbins-Monro gamma decay exponent in (0.5, 1.0]. (default: 0.6)
#   --chunk-sweeps CHUNK_SWEEPS
#                         Sweeps per compiled chunk (rounded to multiple of swap_every). (default: 100)
#   --print-progress      Print progress after each chunk. (default: False)
#   --print-diagnostics   Print PT diagnostics summary at end of run. (default: False)


import argparse
import os
from collections.abc import Callable
import numpy as np

from src.benchmarking.benchmark_utilities import parse_benchmark_args
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
from src.main_code.global_optimizers.parallel_tempering_numba import (
    _seed_numba,
    make_deltas,
    make_start,
    parallel_tempering_run,
)
from src.main_code.local_optimizers.bfgs import lbfgs_njit


LOCAL_OPTIMIZER_MAP: dict[str, Callable] = {
    "lbfgs_njit": lbfgs_njit,
}


def _add_pt_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--m-replicas", type=int, default=32, help="Number of temperature replicas M.")
    parser.add_argument("--t-min", type=float, default=0.08, help="Minimum temperature of the geometric ladder.")
    parser.add_argument("--t-max", type=float, default=0.40, help="Maximum temperature of the geometric ladder.")
    parser.add_argument("--d-ref", type=float, default=0.08, help="Reference MC step size at T_min.")
    parser.add_argument("--d-min", type=float, default=1e-4, help="Lower bound on MC step size.")
    parser.add_argument("--r-c", type=float, default=None, help="Confining sphere radius (None = round(1.3 * N^(1/3), 2)).")
    parser.add_argument("--swap-every", type=int, default=5, help="Sweeps between replica swap attempts.")
    parser.add_argument("--quench-every", type=int, default=None, help="Sweeps between periodic quenches (None = 40 * N).")
    parser.add_argument("--quench-lowest-n", type=int, default=None, help="Number of lowest-T slots to quench (None = max(2, round(0.35 * M))).")
    parser.add_argument("--adapt-fraction", type=float, default=1.0, help="Fraction of sweeps to adapt temperatures (0 to 1).")
    parser.add_argument(
        "--temp-update-method",
        type=str,
        default="feedback_exact",
        choices=["equal_accept", "feedback", "feedback_exact", "constant"],
        help="Temperature ladder adaptation method.",
    )
    parser.add_argument("--feedback-damping", type=float, default=0.5, help="Damping factor per epoch for 'feedback' method.")
    parser.add_argument("--target-accept-rate", type=float, default=0.234, help="Target MC step acceptance rate.")
    parser.add_argument("--gamma-scale", type=float, default=0.5, help="Robbins-Monro gamma scale.")
    parser.add_argument("--gamma-offset", type=float, default=50.0, help="Robbins-Monro gamma offset.")
    parser.add_argument("--gamma-decay", type=float, default=0.6, help="Robbins-Monro gamma decay exponent in (0.5, 1.0].")
    parser.add_argument("--chunk-sweeps", type=int, default=100, help="Sweeps per compiled chunk (rounded to multiple of swap_every).")
    parser.add_argument("--print-progress", action="store_true", help="Print progress after each chunk.")
    parser.add_argument("--print-diagnostics", action="store_true", help="Print PT diagnostics summary at end of run.")



def main() -> None:
    args = parse_benchmark_args(
        description="Benchmark Numba-parallel Parallel Tempering (parallel_tempering.py)",
        extra_args_fn=_add_pt_args,
    )

    local_opt_key = args.local_opt.lower()
    if local_opt_key not in LOCAL_OPTIMIZER_MAP:
        raise ValueError(
            f"Unsupported --local-opt '{args.local_opt}' for Numba-jitted parallel_tempering. "
            f"Must be one of {list(LOCAL_OPTIMIZER_MAP.keys())}."
        )
    local_opt_fn = LOCAL_OPTIMIZER_MAP[local_opt_key]

    n_atoms = args.n_atoms
    M = args.m_replicas
    R_c = round(1.3 * (n_atoms ** (1.0 / 3.0)), 2) if args.r_c is None else float(args.r_c)
    d_max = R_c
    quench_every = 40 * n_atoms if args.quench_every is None else args.quench_every
    quench_lowest_n = max(2, int(round(0.35 * M))) if args.quench_lowest_n is None else args.quench_lowest_n

    # Match thread count metadata to the actual Numba / Slurm environment
    n_workers = int(os.environ.get("NUMBA_NUM_THREADS", args.workers))
    n_sweeps = int(args.budget_limit) if args.budget_type == "evals" else None
    max_runtime_s = float(args.budget_limit) if args.budget_type == "time" else args.max_runtime_s

    temps = np.geomspace(args.t_min, args.t_max, M)
    deltas = make_deltas(temps, args.d_ref, temps[0])
    rho_bounds = (-10.0, 10.0)

    hyperparams = {
        "M": M,
        "t_min": args.t_min,
        "t_max": args.t_max,
        "d_ref": args.d_ref,
        "d_min": args.d_min,
        "d_max": d_max,
        "R_c": R_c,
        "swap_every": args.swap_every,
        "quench_every": quench_every,
        "quench_lowest_n": quench_lowest_n,
        "adapt_fraction": args.adapt_fraction,
        "temp_update_method": args.temp_update_method,
        "feedback_damping": args.feedback_damping,
        "target_accept_rate": args.target_accept_rate,
        "gamma_scale": args.gamma_scale,
        "gamma_offset": args.gamma_offset,
        "gamma_decay": args.gamma_decay,
        "chunk_sweeps": args.chunk_sweeps,
        "numba_num_threads": n_workers,
    }

    pot = args.potential_obj

    def _warmup_pt():
        w_coords = start_coords.copy()
        w_energies = start_energies.copy()
        parallel_tempering_run(
        start_coords=w_coords,
        start_energies=w_energies,
        M=M,
        temps=temps.copy(),
        rho_bounds=rho_bounds,
        deltas=deltas.copy(),
        d_min=args.d_min,
        d_max=d_max,
        R_c=R_c,
        swap_every=args.swap_every,
        target_accept_rate=args.target_accept_rate,
        gamma_scale=args.gamma_scale,
        gamma_offset=args.gamma_offset,
        gamma_decay=args.gamma_decay,
        quench_every=quench_every,
        quench_lowest_n=quench_lowest_n,
        N_sweeps=args.swap_every,  # minimal 1-swap chunk just to trigger JIT
        print_progress=False,
        print_diagnostics=False,
        adapt_fraction=args.adapt_fraction,
        potential_func_njit=pot.potential_func_njit,
        potential_derivative_njit=pot.potential_derivative_njit,
        local_optimisor_njit=local_opt_fn,
        temp_update_method=args.temp_update_method,
        feedback_damping=args.feedback_damping,
        max_runtime_s=None,
        bench_rec=None,
        chunk_sweeps=args.swap_every,
    )

    for seed in args.seed_list:
        print(
            f"[PT Bench] N={n_atoms} | pot={args.potential} | "
            f"{args.budget_type}={args.budget_limit} | threads={n_workers} | M={M} | seed={seed}",
            flush=True,
        )

        # Seed both NumPy (start cluster generation) and Numba (in-loop RNG)
        np.random.seed(seed)
        _seed_numba(seed)

        start_energies, start_coords = make_start(n_atoms, M, R_c, pot.potential)

        with BenchmarkRun(
            method_str="parallel_tempering",
            local_optimizer=local_opt_fn,
            potential=pot,
            n_atoms=n_atoms,
            budget_type=args.budget_type,
            budget_limit=args.budget_limit,
            seed=seed,
            n_workers=n_workers,
            n_nodes=args.nodes,
            target_energy=args.target_energy,
            hyperparams=hyperparams,
            warmup_fn=_warmup_pt
        ) as rec:
            best_energy, best_coords = parallel_tempering_run(
                start_coords=start_coords,
                start_energies=start_energies,
                M=M,
                temps=temps,
                rho_bounds=rho_bounds,
                deltas=deltas,
                d_min=args.d_min,
                d_max=d_max,
                R_c=R_c,
                swap_every=args.swap_every,
                target_accept_rate=args.target_accept_rate,
                gamma_scale=args.gamma_scale,
                gamma_offset=args.gamma_offset,
                gamma_decay=args.gamma_decay,
                quench_every=quench_every,
                quench_lowest_n=quench_lowest_n,
                N_sweeps=n_sweeps,
                print_progress=args.print_progress,
                print_diagnostics=args.print_diagnostics,
                adapt_fraction=args.adapt_fraction,
                potential_func_njit=pot.potential_func_njit,
                potential_derivative_njit=pot.potential_derivative_njit,
                local_optimisor_njit=local_opt_fn,
                temp_update_method=args.temp_update_method,
                feedback_damping=args.feedback_damping,
                max_runtime_s=max_runtime_s,
                bench_rec=rec,
                chunk_sweeps=args.chunk_sweeps,
                target_energy=args.target_energy,
            )

            rec.set_result(best_coords=best_coords)


if __name__ == "__main__":
    main()