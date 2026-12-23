"""python -m src.benchmarking.run_benchmarks.bench_lbh --n-atoms 75 --potential LJ --budget-s 60 --seeds 3

Sequential LBH uses one CPU core on one node. No MPI launcher.
--n-atoms N is required. --potential LJ selects V38 and OP selects tapered V2
(default OP). --local-opt defaults to lbfgs_njit, with BFGS and FIRE optional.
--budget-s S is wall time per seed (30 seconds if both budgets are omitted).
--budget-evals E caps completed relaxations, including starts and restarts.
Both limits may be supplied. --seed-offset K starts --seeds R independent trials.
--target-energy E overrides the LJ database target or supplies an OP reference.
--workers and --nodes must both be 1 here. See --help for tuning overrides.



usage: bench_lbh.py [-h] --n-atoms N_ATOMS [--potential {LJ,OP}] [--local-opt {lbfgs_njit,bfgs,fire}]
                    [--target-energy TARGET_ENERGY] [--budget-s BUDGET_S] [--budget-evals BUDGET_EVALS]
                    [--seeds SEEDS] [--seed-offset SEED_OFFSET] [--workers WORKERS] [--nodes NODES]
                    [--global-patience GLOBAL_PATIENCE] [--surface-beta SURFACE_BETA]
                    [--surface-patience SURFACE_PATIENCE] [--intermediate-beta INTERMEDIATE_BETA]
                    [--intermediate-patience INTERMEDIATE_PATIENCE] [--core-beta CORE_BETA]
                    [--core-patience CORE_PATIENCE]

Benchmark sequential LBH (LJ V38 / OP V2)

options:
  -h, --help            show this help message and exit
  --n-atoms N_ATOMS     Number of atoms in the cluster. (default: None)
  --potential {LJ,OP}   Interaction potential (uses class default parameters). (default: OP)
  --local-opt {lbfgs_njit,bfgs,fire}
                        Local optimizer name (e.g., lbfgs_njit, BFGS, FIRE). (default: lbfgs_njit)
  --target-energy TARGET_ENERGY
                        Known ground-state energy for gap/solve-rate metrics (auto-filled for standard LJ).
                        (default: None)
  --budget-s BUDGET_S   Wall-clock limit per trial in seconds (can be combined with --budget-evals as a
                        safety cap). (default: None)
  --budget-evals BUDGET_EVALS
                        Evaluation/iteration budget per trial. (default: None)
  --seeds SEEDS         Number of independent random seeds to run. (default: 1)
  --seed-offset SEED_OFFSET
                        Starting seed index (for Slurm job arrays). (default: 0)
  --workers WORKERS     One sequential worker. (default: 1)
  --nodes NODES         Number of compute nodes allocated to this run. (default: 1)
  --global-patience GLOBAL_PATIENCE
                        Override stale proposals per episode. (default: None)
  --surface-beta SURFACE_BETA
                        Override surface Metropolis beta. (default: None)
  --surface-patience SURFACE_PATIENCE
                        Override surface patience multiplier. (default: None)
  --intermediate-beta INTERMEDIATE_BETA
                        Override intermediate Metropolis beta. (default: None)
  --intermediate-patience INTERMEDIATE_PATIENCE
                        Override intermediate patience multiplier. (default: None)
  --core-beta CORE_BETA
                        Override core Metropolis beta. (default: None)
  --core-patience CORE_PATIENCE
                        Override core patience multiplier. (default: None)
PS C:\Production\Python\CSE_Minor_Quasicrystals_HPC> 
"""
import os

# Set before numerical imports, including when a spawned worker imports this file.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import math
import sys
from dataclasses import asdict, replace

import numpy as np
from src.benchmarking.benchmark_utilities import parse_benchmark_args
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
from src.main_code.global_optimizers.basin_hopping_library import LBH
from src.main_code.global_optimizers.basin_hopping_library.config import ProblemConfig, lbh_defaults
from src.main_code.local_optimizers.bfgs import BFGS, lbfgs_njit
from src.main_code.local_optimizers.fire import FIRE


def _arguments(parser, team):
    """Reuse the GA options, narrowing the choices to supported LBH settings."""
    for action in parser._actions:
        if action.dest == "workers":
            action.required = team
            action.default = None if team else 1
            action.help = "Required process count (>=2)." if team else "One sequential worker."
        if action.dest == "potential":
            action.choices = ("LJ", "OP")
        if action.dest == "local_opt":
            action.type = str.lower
            action.choices = ("lbfgs_njit", "bfgs", "fire")
    parser.add_argument("--global-patience", type=int, help="Override stale proposals per episode.")
    for name in LBH.LAYERS:
        parser.add_argument(f"--{name}-beta", type=float, help=f"Override {name} Metropolis beta.")
        parser.add_argument(f"--{name}-patience", type=float, help=f"Override {name} patience multiplier.")


def make_problem(potential, n, key):
    """Construct the problem in its owning process, preserving native LBH defaults."""
    if key == "lbfgs_njit":
        return ProblemConfig(n, potential), lbfgs_njit
    if key == "bfgs":
        def relax(x):
            return BFGS(x, potential.potential_derivative, potential.potential_func,
                        print_convergence=False)
        return ProblemConfig(n, potential, relax), BFGS
    def relax(x):
        return FIRE(x, potential.potential_derivative)
    return ProblemConfig(n, potential, relax), FIRE


def warm(problem, search, compile_solver=False):
    """Warm the actual solver signature and layer kernels outside the trial clock."""
    x = np.array([[0., 0., 0.], [1.5, 0., 0.], [0., 1.5, 0.], [0., 0., 1.5]])
    if compile_solver:
        problem.local_optimizer_wrapper(x.copy())
    LBH.coordination_numbers(x, search.resolved_geometry(problem)[0])
    limit = LBH._op_interaction_range(problem)
    if limit is not None:
        LBH._op_connected(x, limit)


def _settings(args, problem, team):
    defaults = lbh_defaults(problem, sequential=not team, workers=args.workers if team else None)
    # The benchmark budget replaces the normal 50,000-proposal stopping rule.
    updates = {"max_iter": args.max_evals or sys.maxsize}
    if args.global_patience is not None:
        updates["global_patience"] = args.global_patience
    for name in LBH.LAYERS:
        changes = {}
        for flag, field in (("beta", "beta"), ("patience", "patience_multiplier")):
            value = getattr(args, f"{name}_{flag}")
            if value is not None:
                changes[field] = value
        updates[name] = replace(getattr(defaults.search, name), **changes)
    return replace(defaults.search, **updates), defaults.parallel


def _sequential(problem, search, schedule, args, meta):
    with BenchmarkRun(**meta, warmup_fn=lambda: warm(
            problem, search, args.local_opt == "lbfgs_njit")) as rec:
        result = LBH.layered_basin_hopping(
            problem, search, schedule.seed_start, bench_rec=rec,
            max_runtime_s=args.max_runtime_s, max_evaluations=args.max_evals,
        )
        if result is not None:
            rec.set_result(result.best_coords, result.summary["evaluations"])


def main(team_runner=None):
    """Create one BenchmarkRun and one output JSON per independent trial."""
    team = team_runner is not None
    mode = "parallel" if team else "sequential"
    args = parse_benchmark_args(f"Benchmark {mode} LBH (LJ V38 / OP V2)",
                                extra_args_fn=lambda parser: _arguments(parser, team))
    if args.nodes != 1 or (team and args.workers < 2) or (not team and args.workers != 1):
        raise SystemExit("Use one node, one sequential worker or >=2 parallel workers.")
    if int(os.environ.get("SLURM_STEP_NUM_TASKS", "1")) > 1:
        raise SystemExit("LBH uses one Slurm task. Use --ntasks=1 --cpus-per-task=N.")
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpus and int(cpus) < args.workers:
        raise SystemExit("--workers exceeds SLURM_CPUS_PER_TASK")
    if args.seed_offset < 0 or args.n_atoms < 2:
        raise SystemExit("Use --seed-offset >= 0 and --n-atoms >= 2.")
    if args.max_runtime_s is not None and not math.isfinite(args.max_runtime_s):
        raise SystemExit("--budget-s must be finite")
    if args.target_energy is not None and not math.isfinite(args.target_energy):
        raise SystemExit("--target-energy must be finite")
    if args.max_evals is not None and args.max_evals < args.workers:
        raise SystemExit("--budget-evals must allow at least one evaluation per worker.")
    problem, local_opt = make_problem(args.potential_obj, args.n_atoms, args.local_opt)
    search, policy = _settings(args, problem, team)
    for seed in args.seed_list:
        # Assign disjoint streams even when adjacent trial IDs run in separate jobs.
        schedule = replace(policy, seed_start=seed * args.workers)
        params = asdict(search)
        params.update(max_iter=None, schedule=asdict(schedule),
                      max_runtime_s=args.max_runtime_s, max_evaluations=args.max_evals,
                      evaluation_unit="completed local relaxation", geometry=search.resolved_geometry(problem))
        meta = dict(method_str=f"lbh_{mode}", local_optimizer=local_opt,
                    potential=args.potential_obj, n_atoms=args.n_atoms, budget_type=args.budget_type,
                    budget_limit=args.budget_limit, seed=seed, n_workers=args.workers, n_nodes=1,
                    target_energy=args.target_energy, hyperparams=params)
        print(f"[{meta['method_str']}] N={args.n_atoms} seed={seed} workers={args.workers} "
              f"seconds={args.max_runtime_s} evaluations={args.max_evals}", flush=True)
        (team_runner or _sequential)(problem, search, schedule, args, meta)


if __name__ == "__main__":
    main()
