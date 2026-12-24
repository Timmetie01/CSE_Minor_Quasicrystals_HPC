"""python -m src.benchmarking.run_benchmarks.bench_lbh_parallel --n-atoms 70 --potential OP --workers 8 --budget-s 60

One cooperative team per trial. Use one node, one Slurm task, N CPUs per task
and --workers N (required, N >= 2). No MPI. --n-atoms is required. --potential
selects LJ V38 or OP V2 (default OP). --budget-s is per team, --budget-evals
is split across workers. Both limits may be combined. Default time is 30 s
when neither is given. --seeds counts teams starting at --seed-offset.
--target-energy sets a reference. --local-opt defaults to lbfgs_njit.
See --help for optional beta and patience overrides. --nodes must be 1.


usage: bench_lbh_parallel.py [-h] --n-atoms N_ATOMS [--potential {LJ,OP}]
                             [--local-opt {lbfgs_njit,bfgs,fire}] [--target-energy TARGET_ENERGY]
                             [--budget-s BUDGET_S] [--budget-evals BUDGET_EVALS] [--seeds SEEDS]
                             [--seed-offset SEED_OFFSET] --workers WORKERS [--nodes NODES]
                             [--global-patience GLOBAL_PATIENCE] [--surface-beta SURFACE_BETA]
                             [--surface-patience SURFACE_PATIENCE] [--intermediate-beta INTERMEDIATE_BETA]
                             [--intermediate-patience INTERMEDIATE_PATIENCE] [--core-beta CORE_BETA]
                             [--core-patience CORE_PATIENCE]

Benchmark parallel LBH (LJ V38 / OP V2)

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
  --workers WORKERS     Required process count (>=2). (default: None)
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
                        Override core patience multipl

"""
from src.benchmarking.run_benchmarks.bench_lbh import main as launch, make_problem, warm

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from src.benchmarking.benchmark_utilities import build_potential_default
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
from src.main_code.global_optimizers.basin_hopping_library import LBH


class _TeamRecords:
    """Serialize evaluation counts and milestones without copying all proposals.

    Each child retains only its own team improvements. The shared lock orders
    completed evaluations across processes, independently of adoption quotas.
    """
    def __init__(self, context):
        self.lock = context.Lock()
        self.count = context.RawValue("q", 0)
        self.best = context.RawValue("d", float("inf"))
        self.events = []

    def track_record(self, evals, energy, coords):
        with self.lock:
            self.count.value += 1
            if energy < self.best.value:
                self.best.value = energy
                self.events.append((self.count.value, perf_counter(), energy))


def _init(camp, records, gate, potential, n, key, search):
    """Build and warm one persistent problem per process, before timing."""
    global _camp, _records, _gate, _problem, _search
    _camp, _records, _gate, _search = camp, records, gate, search
    try:
        LBH._init_worker(camp)
        _problem, _ = make_problem(build_potential_default(potential), n, key)
        warm(_problem, search, key == "lbfgs_njit")
    except BaseException:
        gate.abort()
        raise


def _ready():
    # A worker cannot consume two readiness jobs before every process is warm.
    _gate.wait(timeout=600)


def _walk(worker, origin, seconds, cap, target):
    """Run one walker against the common wall clock and a share of the cap."""
    _camp.origin = origin
    _records.t0 = origin
    result = LBH.layered_basin_hopping(
        _problem, _search, _camp.policy.seed_start + worker, worker=worker,
        camp=_camp, bench_rec=_records, max_runtime_s=seconds, max_evaluations=cap,
        target=target, stop_at_target=target is not None,
    )
    events, _records.events = _records.events, []
    return result, events


def run_team(problem, search, schedule, args, meta):
    """Keep process startup, JIT compilation and pool teardown outside BenchmarkRun."""
    ctx = mp.get_context("spawn")
    n = schedule.workers
    camp = LBH.BaseCamp(ctx, schedule, problem.n_atoms)
    records = _TeamRecords(ctx)
    init = (camp, records, ctx.Barrier(n), args.potential, args.n_atoms, args.local_opt, search)
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx, initializer=_init, initargs=init) as pool:
        def prepare():
            jobs = [pool.submit(_ready) for _ in range(n)]
            for job in jobs:
                job.result()

        with BenchmarkRun(**meta, warmup_fn=prepare) as rec:
            jobs = []
            for worker in range(n):
                cap = None
                if args.max_evals is not None:
                    base, extra = divmod(args.max_evals, n)
                    cap = base + int(worker < extra)
                jobs.append(pool.submit(_walk, worker, rec.t0, args.max_runtime_s, cap, args.target_energy))
            results, milestones = [], []
            for job in jobs:
                result, events = job.result()
                if result is not None:
                    results.append(result)
                milestones.extend(events)
            for count, timestamp, energy in sorted(milestones):
                rec.record(count, energy)
                # BenchmarkRun.record timestamps the call. Preserve discovery
                # time on the same host clock, independent of collection order.
                rec.history[-1] = (timestamp - rec.t0, count, energy)
            if results:
                best = min(results, key=lambda r: r.best_energy)
                rec.set_result(best.best_coords, total_evaluations=records.count.value)


def main():
    launch(run_team)


if __name__ == "__main__":
    main()
