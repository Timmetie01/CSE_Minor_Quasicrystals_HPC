import os

# One BLAS thread per worker, so the workers don't compete for cores.
# Must be set before NumPy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")                       # no display needed (scripts, clusters)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.main_code import potentials_calculations as pot
from src.main_code.local_optimizers.bfgs import lbfgs_njit
from src.main_code.global_optimizers.basin_hopping_library.basin_hopping import (
    LJ_GLOBAL_MINIMA,
    basin_hopping_opt,
    bh_rec_std_clusters,
    random_cluster
)

# LJ98 is not in LJ_GLOBAL_MINIMA (only multiples of 5). Added here at module
# level, so every worker process also gets it when it imports this file.
LJ_GLOBAL_MINIMA[98] = -543.665361   # Leary & Doye, Phys. Rev. E 60, R6320 (1999)

# Settings of the local optimizer used in all basin-hopping runs
LBFGS_TOL = 1e-3        # max force component at convergence
LBFGS_MAX_ITER = 1000
LBFGS_MAX_STEP = 0.3    # max displacement of one atom per L-BFGS step


#SETUP

def lbfgs_lj(coords):
    """
    Numba-compiled L-BFGS for Lennard-Jones with the settings above
    """
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    final_coords, energy, n_iter, converged = lbfgs_njit(
        coords,
        pot.lennard_jones_derivative_njit,
        pot.lennard_jones_potential_njit,
        LBFGS_TOL,
        LBFGS_MAX_ITER,
        LBFGS_MAX_STEP,
    )
    return final_coords


def lbfgs_lj_report(coords):
    """
    Same as lbfgs_lj, but also checks every local minimum against the lowest
    energy found so far by ALL runs of the race (a value shared between the
    processes). If it is lower, it prints the new record and the gap to the
    known global minimum, so the progress of a long race can be followed.
    """
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    final_coords, energy, n_iter, converged = lbfgs_njit(
        coords,
        pot.lennard_jones_derivative_njit,
        pot.lennard_jones_potential_njit,
        LBFGS_TOL,
        LBFGS_MAX_ITER,
        LBFGS_MAX_STEP,
    )
    if _GLOBAL_BEST is not None and energy < _GLOBAL_BEST.value - 1e-6:
        with _GLOBAL_BEST.get_lock():
            if energy < _GLOBAL_BEST.value - 1e-6:      # check again under the lock
                _GLOBAL_BEST.value = energy
                n = len(final_coords)
                gap = energy - LJ_GLOBAL_MINIMA[n] if n in LJ_GLOBAL_MINIMA else float("nan")
                print(f"[{time.strftime('%H:%M:%S')}] run {_RUN_SEED}: new lowest "
                      f"E = {energy:.6f}  (gap to global minimum {gap:.6f})", flush=True)
    return final_coords


def _compile_numba():
    """
    Run the optimizer once on a tiny cluster, so Numba compiles it when a worker
    starts, not during the first timed run. Used as the initializer of every pool.
    """
    lbfgs_lj(random_cluster(4, seed=0))

def default_n_workers():
    """Cores available to this job, defined by Slurm. Otherwise, all cores of the computer"""
    if "SLURM_CPUS_PER_TASK" in os.environ:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    if hasattr(os, "sched_getaffinity"):   
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def run_in_parallel(worker, tasks, n_workers=None):
    """Run worker(*task) for every task, yield results in the order they finish."""
    with ProcessPoolExecutor(max_workers=n_workers or default_n_workers(),
                             initializer=_compile_numba) as pool:
        futures = [pool.submit(worker, *task) for task in tasks]
        for future in as_completed(futures):   
            yield future.result()


def _warmup():
    """Keeps a worker busy for a moment, so that every worker process gets started before the timer begins."""
    time.sleep(0.3)


# The race needs a stop signal shared by all workers. It is handed to each
# worker once, when the worker process starts.
_STOP_EVENT = None
_GLOBAL_BEST = None     # lowest energy found by any run (shared), for lbfgs_lj_report
_RUN_SEED = None        # seed of the run this worker is doing, for the printout


def _init_race_worker(event, global_best=None):
    global _STOP_EVENT, _GLOBAL_BEST
    _STOP_EVENT = event
    _GLOBAL_BEST = global_best
    _compile_numba()


# 1. basin_hopping_opt: independent runs

def _opt_run(input_coords, seed, potential_function, local_optimizer_wrapper,
                beta, max_iter, delta):
    np.random.seed(seed)
    best_coords, best_energy, n_iter, n_accepted, _, total_time = basin_hopping_opt(
        input_coords, potential_function=potential_function,
        local_optimizer_wrapper=local_optimizer_wrapper, beta=beta,
        max_iter=max_iter, delta=delta, timed=True,
    )
    return seed, best_coords, best_energy, n_iter, n_accepted, total_time


def basin_hopping_opt_parallel(input_coords, n_runs=None, seed=0,
                               potential_function=pot.lennard_jones_potential,
                               local_optimizer_wrapper=lbfgs_lj, beta=1.0,
                               max_iter=3000, delta=1.8, n_workers=None):
    """
    n_runs with independent basin_hopping_opt searches at the same time, each
    from input_coords with its own random seed (seed, seed+1, ...), and return
    the lowest-energy structure found by any of them.

    :param input_coords: ndarray (N, 3), or a list of n_runs such arrays to
        give each run its own starting structure.
    :param n_runs: number of runs; default is the number of cores.
    :returns: (best_coords, best_energy, runs, wall_time) where runs is a
        DataFrame with the result of every run.
    """
    n_runs = n_runs or default_n_workers()
    n_workers = n_workers or n_runs
    starts = (input_coords if isinstance(input_coords, (list, tuple)) 
              else [input_coords] * n_runs)

    tasks = [(starts[w], seed + w, potential_function, local_optimizer_wrapper,
              beta, max_iter, delta) for w in range(n_runs)]

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_compile_numba) as pool:
        # Start all worker processes first, so start-up is not part of the timing
        for f in [pool.submit(_warmup) for _ in range(n_workers)]:
            f.result()

        t0 = perf_counter()
        futures = [pool.submit(_opt_run, *task) for task in tasks]
        results = [f.result() for f in as_completed(futures)]
        wall_time = perf_counter() - t0

    best = min(results, key=lambda r: r[2])
    runs = pd.DataFrame(
        [{"seed": r[0], "best_energy": r[2], "iterations": r[3],
          "accepted_iterations": r[4], "time_seconds": r[5]} for r in results]
    ).sort_values("seed")
    return best[1], best[2], runs, wall_time


# 2. bh_rec_std_clusters: race to the global minimum


def _race_run(input_coords, seed, local_optimizer_wrapper, beta, delta,
                 tolerance, max_iter, move="single"):
    global _RUN_SEED
    _RUN_SEED = f"{seed} (beta {beta:g}, {move})"
    np.random.seed(seed)
    best_coords, best_energy, n_iter, n_accepted, total_time = bh_rec_std_clusters(
        input_coords, local_optimizer_wrapper=local_optimizer_wrapper,
        beta=beta, delta=delta, tolerance=tolerance, max_iter=max_iter,
        stop_event=_STOP_EVENT, move=move,
    )
    target = LJ_GLOBAL_MINIMA[len(input_coords)]
    success = abs(best_energy - target) <= tolerance
    if success:
        _STOP_EVENT.set()               # tell all other runs to stop
    return seed, best_coords, best_energy, n_iter, n_accepted, total_time, success


def bh_rec_std_clusters_parallel(input_coords, n_runs=None, seed=0,
                                 local_optimizer_wrapper=lbfgs_lj, beta=1.0,
                                 delta=1.8, tolerance=1e-5, max_iter=None,
                                 move="single"):
    """
    Race n_runs basin-hopping runs to the known Lennard-Jones global
    minimum. All runs start from input_coords with different seeds; as soon
    as one reaches the global minimum, all others stop.

    Requires bh_rec_std_clusters to accept the stop_event argument.

    :param input_coords: ndarray (N, 3), or a list of n_runs such arrays.
    :param n_runs: number of racing runs; default is the number of cores.
    :param max_iter: optional limit on the steps of each run.
    :param beta: inverse temperature; one value for all runs, or a list with
        one value per run (e.g. some cold and some hot runs).
    :param move: perturbation move ("single", "all", "surface", "mixed"); one
        value for all runs, or a list with one value per run.
    :returns: dict with best_coords, best_energy, success, time_to_solution
        (wall time from the start of the race, excluding process start-up),
        winner_seed, total_iterations (summed over all runs, i.e. the total
        work done) and runs (a DataFrame with every runs's result).
    """
    n_runs = n_runs or default_n_workers()
    starts = (input_coords if isinstance(input_coords, (list, tuple))
              else [input_coords] * n_runs)
    betas = list(beta) if isinstance(beta, (list, tuple, np.ndarray)) else [beta] * n_runs
    moves = list(move) if isinstance(move, (list, tuple)) else [move] * n_runs
    if len(betas) != n_runs or len(moves) != n_runs:
        raise ValueError("beta and move lists need one value per run")

    ctx = mp.get_context()
    stop_event = ctx.Event()
    global_best = ctx.Value("d", float("inf"))   # used by lbfgs_lj_report

    with ProcessPoolExecutor(max_workers=n_runs, mp_context=ctx,
                             initializer=_init_race_worker,
                             initargs=(stop_event, global_best)) as pool:
        # Start all worker processes first, so start-up is not part of the timing
        for f in [pool.submit(_warmup) for _ in range(n_runs)]:
            f.result()

        t0 = perf_counter()
        futures = [pool.submit(_race_run, starts[w], seed + w,
                               local_optimizer_wrapper, betas[w], delta,
                               tolerance, max_iter, moves[w])
                   for w in range(n_runs)]

        results, time_to_solution = [], None
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            if r[6] and time_to_solution is None:
                time_to_solution = perf_counter() - t0

    best = min(results, key=lambda r: r[2])
    winners = [r for r in results if r[6]]
    runs = pd.DataFrame(
        [{"seed": r[0], "beta": betas[r[0] - seed], "move": moves[r[0] - seed],
          "best_energy": r[2], "iterations": r[3],
          "accepted_iterations": r[4], "time_seconds": r[5], "success": r[6]}
         for r in results]
    ).sort_values("seed")

    return {
        "best_coords": best[1],
        "best_energy": best[2],
        "success": bool(winners),
        "time_to_solution": time_to_solution,
        "winner_seed": winners[0][0] if winners else None,
        "total_iterations": int(runs["iterations"].sum()),
        "runs": runs,
    }


# 3. find_optimal_delta: all (delta, run) pairs in parallel


def _delta_run(n_atoms, k, i, delta, max_iter):
    """One run of the delta search, with the same seed as find_optimal_delta."""
    seed = n_atoms * 1000 * k + i
    np.random.seed(seed)
    initial_coords = random_cluster(n_atoms=n_atoms, characteristic_distance=2**(1 / 6),
                                    density=0.5, min_separation=0.8, seed=seed)
    _, best_energy, n_iter, _, total_time = bh_rec_std_clusters(
        input_coords=initial_coords, local_optimizer_wrapper=lbfgs_lj,
        beta=1.0, delta=delta, max_iter=max_iter,
    )
    success = abs(best_energy - LJ_GLOBAL_MINIMA[n_atoms]) <= 1e-5
    return delta, i, total_time, n_iter, success


def find_optimal_delta_parallel(n_atoms, k=40, n_workers=None, max_iter=None,
                                delta_values=(1.6, 1.7, 1.8, 1.9, 2.0, 2.1)):
    """
    Parallel version of find_optimal_delta: all len(delta_values) * k runs are
    independent and are spread over the workers at once.
    Returns the delta with the lowest median time, and a DataFrame of all runs.
    """
    tasks = [(n_atoms, k, i, delta, max_iter)
             for delta in delta_values for i in range(k)]
    rows = []
    for delta, i, total_time, n_iter, success in run_in_parallel(_delta_run, tasks, n_workers):
        rows.append({"delta": delta, "run": i, "time_seconds": total_time,
                     "iterations": n_iter, "success": success})
        print(f"delta = {delta}, run {i}: {total_time:.2f} s")

    df = pd.DataFrame(rows).sort_values(["delta", "run"])
    medians = df.groupby("delta")["time_seconds"].median()
    print(medians)
    return float(medians.idxmin()), df


# 4. benchmark_bh: all runs in parallel


def _benchmark_run(n_atoms, n_runs, i, beta, delta, max_iter):
    """One run of the benchmark, with the same seed as benchmark_bh."""
    seed = n_atoms * 1000 * n_runs + i
    np.random.seed(seed)
    initial_coords = random_cluster(n_atoms=n_atoms, characteristic_distance=2**(1 / 6),
                                    density=0.5, min_separation=0.8, seed=seed)
    _, best_energy, n_iter, n_accepted, total_time = bh_rec_std_clusters(
        input_coords=initial_coords, local_optimizer_wrapper=lbfgs_lj,
        beta=beta, delta=delta, max_iter=max_iter,
    )
    return {
        "run_id": i,
        "best_energy": best_energy,
        "success": abs(best_energy - LJ_GLOBAL_MINIMA[n_atoms]) <= 1e-5,
        "iterations": n_iter,
        "accepted_iterations": n_accepted,
        "time_seconds": total_time,
    }


def benchmark_bh_parallel(n_atoms, n_runs=40, n_workers=None, beta=1.0,
                          delta=1.8, max_iter=None,
                          base_dir="data/records/LJ/1.0_1.0/methods/basin_hopping"):
    """
    Parallel version of benchmark_bh: the n_runs independent runs are spread
    over n_workers processes (default: all available cores). Gives the same
    results as benchmark_bh.

    max_iter limits each run; a run that reaches it without finding the global
    minimum is recorded with success = False instead of running forever.
    Returns the results as a DataFrame, sorted by run_id.
    """
    base_dir = Path(base_dir)
    data_dir = base_dir / "run_times_for_global_min"
    plots_dir = base_dir / "plots_run_times"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{n_atoms}atoms_{n_runs}runs"

    tasks = [(n_atoms, n_runs, i, beta, delta, max_iter) for i in range(n_runs)]
    records = []
    t0 = perf_counter()

    for record in run_in_parallel(_benchmark_run, tasks, n_workers):
        records.append(record)
        df = pd.DataFrame(records).sort_values("run_id")
        df.to_csv(data_dir / f"{file_name}.csv", index=False)   # save as we go
        print(f"LJ{n_atoms} | run {record['run_id']} done "
              f"({len(records)}/{n_runs}) | {record['time_seconds']:.2f} s"
              f"{'' if record['success'] else ' | NOT converged'}")

    wall_time = perf_counter() - t0
    serial_time = df["time_seconds"].sum()
    n_used = n_workers or default_n_workers()
    print(f"LJ{n_atoms} complete: wall time {wall_time:.1f} s, "
          f"sum of run times {serial_time:.1f} s, "
          f"speed-up {serial_time / wall_time:.2f}x, "
          f"efficiency {serial_time / (wall_time * n_used):.0%}, "
          f"success {df['success'].sum()}/{n_runs}")

    _plot_times(df, n_atoms, plots_dir / f"{file_name}.png")
    return df


def benchmark_bh_parallel_sizes(sizes, n_runs=40, n_workers=None, beta=1.0,
                                delta=1.8, max_iter=None,
                                base_dir="data/records/LJ/1.0_1.0/methods/basin_hopping"):
    """
    Benchmark several cluster sizes in ONE pool, so no core sits idle between
    sizes. All runs of all sizes go into one queue, largest clusters first:
    the longest runs start early, and the many short runs at the end fill in
    the gaps (longest-processing-time-first scheduling).

    Gives the same per-size results and files as calling benchmark_bh_parallel
    for each size. Returns a dict {n_atoms: DataFrame}.
    """
    n_workers = n_workers or default_n_workers()
    base_dir = Path(base_dir)
    data_dir = base_dir / "run_times_for_global_min"
    plots_dir = base_dir / "plots_run_times"
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    sizes = sorted(sizes, reverse=True)          # largest (slowest) first
    tasks = [(n, n_runs, i, beta, delta, max_iter) for n in sizes for i in range(n_runs)]
    records = {n: [] for n in sizes}
    t0 = perf_counter()

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_compile_numba) as pool:
        futures = {pool.submit(_benchmark_run, *task): task[0] for task in tasks}
        for future in as_completed(futures):
            n = futures[future]
            record = future.result()
            records[n].append(record)
            df = pd.DataFrame(records[n]).sort_values("run_id")
            df.to_csv(data_dir / f"{n}atoms_{n_runs}runs.csv", index=False)
            print(f"LJ{n} | run {record['run_id']} done "
                  f"({len(records[n])}/{n_runs}) | {record['time_seconds']:.2f} s"
                  f"{'' if record['success'] else ' | NOT converged'}")
            if len(records[n]) == n_runs:
                _plot_times(df, n, plots_dir / f"{n}atoms_{n_runs}runs.png")

    wall_time = perf_counter() - t0
    busy_time = sum(r["time_seconds"] for n in sizes for r in records[n])
    print(f"All sizes complete: wall time {wall_time:.1f} s, "
          f"speed-up {busy_time / wall_time:.2f}x on {n_workers} workers, "
          f"efficiency {busy_time / (wall_time * n_workers):.0%}")

    return {n: pd.DataFrame(records[n]).sort_values("run_id") for n in sizes}


def _plot_times(df, n_atoms, path):
    """Histogram of the time to the global minimum, as in benchmark_bh."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["time_seconds"], bins="auto", color="steelblue", edgecolor="white")
    ax.axvline(df["time_seconds"].mean(), color="darkred", linestyle="--",
               linewidth=1.5, label=f"Mean: {df['time_seconds'].mean():.2f}s")
    ax.axvline(df["time_seconds"].median(), color="#333333", linestyle=":",
               linewidth=2, label=f"Median: {df['time_seconds'].median():.2f}s")
    ax.set_title(f"LJ{n_atoms} — Time to Global Minimum")
    ax.set_xlabel("Time to global minimum (seconds)")
    ax.set_ylabel("Number of runs")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    # Required on Windows: worker processes re-import this file
    N_ATOMS = 98
    N_RUNS = 24          # one run per physical core

    # A spread of temperatures: cold runs (high beta) settle deep into a funnel,
    # hot runs (low beta) cross between funnels. 6 values, each used by 4 runs.
    # The LJ98 tetrahedral funnel is only the most stable one at low
    # temperature, so most runs are on the cold side.
    BETAS = [0.8, 1.0, 1.25, 1.5, 2.0, 2.5] * (N_RUNS // 6)
    MOVE = "mixed"       # 70% surface moves, 30% small moves of all atoms

    # Every run starts from its own random cluster
    starts = [random_cluster(n_atoms=N_ATOMS, characteristic_distance=2 ** (1 / 6),
                             density=0.5, min_separation=0.8, seed=1000 + i)
              for i in range(N_RUNS)]

    print(f"Racing {N_RUNS} runs to the LJ{N_ATOMS} global minimum "
          f"({LJ_GLOBAL_MINIMA[N_ATOMS]:.6f}), move '{MOVE}', "
          f"beta {sorted(set(BETAS))} ...", flush=True)
    race = bh_rec_std_clusters_parallel(starts, n_runs=N_RUNS, seed=0,
                                        local_optimizer_wrapper=lbfgs_lj_report,
                                        beta=BETAS, move=MOVE)
    # max_iter=None: every run continues until one of them finds the minimum

    print(f"Found: {race['success']}")
    print(f"Best energy: {race['best_energy']:.6f}")
    winner = race["runs"].query("success")
    if len(winner):
        print(f"Winning run: seed {race['winner_seed']}, "
              f"beta {winner['beta'].iloc[0]:g}, move {winner['move'].iloc[0]}")
    print(f"Time to solution: {race['time_to_solution'] / 3600:.2f} h")
    print(f"Steps over all runs: {race['total_iterations']:,}")
