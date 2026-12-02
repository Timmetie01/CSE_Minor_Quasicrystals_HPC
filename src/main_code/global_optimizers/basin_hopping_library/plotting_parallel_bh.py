"""
Experiments and plots for the parallel basin-hopping results.

0. check_difficulty        how often ONE run with a fixed number of steps finds
                           the known minimum, per cluster size: use it to pick a
                           size that is hard for basin hopping.
1. plot_benchmark_summary  time, success rate and iterations against cluster size,
                           read from the CSV files that the benchmark saves.
2. run_scaling             runs the same benchmark on 1, 2, 4, ... workers and
   plot_scaling            plots the speed-up and parallel efficiency.
3. run_opt_scaling         weak and strong scaling of basin_hopping_opt with a fixed
   plot_opt_scaling        number of steps, including the search quality.

All run_* functions save their measurements to CSV after every measurement, so a
crash or interruption never loses finished work, and the plots can be remade later.
On Windows, call the run_* functions inside  if __name__ == "__main__":
"""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from src.main_code.global_optimizers.basin_hopping_library.basin_hopping import (
    LJ_GLOBAL_MINIMA,
    random_cluster,
)
from src.main_code.global_optimizers.basin_hopping_library.parallelized_bh import (
    basin_hopping_opt_parallel,
    benchmark_bh_parallel,
    benchmark_bh_parallel_sizes,
    bh_rec_std_clusters_parallel,
)

# Absolute paths, so the files end up in the project's data folder no matter
# which folder the program is started from.
# This file is in project/src/main_code/global_optimizers/basin_hopping_library/
PROJECT_ROOT = Path(__file__).resolve().parents[4]
BASE_DIR = PROJECT_ROOT / "data" / "records" / "LJ" / "1.0_1.0" / "methods" / "basin_hopping_parallel"
PLOT_DIR = BASE_DIR / "plots_parallel"
BASE_DIR.mkdir(parents=True, exist_ok=True)

COLOR = "#257de0"         # one series per panel, so one colour
REFERENCE = "#7a7a7a"     # ideal-scaling and known-minimum reference lines
SUCCESS_TOL = 1e-5        # |E - E_known| below this counts as finding the minimum


# Plot helpers


def _style(ax, xlabel, ylabel):
    """Recessive grid and axes, so the data stands out."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _integer_ticks(ax, values):
    """Ticks exactly at the measured worker counts, written as plain numbers."""
    ax.xaxis.set_major_locator(FixedLocator(list(values)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def _plain_log_y(ax):
    """Log y-axis labelled at 1, 2 and 5 x 10^n, written as plain numbers."""
    def label(y, _):
        mantissa = round(y / 10 ** np.floor(np.log10(y)), 6)
        return f"{y:g}" if mantissa in (1, 2, 5) else ""
    ax.yaxis.set_major_formatter(FuncFormatter(label))
    ax.yaxis.set_minor_formatter(FuncFormatter(label))


def _line(ax, x, y, **kwargs):
    ax.plot(x, y, color=COLOR, linewidth=2, marker="o", markersize=6, **kwargs)


def _save(fig, name):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):                     # PDF for Overleaf
        fig.savefig(PLOT_DIR / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Saved {PLOT_DIR / name}.png and .pdf")


def _found(energy, n_atoms):
    """True if the energy matches the known LJ global minimum."""
    return n_atoms in LJ_GLOBAL_MINIMA and abs(energy - LJ_GLOBAL_MINIMA[n_atoms]) <= SUCCESS_TOL


# 0. Which cluster size is hard for basin hopping?

def check_difficulty(sizes, steps=3000, n_trials=10, n_workers=None):
    """
    For every size, runs n_trials independent single runs with `steps` steps
    (in parallel, one run per trial) and counts how many find the known
    global minimum. A good size for the scaling experiments is one where only a
    few single runs succeed. Saves difficulty_{steps}steps.csv.
    """
    rows = []
    for n in sizes:
        start = random_cluster(n, seed=30_000 + n)
        _, _, runs, wall_time = basin_hopping_opt_parallel(
            start, n_trials, 0, max_iter=steps, n_workers=n_workers)
        successes = sum(_found(E, n) for E in runs["best_energy"])
        rows.append({"N": n, "trials": n_trials, "successes": successes,
                     "success_rate": successes / n_trials,
                     "median_gap": (runs["best_energy"] - LJ_GLOBAL_MINIMA[n]).median(),
                     "wall_time": wall_time})
        print(f"LJ{n}: {successes}/{n_trials} single runs found the minimum "
              f"with {steps} steps (median gap {rows[-1]['median_gap']:.3f}, "
              f"{wall_time:.1f} s)")
        pd.DataFrame(rows).to_csv(BASE_DIR / f"difficulty_{steps}steps.csv", index=False)
    return pd.DataFrame(rows)


# 1. Benchmark results against cluster size

def plot_benchmark_summary(sizes, n_runs, data_dir=BASE_DIR / "run_times_for_global_min"):
    """
    Reads {n}atoms_{n_runs}runs.csv for every size (written by
    benchmark_bh_parallel or benchmark_bh_parallel_sizes) and plots against N:
    the median time to the global minimum with the 25-75 % range, the success
    rate, and the median number of iterations.
    """
    rows = []
    for n in sorted(sizes):
        df = pd.read_csv(Path(data_dir) / f"{n}atoms_{n_runs}runs.csv")
        ok = df[df["success"]] if "success" in df else df
        rows.append({
            "N": n,
            "time_median": ok["time_seconds"].median(),
            "time_q1": ok["time_seconds"].quantile(0.25),
            "time_q3": ok["time_seconds"].quantile(0.75),
            "success_rate": 100 * len(ok) / len(df),
            "iter_median": ok["iterations"].median(),
        })
    s = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    ax = axes[0]
    ax.fill_between(s["N"], s["time_q1"], s["time_q3"], color=COLOR, alpha=0.2,
                    linewidth=0, label="25–75 % of runs")
    _line(ax, s["N"], s["time_median"], label="median")
    ax.set_yscale("log")
    _plain_log_y(ax)
    ax.legend(frameon=False)
    _style(ax, "Cluster size N", "Time to global minimum (s)")

    ax = axes[1]
    _line(ax, s["N"], s["success_rate"])
    ax.set_ylim(0, 105)
    _style(ax, "Cluster size N", "Runs that found the minimum (%)")

    ax = axes[2]
    _line(ax, s["N"], s["iter_median"])
    ax.set_yscale("log")
    _plain_log_y(ax)
    _style(ax, "Cluster size N", "Median iterations")

    fig.suptitle(f"Basin hopping on Lennard-Jones clusters ({n_runs} runs per size)")
    _save(fig, f"benchmark_summary_{n_runs}runs")
    return s


# 2. Strong scaling of the benchmark: the same runs on more workers

def run_scaling(n_atoms, n_runs, worker_counts, max_iter=30_000):
    """
    Runs the same benchmark (same seeds, same runs) with each number of workers
    and records the wall time. Saves scaling_{n_atoms}atoms_{n_runs}runs.csv.
    """
    path = BASE_DIR / f"scaling_{n_atoms}atoms_{n_runs}runs.csv"
    rows = []
    for w in worker_counts:
        t0 = perf_counter()
        benchmark_bh_parallel(n_atoms, n_runs, w, max_iter=max_iter,
                              base_dir=BASE_DIR / "scaling_runs" / f"{w}workers")
        rows.append({"workers": w, "wall_time": perf_counter() - t0})
        print(f"{w} workers: {rows[-1]['wall_time']:.1f} s")
        pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def plot_scaling(n_atoms, n_runs):
    """Speed-up and parallel efficiency against the number of workers."""
    df = pd.read_csv(BASE_DIR / f"scaling_{n_atoms}atoms_{n_runs}runs.csv")
    w1 = df["workers"].min()
    t1 = df.loc[df["workers"] == w1, "wall_time"].iloc[0]
    df["speedup"] = t1 / df["wall_time"] * w1
    df["efficiency"] = 100 * df["speedup"] / df["workers"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    ax = axes[0]
    ax.plot(df["workers"], df["workers"], color=REFERENCE, linestyle="--",
            linewidth=1.5, label="ideal")
    _line(ax, df["workers"], df["speedup"], label="measured")
    ax.legend(frameon=False)
    _integer_ticks(ax, df["workers"])
    _style(ax, "Number of workers", "Speed-up")

    ax = axes[1]
    ax.axhline(100, color=REFERENCE, linestyle="--", linewidth=1.5)
    _line(ax, df["workers"], df["efficiency"])
    ax.set_ylim(0, 110)
    _integer_ticks(ax, df["workers"])
    _style(ax, "Number of workers", "Parallel efficiency (%)")

    fig.suptitle(f"Strong scaling of the benchmark: {n_runs} basin-hopping runs, LJ{n_atoms}")
    _save(fig, f"scaling_{n_atoms}atoms_{n_runs}runs")
    return df


# 3. Weak and strong scaling of basin_hopping_opt (fixed number of steps)

def run_opt_scaling(n_atoms, steps, worker_counts, mode, n_repeats=10):
    """
    Scaling of basin_hopping_opt_parallel with one run per worker.

    mode = "weak":   every run does `steps` steps, so the total work grows
                     with the number of workers. Ideal: the wall time stays constant.
    mode = "strong": the runs share `steps` steps in total, so each run does
                     steps // k. Ideal: the wall time drops as 1/k.

    Each setting is repeated n_repeats times from different random starting
    structures (the same starts for every worker count).
    Saves opt_{mode}_scaling_{n_atoms}atoms_{steps}steps.csv after every measurement.
    """
    if mode not in ("weak", "strong"):
        raise ValueError("mode must be 'weak' or 'strong'")

    path = BASE_DIR / f"opt_{mode}_scaling_{n_atoms}atoms_{steps}steps.csv"
    rows = []
    for rep in range(n_repeats):
        start = random_cluster(n_atoms, seed=20_000 + rep)
        for k in worker_counts:
            steps_per_run = steps if mode == "weak" else steps // k
            _, best_energy, runs, wall_time = basin_hopping_opt_parallel(
                start, k, 1000 * rep, max_iter=steps_per_run, n_workers=k)
            rows.append({
                "workers": k, "repeat": rep, "steps_per_run": steps_per_run,
                "total_steps": steps_per_run * k, "wall_time": wall_time,
                "best_energy": best_energy, "found_minimum": _found(best_energy, n_atoms),
            })
            print(f"{mode} | LJ{n_atoms} | repeat {rep} | {k} workers x {steps_per_run} "
                  f"steps: {wall_time:.1f} s, best E = {best_energy:.6f}")
            pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def plot_opt_scaling(n_atoms, steps, mode):
    """
    Four panels against the number of workers (medians over the repeats):
      weak:   wall time (ideal: flat), weak efficiency T1/Tk,
      strong: speed-up (ideal: k), strong efficiency,
      both:   best energy found (with the known minimum) and the percentage of
              repeats that found the known global minimum.
    """
    df = pd.read_csv(BASE_DIR / f"opt_{mode}_scaling_{n_atoms}atoms_{steps}steps.csv")
    s = df.groupby("workers").agg(time=("wall_time", "median"),
                                  energy=("best_energy", "median"),
                                  success=("found_minimum", "mean"),
                                  repeats=("repeat", "count")).reset_index()
    t1 = s["time"].iloc[0]
    k = s["workers"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 3.9))

    ax = axes[0]
    if mode == "weak":
        ax.axhline(t1, color=REFERENCE, linestyle="--", linewidth=1.5, label="ideal")
        _line(ax, k, s["time"], label="measured (median)")
        ax.set_ylim(bottom=0)
        _style(ax, "Number of workers", "Wall time (s)")
        efficiency = 100 * t1 / s["time"]
    else:
        speedup = t1 / s["time"]
        ax.plot(k, k, color=REFERENCE, linestyle="--", linewidth=1.5, label="ideal")
        _line(ax, k, speedup, label="measured (median)")
        _style(ax, "Number of workers", "Speed-up")
        efficiency = 100 * speedup / k
    ax.legend(frameon=False)
    _integer_ticks(ax, k)

    ax = axes[1]
    ax.axhline(100, color=REFERENCE, linestyle="--", linewidth=1.5)
    _line(ax, k, efficiency)
    ax.set_ylim(0, 110)
    _integer_ticks(ax, k)
    _style(ax, "Number of workers", f"{mode.capitalize()}-scaling efficiency (%)")

    ax = axes[2]
    if n_atoms in LJ_GLOBAL_MINIMA:
        ax.axhline(LJ_GLOBAL_MINIMA[n_atoms], color=REFERENCE, linestyle="--",
                   linewidth=1.5, label="known global minimum")
        ax.legend(frameon=False)
    _line(ax, k, s["energy"])
    _integer_ticks(ax, k)
    _style(ax, "Number of workers", "Best energy found (median)")

    ax = axes[3]
    _line(ax, k, 100 * s["success"])
    ax.set_ylim(-5, 105)
    _integer_ticks(ax, k)
    _style(ax, "Number of workers",
           f"Found global minimum (% of {int(s['repeats'].iloc[0])} repeats)")

    if mode == "weak":
        title = f"Weak scaling: {steps} steps per run, LJ{n_atoms}"
    else:
        title = f"Strong scaling: {steps} steps shared by all runs, LJ{n_atoms}"
    fig.suptitle(title)
    _save(fig, f"opt_{mode}_scaling_{n_atoms}atoms_{steps}steps")
    return s

def plot_if_ready(plot_function, **kwargs):
    """Make a plot, or skip it with a message if its data does not exist yet."""
    try:
        plot_function(**kwargs)
    except FileNotFoundError as err:
        print(f"Skipped {plot_function.__name__}: no data yet ({Path(err.filename).name})")

if __name__ == "__main__":
    # Switch each experiment on or off. Every experiment saves its data to CSV,
    # so a finished one can be switched off and only its plot remade.
    RUN_DIFFICULTY = False      # 1. which cluster size is hard for one walker?
    RUN_BENCHMARK = True       # 2. benchmark over cluster sizes
    RUN_SCALING = True         # 3. strong scaling of the benchmark
    RUN_OPT_SCALING = True     # 4. weak and strong scaling of basin_hopping_opt

    # Worker counts: at most the 24 physical cores. They divide both 3000 steps
    # and 48 runs, so the work is shared evenly at every count.
    COUNTS = [1, 2, 4, 8, 12, 24]
    HARD_N = 60                # set this to the size chosen from step 1

    # 1. Find a size where only a few of 10 single walkers (3000 steps) succeed
    if RUN_DIFFICULTY:
        check_difficulty(sizes=[50, 60, 70, 75, 80], steps=3000, n_trials=10)

    # 2. Benchmark: 100 runs per size, all sizes in one pool, then the summary plot
    if RUN_BENCHMARK:
        benchmark_bh_parallel_sizes(range(10, 51, 10), n_runs=100, n_workers=24,
                                    max_iter=30_000,
                                    base_dir=BASE_DIR)
    plot_if_ready(plot_benchmark_summary, sizes=range(10, 51, 10), n_runs=100)

    # 3. Strong scaling of the benchmark: the same 48 LJ50 runs on 1 ... 24 workers
    if RUN_SCALING:
        run_scaling(n_atoms=50, n_runs=48, worker_counts=COUNTS)
    plot_if_ready(plot_scaling, n_atoms=50, n_runs=48)

    # 4. Weak and strong scaling of basin_hopping_opt with 3000 steps,
    #    for LJ50 (the earlier baseline) and the hard size
    for n in (50, HARD_N):
        for mode in ("weak", "strong"):
            if RUN_OPT_SCALING:
                run_opt_scaling(n_atoms=n, steps=3000, worker_counts=COUNTS,
                                mode=mode, n_repeats=10)
            plot_if_ready(plot_opt_scaling, n_atoms=n, steps=3000, mode=mode)