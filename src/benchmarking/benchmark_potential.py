import numpy as np
import time
import pytest
import matplotlib.pyplot as plt
from src.main_code.potentials_calculations import cluster_potential, cluster_potential_gradient
from tests.test_potential import simplified_cluster_potential, simplified_cluster_potential_gradient
import time
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

from src.main_code.potentials_calculations import (
    make_lennard_jones_potential, 
    make_lennard_jones_derivative, 
    make_oscillating_pair_potential, 
    make_oscillating_pair_derivative, 
    get_oscillating_pair_spline_coefficients, 
    make_tapered_oscillating_pair_potential, 
    make_tapered_oscillating_pair_derivative)


def benchmark_fn(fn, args=(), repeats=500, warmup=50):
    '''
    Measure the execution time of a function across repeated calls and return
    summary statistics in microseconds.

    Performs unrecorded warm-up iterations to stabilize CPU caches and clock
    speeds before timing each call individually.

    :param fn: callable,
        The function to benchmark.
    :param args: tuple, optional,
        Positional arguments unpacked and passed to `fn` on each call.
        Defaults to an empty tuple `()`.
    :param repeats: int, optional,
        Number of timed executions used to compute the statistics.
        Defaults to 500.
    :param warmup: int, optional,
        Number of untimed warm-up executions run prior to measurement.
        Defaults to 50.
    :returns: dict[str, float],
        A dictionary containing execution time statistics in microseconds (µs):
        - ``mean_us``: Arithmetic mean runtime across all repeats.
        - ``median_us``: Median (50th percentile) runtime, robust to OS jitter.
        - ``min_us``: Minimum (best-case) observed runtime.
    '''
    for _ in range(warmup):
        fn(*args)

    times_us = np.empty(repeats, dtype=float)
    for i in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times_us[i] = (t1 - t0) * 1e6  # microseconds (µs)

    return {
        "mean_us": float(np.mean(times_us)),
        "median_us": float(np.median(times_us)),
        "min_us": float(np.min(times_us)),
    }


def print_table(title, results):
    '''
    Format and print benchmark timing statistics as an aligned table.

    :param title: str,
        Heading printed above the table.
    :param results: dict[str, dict[str, float]],
        Mapping from function labels to timing summary dictionaries (as
        returned by ``benchmark_fn``). Each inner dictionary must contain
        the keys ``"mean_us"``, ``"median_us"``, and ``"min_us"``.
    :returns: None
    '''
    print(f"\n{title}")
    print("-" * 76)
    print(f"{'Function':<44} {'Mean (µs)':>10} {'Median (µs)':>11} {'Min (µs)':>9}")
    print("-" * 76)
    for name, stats in results.items():
        print(
            f"{name:<44} "
            f"{stats['mean_us']:>10.2f} "
            f"{stats['median_us']:>11.2f} "
            f"{stats['min_us']:>9.2f}"
        )


def run_benchmarks():
    '''
    Run a three-stage benchmark comparing raw and tapered
    oscillating pair potential and derivative implementations.

    Evaluates performance with fixed parameters (``frequency=7.5``,
    ``phase_shift=0.59``) and prints formatted summary tables in microseconds:
    1. **Factory overhead** (5,000 repeats): Time to instantiate each ``make_*``
       callable, including spline coefficient precomputation for the tapered
       variants.
    2. **Scalar evaluation** (5,000 repeats): Single-point latency at
       ``r = 1.5`` (inside the core region).
    3. **Array evaluation** (500 repeats): Vectorized throughput across
       ``N = 100,000`` points spanning ``[0.85, 2.92]`` (core and spline tail).

    :returns: None
    '''
    freq, phase = 7.5, 0.59

    # 1. Compare the make_* factory functions themselves
    factory_results = {
        "make_oscillating_pair_potential": benchmark_fn(
            make_oscillating_pair_potential, (freq, phase), repeats=5000
        ),
        "make_oscillating_pair_derivative": benchmark_fn(
            make_oscillating_pair_derivative, (freq, phase), repeats=5000
        ),
        "make_smoothed_oscillating_pair_potential": benchmark_fn(
            make_tapered_oscillating_pair_potential, (freq, phase), repeats=5000
        ),
        "make_smoothed_oscillating_pair_derivative": benchmark_fn(
            make_tapered_oscillating_pair_derivative, (freq, phase), repeats=5000
        ),
    }
    print_table("1. FACTORY COMPARISON (creating the functions)", factory_results)

    # Create the four r-only functions once
    opp = make_oscillating_pair_potential(freq, phase)
    opd = make_oscillating_pair_derivative(freq, phase)
    sopp = make_tapered_oscillating_pair_potential(freq, phase)
    sopd = make_tapered_oscillating_pair_derivative(freq, phase)

    # 2a. Compare the returned r-only functions on a single scalar r
    r_scalar = 1.5
    scalar_results = {
        "opp(r)  [unsmoothed potential]": benchmark_fn(opp, (r_scalar,), repeats=5000),
        "opd(r)  [unsmoothed derivative]": benchmark_fn(opd, (r_scalar,), repeats=5000),
        "sopp(r) [smoothed potential]": benchmark_fn(sopp, (r_scalar,), repeats=5000),
        "sopd(r) [smoothed derivative]": benchmark_fn(sopd, (r_scalar,), repeats=5000),
    }
    print_table("2a. EVALUATOR COMPARISON — SCALAR (r = 1.5)", scalar_results)

    # 2b. Compare the returned r-only functions on a large array of r
    r_array = np.linspace(0.85, 2.92, 100_000)
    array_results = {
        "opp(r)  [unsmoothed potential]": benchmark_fn(opp, (r_array,), repeats=500),
        "opd(r)  [unsmoothed derivative]": benchmark_fn(opd, (r_array,), repeats=500),
        "sopp(r) [smoothed potential]": benchmark_fn(sopp, (r_array,), repeats=500),
        "sopd(r) [smoothed derivative]": benchmark_fn(sopd, (r_array,), repeats=500),
    }
    print_table("2b. EVALUATOR COMPARISON — ARRAY (N = 100,000)", array_results)

def plot_cutoff_benchmarks(N=100_000, repeats=200):
    '''
    Benchmark and plot median evaluation runtimes across increasing maximum
    pair distances `r_max` for Lennard-Jones, raw oscillating
    pair, and tapered oscillating pair functions.

    Evaluates all functions on linearly spaced arrays of fixed length ``N``
    over ``[0.85, r_max]`` using ``frequency=7.5`` and ``phase_shift=0.59``.
    Sampling density is concentrated around the spline region
    (``[cutoff, r_end]``) to resolve the runtime crossover before extending
    sparsely to ``r_max = 20.0``. Displays a two-panel figure (potentials on
    the left, derivatives on the right) with median runtimes in milliseconds
    (ms) and vertical markers at the spline start and end boundaries.

    :param N: int, optional,
        Number of grid points in each evaluated distance array ``r_arr``.
        Defaults to 100,000.
    :param repeats: int, optional,
        Number of timed repetitions passed to ``benchmark_fn`` for each
        ``r_max`` value. Defaults to 200.
    :returns: None
    '''
    freq, phase = 7.5, 0.59
    cutoff, width, *_ = get_oscillating_pair_spline_coefficients(freq, phase)
    r_end = cutoff + width

    opp = make_oscillating_pair_potential(freq, phase)
    opd = make_oscillating_pair_derivative(freq, phase)
    sopp = make_tapered_oscillating_pair_potential(freq, phase)
    sopd = make_tapered_oscillating_pair_derivative(freq, phase)
    LJp = make_lennard_jones_potential()
    LJd = make_lennard_jones_derivative()

    # Dense sampling near cutoff/r_end to capture the crossover, sparser at large r_max
    r_max_values = np.unique(
        np.concatenate([
            np.linspace(1.5, r_end * 1.3, 12),
            np.linspace(r_end * 1.3, 20.0, 15),
        ])
    )

    t_opp, t_sopp = [], []
    t_opd, t_sopd = [], []
    t_LJp, t_LJd = [], []

    for r_max in r_max_values:
        r_arr = np.linspace(0.85, r_max, N)
        t_opp.append(benchmark_fn(opp, (r_arr,), repeats=repeats)["median_us"] / 1e3)
        t_sopp.append(benchmark_fn(sopp, (r_arr,), repeats=repeats)["median_us"] / 1e3)
        t_opd.append(benchmark_fn(opd, (r_arr,), repeats=repeats)["median_us"] / 1e3)
        t_sopd.append(benchmark_fn(sopd, (r_arr,), repeats=repeats)["median_us"] / 1e3)
        t_LJp.append(benchmark_fn(LJp, (r_arr,), repeats=repeats)["median_us"] / 1e3)
        t_LJd.append(benchmark_fn(LJd, (r_arr,), repeats=repeats)["median_us"] / 1e3)


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    # Left panel: Potential V(r)
    ax1.plot(r_max_values, t_LJp, color="darkblue", markersize=4, label="Lennard-Jones potential")
    ax1.plot(r_max_values, t_opp, color="firebrick", marker="o", markersize=4, label="oscillating pair potential")
    ax1.plot(r_max_values, t_sopp, color="darkgreen", linestyle="--", marker="s", markersize=4, label="tapered oscillating pair potential")
    ax1.axvline(cutoff, color="gray", linestyle=":", linewidth=1.2, label=f"Start of spline ({cutoff:.2f})")
    ax1.axvline(r_end, color="black", linestyle="-.", linewidth=1.2, label=f"End of spline ({r_end:.2f})")
    ax1.set_title("Potential Evaluation Time")
    ax1.set_xlabel("Maximum distance $r_{\\max}$")
    ax1.set_ylabel("Median runtime (ms)")
    ax1.grid(ls="--", alpha=0.6)
    ax1.legend()

    # Right panel: Derivative dV/dr
    ax2.plot(r_max_values, t_LJd, color="darkblue", markersize=4, label="Lennard-Jones derivative")
    ax2.plot(r_max_values, t_opd, color="firebrick", marker="o", markersize=4, label="oscillating pair derivative")
    ax2.plot(r_max_values, t_sopd, color="darkgreen", linestyle="--", marker="s", markersize=4, label="tapered oscillating pair derivative")
    ax2.axvline(cutoff, color="gray", linestyle=":", linewidth=1.2, label=f"Start of spline ({cutoff:.2f})")
    ax2.axvline(r_end, color="black", linestyle="-.", linewidth=1.2, label=f"End of spline ({r_end:.2f})")
    ax2.set_title("Derivative Evaluation Time")
    ax2.set_xlabel("Maximum distance $r_{\\max}$")
    ax2.grid(ls="--", alpha=0.6)
    ax2.legend()

    fig.suptitle(f"Runtime Scaling vs. $r_{{\\max}}$ (N = {N:,} points)", fontsize=13)
    plt.tight_layout()
    plt.show()






def cluster_potential_benchmark():
    '''
    Benchmarking function that compares the execution time of the optimized cluster_potential function against a simplified, elementary implementation using double for loops. 
    It measures the execution time for different numbers of particles and plots the results. It also verifies that both implementations yield the same potential value for the same set of coordinates, for the comparison to make sense
    '''
    atom_count = np.arange(2, 200, 2)
    t_elementary_pot = np.zeros_like(atom_count, dtype=float)
    t_optimized_pot = np.zeros_like(atom_count, dtype=float)
    t_elementary_grad = np.zeros_like(atom_count, dtype=float)
    t_optimized_grad = np.zeros_like(atom_count, dtype=float)

    np.random.seed(0)  #reproducibility
    for i, n_particles in enumerate(atom_count):
        coords = np.random.rand(n_particles, 3) * 5 #Slightly spaced out coordinates 

        t_start = time.time()
        simplified_potential = simplified_cluster_potential(coords)
        t_elementary_pot[i] = time.time() - t_start

        t_start = time.time()
        optimized_potential = cluster_potential(coords)
        t_optimized_pot[i] = time.time() - t_start

        t_start = time.time()
        simplified_grad = simplified_cluster_potential_gradient(coords)
        t_elementary_grad[i] = time.time() - t_start

        t_start = time.time()
        optimized_grad = cluster_potential_gradient(coords)
        t_optimized_grad[i] = time.time() - t_start

        assert optimized_potential == pytest.approx(simplified_potential), "The two methods should yield the same result."
        assert optimized_grad == pytest.approx(simplified_grad), "The two methods should yield the same result."

    plt.plot(atom_count, t_elementary_pot, label='Simplified Potential calculator', marker='o')
    plt.plot(atom_count, t_optimized_pot, label='Optimized Potential calculator', marker='x')
    plt.plot(atom_count, t_elementary_grad, label='Simplified Gradient calculator', marker='s')
    plt.plot(atom_count, t_optimized_grad, label='Optimized Gradient calculator', marker='+')
    plt.xlabel('Number of Particles')
    plt.ylabel('Execution Time (s)')
    plt.title('Performance Comparison of Potential and Potential Gradient Calculators')
    plt.grid(ls='--')
    plt.legend()
    plt.show()


cluster_potential_benchmark()
plot_cutoff_benchmarks()