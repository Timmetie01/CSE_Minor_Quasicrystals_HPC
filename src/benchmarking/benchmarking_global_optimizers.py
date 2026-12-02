import numpy as np
import matplotlib.pyplot as plt
from src.main_code.classes import LennardJones, Optimizer
from src.main_code.local_optimizers import bfgs
import time as t
from tqdm import tqdm
from data.data_handling import read_LJwales_data
import pytest




def compare_single_cluster_size(N_atoms, N_runs):
    #Arrays constisting of the times [0,:] and if they converged to the global minimum [1,:] (1=True, 0=False)
    basin_hopping = np.zeros((2, N_runs))
    genetic_algorithm = np.zeros((2, N_runs))
    parallel_tempering = np.zeros((2, N_runs))
    parallel_tempering_numba = np.zeros((2, N_runs))
    simulated_annealing = np.zeros((2, N_runs))

    Potential = LennardJones(1,1)
    Opt = Optimizer(Potential)
    opt_pot = Potential.potential(read_LJwales_data(N_atoms))

    #Ensure all jit-compiled functions are done compiling
    print(f"performing JIT-compilation: ", end='', flush=True)
    print("BH...", end='', flush=True)
    Opt.basin_hopping(N_atoms, max_iter=2)
    print("GA...", end='', flush=True)
    Opt.genetic_algorithm(N_atoms, number_of_iterations=10) 
    print("PT...", end='', flush=True)
    Opt.parallel_tempering_numba(N_atoms, N_sweeps=10)
    print("Done!")

    for i in range(N_runs):
        print(f"Run {i+1}: ", end='', flush=True)
        print("BH...", end='', flush=True)
        t0 = t.time()
        coords = Opt.basin_hopping(N_atoms, bfgs.lbfgs_njit, max_iter=6400, perturbation_type="random")
        basin_hopping[0,i] = t.time() - t0
        basin_hopping[1,i] = (1 if Potential.potential(coords) == pytest.approx(opt_pot) else 0)

        print("GA...", end='', flush=True)

        t0 = t.time()
        coords = Opt.genetic_algorithm(N_atoms, number_of_iterations=20)
        genetic_algorithm[0,i] = t.time() - t0
        genetic_algorithm[1,i] = (1 if Potential.potential(coords) == pytest.approx(opt_pot) else 0)

        print("PT...", end='', flush=True)

        t0 = t.time()
        coords = Opt.parallel_tempering_numba(N_atoms, N_sweeps=300000)
        parallel_tempering_numba[0,i] = t.time() - t0
        parallel_tempering_numba[1,i] = (1 if Potential.potential(coords) == pytest.approx(opt_pot) else 0)

        print("Done!")


    methods = [basin_hopping, genetic_algorithm, parallel_tempering_numba]
    labels = ["Basin Hopping", "Genetic Algorithm", "Parallel Tempering (Numba)"]

    times = [m[0, :] for m in methods]
    hits = [int(np.sum(m[1, :])) for m in methods]
    hit_rates = [100.0 * h / N_runs for h in hits]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Runtime distribution + individual run dots
    ax1.boxplot(times, tick_labels=labels, showfliers=False)
    for idx, t_arr in enumerate(times, start=1):
        ax1.scatter(np.full_like(t_arr, idx), t_arr, alpha=0.7, zorder=3)
    ax1.set_ylim(ymin=0)
    ax1.set_title(f"Runtime Distribution (N={N_atoms}, {N_runs} runs)")
    ax1.set_ylabel("Time spent running (s)")
    ax1.tick_params(axis="x", rotation=20)
    ax1.grid(ls="--", alpha=0.6)

    # Right: Global minimum hit count / percentage
    bars = ax2.bar(labels, hit_rates, color="steelblue")
    ax2.axhline(95, color="red", ls="--", label="95% target")
    ax2.set_ylim(0, 110)
    ax2.set_title("Global Minimum Success Rate")
    ax2.set_ylabel("Reached Global Minimum (%)")
    ax2.tick_params(axis="x", rotation=20)
    ax2.grid(ls="--", alpha=0.6)
    ax2.legend()

    for bar, h in zip(bars, hits):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{h}/{N_runs}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    compare_single_cluster_size(N_atoms=50, N_runs=10)
    

