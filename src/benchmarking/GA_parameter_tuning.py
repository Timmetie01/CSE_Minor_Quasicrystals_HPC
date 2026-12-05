#method based on https://doi.org/10.1109/NEMO56117.2023.10202293
import numpy as np
import matplotlib.pyplot as plt
from src.main_code.classes import LennardJones, Optimizer
import time as t
from tqdm import tqdm
from data.data_handling import read_LJwales_data
from pathlib import Path
import ast

#GA size tuning
def run_ga_size_tuning(N_atoms, N_runs, budget, filename=None):
    """
    Runs GA parameter sweep across (P, G) pairs with P * G == budget
    and saves results + metadata to a .npz file in `GA_Data/`.
    """
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "GA_Data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = data_dir / f"ga_size_N{N_atoms}_B{budget}_R{N_runs}.npz"
    else:
        filename = data_dir / filename

    Potential = LennardJones(1, 1)
    Opt = Optimizer(Potential)

    opt_pot = None
    if N_atoms <= 150:
        opt_pot = float(Potential.potential(read_LJwales_data(N_atoms)))

    # Prefix metadata keys with "meta_" so they stay separate from "(P, G)" keys
    npz_payload = {
        "meta_N_atoms": N_atoms,
        "meta_budget": budget,
        "meta_N_runs": N_runs,
        "meta_opt_pot": np.nan if opt_pot is None else opt_pot,
        "meta_elitism": 0.05,
        "meta_cutoff_perc": 0.5,
        "meta_max_frac": 0.5,
        "meta_mutation_prob": 0.25,
    }

    pop_sizes = [25,40]
    parameter_test = [(P, budget // P) for P in pop_sizes if budget // P >= 1]

    # JIT warmup on the exact solver path
    print("Warming up JIT...", end='', flush=True)
    Opt.genetic_algorithm(
        N_atoms=N_atoms, Pop_size=10, number_of_iterations=3,
        local_optimizer="lbfgs_njit", elitism=2,
        cutoff_perc=npz_payload["meta_cutoff_perc"],
        max_frac=npz_payload["meta_max_frac"],
        mutation_prob=npz_payload["meta_mutation_prob"],
        cube_length=N_atoms**(1/3)
    )
    print(" done.\n")

    t0 = t.time()
    for P, G in parameter_test:
        print(f"Testing P={P}, G={G}: ", end='', flush=True)
        run_energies = np.zeros(N_runs)
        for i in range(N_runs):
            coords = Opt.genetic_algorithm(
                N_atoms=N_atoms,
                Pop_size=P,
                number_of_iterations=G,
                local_optimizer="lbfgs_njit",
                elitism=max(1, int(npz_payload["meta_elitism"] * P)),
                cutoff_perc=npz_payload["meta_cutoff_perc"],
                max_frac=npz_payload["meta_max_frac"],
                mutation_prob=npz_payload["meta_mutation_prob"],
                cube_length=N_atoms**(1/3)
            )
            run_energies[i] = Potential.potential(coords)
            print(".", end='', flush=True)
        print()

        # Store each pair as its own 1D array
        npz_payload[f"({P}, {G})"] = run_energies

    np.savez(filename, **npz_payload)
    print(f"\nSaved results to '{filename}' in {t.time() - t0:.2f}s")
    return str(filename)

def _load_ga_file(filename):
    """ load .npz files and returns as dictionairy containing the metadata and results where the result are subdivided
    in (P,G) strings"""
    data = {"results": {}, "metadata": {}}

    with np.load(filename, allow_pickle=False) as archive:
        for key in archive.files:
            if key.startswith("meta_"):
                clean_key = key.removeprefix("meta_")
                val = archive[key].item()
                # Convert NaN back to None for opt_pot
                if clean_key == "opt_pot" and np.isnan(val):
                    val = None
                data["metadata"][clean_key] = val
            else:
                # Key is literally "(5, 200)" -> ast.literal_eval turns it into tuple (5, 200)
                pair = ast.literal_eval(key)
                data["results"][pair] = archive[key]
    return data

def plot_ga_size_tuning(filename):
    """
    Loads a single ga_size `.npz` benchmark file and plots the energy boxplot
    across all saved (P, G) pairs. Returns the loaded `data` dictionary.
    """
    data = _load_ga_file(filename)
    meta = data["metadata"]
    results = data["results"]

    N_atoms = meta["N_atoms"]
    budget = meta["budget"]
    opt_pot = meta["opt_pot"]

    sorted_pairs = sorted(results.keys(), key=lambda x: x[0])
    plot_arrays = [results[pair] for pair in sorted_pairs]

    run_counts = {len(arr) for arr in plot_arrays}
    if len(run_counts) == 1:
        total_runs = run_counts.pop()
        title_runs = f"{total_runs} runs each"
        labels = [f"P={P}\nG={G}" for P, G in sorted_pairs]
    else:
        title_runs = "varying runs"
        labels = [f"P={P}\nG={G}\n(n={len(results[(P, G)])})" for P, G in sorted_pairs]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(plot_arrays, tick_labels=labels, showmeans=True)
    ax.set_ylabel("Final Potential Energy")
    ax.set_xlabel("(Population Size P, Generations G)")
    ax.set_title(f"LJ_{N_atoms} Energy Comparison (P × G = {budget}, {title_runs})")
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    if opt_pot is not None:
        ax.axhline(opt_pot, color='red', linestyle='--', linewidth=1.2,
                   label=f"Global Min ({opt_pot:.4f})")
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()
    return data

def merge_ga_size_files(file1, file2, output_filename):
    """
    Merges two ga_size `.npz` files if all metadata (except N_runs) match.
    Supports both overlapping (P, G) pairs (concatenates runs) and distinct
    (P, G) pairs (combines keys), then saves to `GA_Data/{output_filename}`.
    """
    data1 = _load_ga_file(file1)
    data2 = _load_ga_file(file2)

    meta1 = data1["metadata"]
    meta2 = data2["metadata"]

    check_keys = ("N_atoms", "budget", "opt_pot", "elitism", "cutoff_perc", "max_frac", "mutation_prob")
    if not all(meta1.get(k) == meta2.get(k) for k in check_keys):
        print("Metadata mismatch between files. Aborting merge.")
        return None

    merged_results = dict(data1["results"])
    for pair, energies in data2["results"].items():
        if pair in merged_results:
            merged_results[pair] = np.concatenate([merged_results[pair], energies])
        else:
            merged_results[pair] = energies

    # Build flat .npz payload 
    run_counts = {len(arr) for arr in merged_results.values()}
    merged_n_runs = run_counts.pop() if len(run_counts) == 1 else max(run_counts)

    opt_pot = meta1["opt_pot"]
    npz_payload = {
        "meta_N_atoms": meta1["N_atoms"],
        "meta_budget": meta1["budget"],
        "meta_N_runs": merged_n_runs,
        "meta_opt_pot": np.nan if opt_pot is None else opt_pot,
        "meta_elitism": meta1["elitism"],
        "meta_cutoff_perc": meta1["cutoff_perc"],
        "meta_max_frac": meta1["max_frac"],
        "meta_mutation_prob": meta1["mutation_prob"],
    }

    for (P, G), energies in sorted(merged_results.items(), key=lambda x: x[0][0]):
        npz_payload[f"({P}, {G})"] = energies

    #Saves to GA_data 
    out_path = Path(output_filename)
    if not out_path.is_absolute() and out_path.parent == Path("."):
        data_dir = Path(__file__).resolve().parent / "GA_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / out_path

    np.savez(out_path, **npz_payload)
    print(f"Merged into '{out_path}' ({len(merged_results)} (P, G) configs).")
    return str(out_path)

def read_metadata(filename):
    file_data = _load_ga_file(filename)
    meta = file_data["metadata"]
    for keys in meta.keys():
        print(f"{keys} = {meta[keys]}")

# GA individual parameter tuning
def run_tune_param(
    param_name="cutoff_perc",
    low=0.0,
    high=0.9,
    n_steps=10,
    N_atoms=120,
    N_runs=50,
    fixed_kwargs=None,
    filename=None
):
    """
    Runs a parameter sweep across `n_steps` linearly spaced values of `param_name`
    in [low, high] for `N_runs` each, saving results and bookkeeping metadata
    to a `.npz` file in `GA_Data/`.
    """
    if fixed_kwargs is None:
        fixed_kwargs = {
            "local_optimizer": "lbfgs_njit",
            "elitism": 0.05,
            "cutoff_perc": 0.5,
            "max_frac": 0.5,
            "mutation_prob": 0.25,
            "cube_length": N_atoms**(1/3),
            "Pop_size": 100,
            "number_of_iterations": 10,
        }
        print("Using default fixed_kwargs.")

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "GA_Data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = data_dir / f"tune_{param_name}_N{N_atoms}_{low}-{high}_S{n_steps}_R{N_runs}.npz"
    else:
        filename = data_dir / filename

    Potential = LennardJones(1, 1)
    Opt = Optimizer(Potential)

    opt_pot = None
    if N_atoms <= 150:
        opt_pot = float(Potential.potential(read_LJwales_data(N_atoms)))

    # JIT warmup (convert proportional elitism to integer atom/individual count)
    warmup_P = 10
    warmup_kwargs = {
        **fixed_kwargs,
        "Pop_size": warmup_P,
        "number_of_iterations": 3,
        "elitism": max(1, int(fixed_kwargs["elitism"] * warmup_P)),
    }
    Opt.genetic_algorithm(N_atoms=N_atoms, **warmup_kwargs)

    grid = [round(float(v), 8) for v in np.linspace(low, high, n_steps)]

    # Build flat .npz payload (no pickle required)
    npz_payload = {
        "meta_param_name": param_name,
        "meta_N_atoms": N_atoms,
        "meta_N_runs": N_runs,
        "meta_opt_pot": np.nan if opt_pot is None else opt_pot,
    }

    bookkeeping_params = {
        "P": fixed_kwargs["Pop_size"],
        "G": fixed_kwargs["number_of_iterations"],
        "elitism": fixed_kwargs["elitism"],
        "cutoff_perc": fixed_kwargs["cutoff_perc"],
        "max_frac": fixed_kwargs["max_frac"],
        "mutation_prob": fixed_kwargs["mutation_prob"],
    }
    for k, v in bookkeeping_params.items():
        if k != param_name:
            npz_payload[f"meta_{k}"] = v

    t0 = t.time()
    print(f"Tuning {param_name} in [{low:.4f}, {high:.4f}] ({n_steps} steps):")
    for val in grid:
        run_kwargs = {**fixed_kwargs, param_name: val}
        # Convert proportional elitism to integer count for the solver
        P_current = run_kwargs["Pop_size"]
        run_kwargs["elitism"] = max(1, int(run_kwargs["elitism"] * P_current))

        print(f"{param_name}={val:.4f}: ", end="", flush=True)
        run_energies = np.zeros(N_runs)
        for r in range(N_runs):
            coords = Opt.genetic_algorithm(N_atoms=N_atoms, **run_kwargs)
            run_energies[r] = Potential.potential(coords)
            print(".", end="", flush=True)
        print()

        npz_payload[str(val)] = run_energies

    np.savez(filename, **npz_payload)
    print(f"\nSaved results to '{filename}' in {t.time() - t0:.2f}s")
    return str(filename)   

def _load_param_file(filename):
    """
    Loads a `.npz` parameter sweep file into a structured dictionary:
      data = {
          "results": {param_val: 1D np.ndarray of energies, ...},
          "metadata": {"param_name": ..., "N_atoms": ..., "N_runs": ..., ...}
      }
    """
    data = {"results": {}, "metadata": {}}

    with np.load(filename, allow_pickle=False) as archive:
        for key in archive.files:
            if key.startswith("meta_"):
                clean_key = key.removeprefix("meta_")
                val = archive[key].item()
                if clean_key == "opt_pot" and np.isnan(val):
                    val = None
                data["metadata"][clean_key] = val
            else:
                param_val = float(ast.literal_eval(key))
                data["results"][param_val] = archive[key]

    return data

def plot_tune_param(filenames):
    """
    Loads one or more `.npz` parameter sweep files from full path strings,
    merges runs if param_name, N_atoms, opt_pot, and tested values match,
    prints the best value and suggested next zoom range, and plots the boxplot.
    Returns the merged `data` dictionary (or None on mismatch).
    """
    if isinstance(filenames, (str, Path)):
        filenames = [filenames]

    merged_data = _load_param_file(filenames[0])
    ref_meta = merged_data["metadata"]
    ref_grid = sorted(merged_data["results"].keys())

    #merge check
    for fn in filenames[1:]:
        file_data = _load_param_file(fn)
        meta = file_data["metadata"]
        grid = sorted(file_data["results"].keys())

        same_header = (
            meta["param_name"] == ref_meta["param_name"]
            and meta["N_atoms"] == ref_meta["N_atoms"]
            and meta["opt_pot"] == ref_meta["opt_pot"]
            and len(grid) == len(ref_grid)
            and np.allclose(grid, ref_grid)
        )
        if not same_header:
            print(f"Metadata or grid mismatch in '{Path(fn).name}'. Aborting plot.")
            return None

        for val in ref_grid:
            merged_data["results"][val] = np.concatenate([
                merged_data["results"][val],
                file_data["results"][val],
            ])

    param_name = ref_meta["param_name"]
    N_atoms = ref_meta["N_atoms"]
    opt_pot = ref_meta["opt_pot"]
    total_runs = len(merged_data["results"][ref_grid[0]])
    merged_data["metadata"]["N_runs"] = total_runs

    # Compute summary & suggested next zoom range
    plot_arrays = [merged_data["results"][val] for val in ref_grid]
    medians = [np.median(arr) for arr in plot_arrays]
    best_idx = int(np.argmin(medians))
    best_val = ref_grid[best_idx]
    step = (ref_grid[1] - ref_grid[0]) if len(ref_grid) > 1 else 0.0
    next_low = max(0.0, best_val - step)
    next_high = best_val + step

    print(f"Best {param_name} = {best_val:.4f} (median E = {medians[best_idx]:.4f}, n={total_runs} runs)")
    print(f"Suggested next zoom range: low={next_low:.4f}, high={next_high:.4f}")

    # Plot boxplot
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(plot_arrays, tick_labels=[f"{v:.3f}" for v in ref_grid], showmeans=True)
    ax.set_title(f"LJ_{N_atoms} Parameter Sweep: {param_name} ({total_runs} runs)")
    ax.set_xlabel(param_name)
    ax.set_ylabel("Final Potential Energy")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    if opt_pot is not None:
        ax.axhline(opt_pot, color="red", linestyle="--", linewidth=1.2,
                   label=f"Global Min ({opt_pot:.4f})")
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()

    return merged_data

def main():
    #run_ga_size_tuning(N_atoms=120, N_runs=100, budget=1000,filename="2_ga_size_N120_B1000_R100.npz")
    plot_ga_size_tuning("C:/Users/Gebruiker/Documents/GitHub/CSE_Minor_Quasicrystals_HPC/src/benchmarking/GA_data/GA_SizeTune_LJ120.npz")
main()

