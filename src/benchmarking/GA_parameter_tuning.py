#method based on https://doi.org/10.1109/NEMO56117.2023.10202293
import ast
import json
import time as t
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI

from src.main_code.classes import LennardJones, OscillatingPair
from src.main_code.local_optimizers.bfgs import lbfgs_njit
from src.main_code.global_optimizers.ga_parallel import parallel_genetic_algorithm
from data.data_handling import read_LJwales_data  


def run_ga_size_tuning_parallel(
    N_atoms,
    N_runs,
    budget,
    pop_sizes=None,
    filename=None,
    elitism=1,
    cutoff_perc=0.5,
    max_frac=0.2,
    p_crossover=0.9,
    potential= LennardJones(1,1),
    lennard_jones_table = False
):
    """
    Runs a parallel MPI GA sweep across (P, G) pairs where P * G == budget
    (mapping to `pop_size=P` and `total_evaluations=P * G`) and saves results +
    metadata to a human-readable `.json` file in `GA_Data/`.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    num_workers = comm.Get_size() - 1

    if pop_sizes is None:
        pop_sizes = [25, 40]

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "GA_Data"
    if rank == 0:
        data_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filepath = data_dir / f"ga_size_N{N_atoms}_B{budget}_R{N_runs}.json"
    else:
        filepath = data_dir / filename


    opt_pot = None
    if rank == 0 and N_atoms <= 150 and lennard_jones_table == True:
        opt_pot = float(potential.potential(read_LJwales_data(N_atoms)))

    # Filter pairs so G >= 1 and P >= num_workers (prevents _parallel_ga_master from overriding P)
    valid_pairs = []
    for P in pop_sizes:
        G = budget // P
        if G < 1:
            continue
        if P < num_workers:
            if rank == 0:
                print(f"Skipping P={P}: must be >= num_workers ({num_workers}).")
            continue
        valid_pairs.append((P, G))

    # JIT warmup: ALL ranks must enter this collective call
    if rank == 0:
        print("Warming up JIT...", end="", flush=True)

    parallel_genetic_algorithm(
        atom_count=N_atoms,
        potential=potential,
        pop_size=max(10, num_workers),
        total_evaluations=max(20, 2 * num_workers),
        local_optimizer=lbfgs_njit,
        p_crossover=p_crossover,
        cutoff_perc=cutoff_perc,
        max_frac=max_frac,
        elitism=elitism,
        box_length=N_atoms ** (1 / 3),
        log_info=False,      
    )

    if rank == 0:
        print(" done.\n")

    results = {}
    t0 = t.time()

    for P, G in valid_pairs:
        total_evals = P * G
        if rank == 0:
            print(f"Testing P={P}, G={G} (total_evaluations={total_evals}): ", end="", flush=True)
            run_energies = np.zeros(N_runs)

        for i in range(N_runs):
            # Collective MPI call: every rank participates
            pop = parallel_genetic_algorithm(
                atom_count=N_atoms,
                potential=potential,
                pop_size=P,
                total_evaluations=total_evals,
                local_optimizer=lbfgs_njit,
                p_crossover=p_crossover,
                cutoff_perc=cutoff_perc,
                max_frac=max_frac,
                elitism=elitism,
                box_length=N_atoms ** (1 / 3),
                log_info=False,
            )
            if rank == 0:
                run_energies[i] = pop[0][0]
                print(".", end="", flush=True)

        if rank == 0:
            print()
            results[(P, G)] = run_energies

    if rank == 0:
        metadata = {
            "N_atoms": int(N_atoms),
            "budget": int(budget),
            "N_runs": int(N_runs),
            "opt_pot": opt_pot,
            "elitism": float(elitism),
            "cutoff_perc": float(cutoff_perc),
            "max_frac": float(max_frac),
            "p_crossover": float(p_crossover),
            "mutation_prob": round(1.0 - float(p_crossover), 8),
        }
        _save_ga_size_json(filepath, results, metadata)
        print(f"\nSaved results to '{filepath}' in {t.time() - t0:.2f}s")
        return str(filepath)

    return None

def _save_ga_size_json(filepath, results, metadata):
    """
    Serializes `(P, G)` size-tuning energy arrays and run metadata to a
    formatted `.json` file. Converts tuple keys `(P, G)` to `"(P, G)"` strings
    and NumPy arrays to standard Python float lists.
    """
    payload = {
        "metadata": metadata,
        "results": {
            f"({P}, {G})": energies.tolist()
            for (P, G), energies in sorted(results.items(), key=lambda x: x[0][0])
        },
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

def _load_ga_size_json(filepath):
    """
    Loads a `ga_size` `.json` file and converts string keys back into `(P, G)`
    tuples and energy lists back into 1D NumPy arrays.

    Returns:
        dict: `{"results": {(P, G): 1D np.ndarray}, "metadata": {...}}`
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    results = {
        ast.literal_eval(pair_str): np.array(energies, dtype=float)
        for pair_str, energies in raw["results"].items()
    }
    return {"results": results, "metadata": raw["metadata"]}

def merge_ga_size_files(file1, file2, output_filename):
    """
    Combines two `ga_size` `.json` files after verifying that all metadata
    (except `N_runs`) match. Concatenates runs for shared `(P, G)` pairs
    and saves the merged dataset to `GA_Data/{output_filename}`.
    """
    data1 = _load_ga_size_json(file1)
    data2 = _load_ga_size_json(file2)

    meta1, meta2 = data1["metadata"], data2["metadata"]
    check_keys = tuple(k for k in meta1.keys() if k != "N_runs")

    if not all(meta1.get(k) == meta2.get(k) for k in check_keys):
        print("Metadata mismatch between files. Aborting merge.")
        return None

    merged_results = dict(data1["results"])
    for pair, energies in data2["results"].items():
        if pair in merged_results:
            merged_results[pair] = np.concatenate([merged_results[pair], energies])
        else:
            merged_results[pair] = energies

    run_counts = {len(arr) for arr in merged_results.values()}
    merged_meta = dict(meta1)
    merged_meta["N_runs"] = run_counts.pop() if len(run_counts) == 1 else max(run_counts)

    out_path = Path(output_filename)
    if not out_path.is_absolute() and out_path.parent == Path("."):
        data_dir = Path(__file__).resolve().parent / "GA_Data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / out_path

    _save_ga_size_json(out_path, merged_results, merged_meta)
    print(f"Merged into '{out_path}' ({len(merged_results)} (P, G) pairs).")
    return str(out_path)

def plot_ga_size_tuning(filepath,potential="LJ"):
    """
    Loads a `ga_size` `.json` file, prints the top 3 `(P, G)` pairs by lowest
    median and lowest average energy, and displays a boxplot comparing final
    potential energies across all `(P, G)` pairs against the global minimum.

    Returns:
        dict: The loaded `{"results": ..., "metadata": ...}` dictionary.
    """
    data = _load_ga_size_json(filepath)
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

    medians = [np.median(arr) for arr in plot_arrays]
    means = [np.mean(arr) for arr in plot_arrays]

    top3_median_idx = np.argsort(medians)[:3]
    top3_mean_idx = np.argsort(means)[:3]
        
    print(f"--- {potential}_{N_atoms} Size Sweep Summary (P × G = {budget}, {title_runs}) ---")
    print("Top 3 lowest medians:")
    for rank, idx in enumerate(top3_median_idx, start=1):
        P, G = sorted_pairs[idx]
        print(f"  {rank}. P={P}, G={G} | median E = {medians[idx]:.4f} (mean E = {means[idx]:.4f})")

    print("Top 3 lowest averages:")
    for rank, idx in enumerate(top3_mean_idx, start=1):
        P, G = sorted_pairs[idx]
        print(f"  {rank}. P={P}, G={G} | mean E = {means[idx]:.4f} (median E = {medians[idx]:.4f})")
    print()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(plot_arrays, tick_labels=labels, showmeans=True)
    ax.set_ylabel("Final Potential Energy")
    ax.set_xlabel("(Population Size P, Generations G)")
    ax.set_title(f"{potential}_{N_atoms} Energy Comparison (P × G = {budget}, {title_runs})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    if opt_pot is not None:
        ax.axhline(opt_pot, color="red", linestyle="--", linewidth=1.2,
                   label=f"Global Min ({opt_pot:.4f})")
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()
    return data

def read_metadata(filename):
    file_data = _load_ga_size_json(filename)
    meta = file_data["metadata"]
    for keys in meta.keys():
        print(f"{keys} = {meta[keys]}")

# GA individual parameter tuning
def run_tune_param_parallel(
    param_name="elitism",
    low=0.02,
    high=0.50,
    n_steps=10,
    N_atoms=120,
    N_runs=50,
    potential= LennardJones(1,1),
    fixed_kwargs=None,
    filename=None,
    lennard_jones_table= False
):
    """
    Runs a parallel MPI GA parameter sweep across `n_steps` linearly spaced
    values of `param_name` in `[low, high]` for `N_runs` each, and saves
    results + metadata to a `.json` file in `GA_Data/`.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if fixed_kwargs is None:
        fixed_kwargs = {
            "pop_size": 20,
            "total_evaluations": 1000,
            "local_optimizer": lbfgs_njit,
            "p_crossover": 0.9,
            "cutoff_perc": 0.5,
            "max_frac": 0.2,
            "elitism": 1.0,
            "box_length": N_atoms ** (1 / 3),
        }
        if rank == 0:
            print("Using default fixed_kwargs.")

    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "GA_Data"
    if rank == 0:
        data_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filepath = data_dir / f"OP_tune_{param_name}_N{N_atoms}_{low}-{high}_S{n_steps}_R{N_runs}.json"
    else:
        filepath = data_dir / filename


    opt_pot = None
    if rank == 0 and N_atoms <= 150 and lennard_jones_table == True:
        opt_pot = float(potential.potential(read_LJwales_data(N_atoms)))

    # JIT warmup: ALL ranks must enter this collective call
    warmup_kwargs = {
        **fixed_kwargs,
        "pop_size": max(10, comm.Get_size() - 1),
        "total_evaluations": 20,
        "log_info": False,
    }
    parallel_genetic_algorithm(atom_count=N_atoms, potential=potential, **warmup_kwargs)

    grid = [round(float(v), 8) for v in np.linspace(low, high, n_steps)]
    results = {}

    t0 = t.time()
    if rank == 0:
        print(f"Tuning {param_name} in [{low:.4f}, {high:.4f}] ({n_steps} steps, {comm.Get_size()} MPI ranks):")

    for val in grid:
        swept_val = int(round(val)) if param_name in ("pop_size", "total_evaluations") else val
        run_kwargs = {**fixed_kwargs, param_name: swept_val, "log_info": False}

        if rank == 0:
            print(f"{param_name}={swept_val}: ", end="", flush=True)
            run_energies = np.zeros(N_runs)

        for r in range(N_runs):
            # Collective MPI call: every rank participates
            pop = parallel_genetic_algorithm(
                atom_count=N_atoms,
                potential=potential,
                **run_kwargs,
            )
            if rank == 0:
                run_energies[r] = pop[0][0]
                print(".", end="", flush=True)

        if rank == 0:
            print()
            results[swept_val] = run_energies

    if rank == 0:
        opt_obj = fixed_kwargs["local_optimizer"]
        opt_name = opt_obj.__name__ if hasattr(opt_obj, "__name__") else str(opt_obj)

        metadata = {
            "param_name": param_name,
            "N_atoms": int(N_atoms),
            "N_runs": int(N_runs),
            "opt_pot": opt_pot,
            "local_optimizer": opt_name,
        }
        for k in ("pop_size", "total_evaluations", "p_crossover", "cutoff_perc", "max_frac", "elitism"):
            if k != param_name and k in fixed_kwargs:
                val = fixed_kwargs[k]
                metadata[k] = int(val) if k in ("pop_size", "total_evaluations") else float(val)

        _save_tune_param_json(filepath, results, metadata)
        print(f"\nSaved results to '{filepath}' in {t.time() - t0:.2f}s")
        return str(filepath)

    return None


def _save_tune_param_json(filepath, results, metadata):
    """
    Serializes parameter-sweep energy arrays and run metadata to a formatted
    `.json` file. Converts numeric parameter keys to strings and NumPy arrays
    to standard Python float lists.
    """
    payload = {
        "metadata": metadata,
        "results": {
            str(val): energies.tolist()
            for val, energies in sorted(results.items())
        },
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_tune_param_json(filepath):
    """
    Loads a parameter-sweep `.json` file and converts string parameter keys
    back into numeric values (`int` or `float`) and energy lists into 1D
    NumPy arrays.

    Returns:
        dict: `{"results": {param_val: 1D np.ndarray}, "metadata": {...}}`
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    results = {
        ast.literal_eval(val_str): np.array(energies, dtype=float)
        for val_str, energies in raw["results"].items()
    }
    return {"results": results, "metadata": raw["metadata"]}


def merge_tune_param_files(file1, file2, output_filename):
    """
    Combines two parameter-sweep `.json` files after verifying that all
    metadata (except `N_runs`) match. Concatenates runs for overlapping
    parameter values and saves the merged dataset to `GA_Data/{output_filename}`.
    """
    data1 = load_tune_param_json(file1)
    data2 = load_tune_param_json(file2)

    meta1, meta2 = data1["metadata"], data2["metadata"]
    check_keys = tuple(k for k in meta1.keys() if k != "N_runs")

    if not all(meta1.get(k) == meta2.get(k) for k in check_keys):
        print("Metadata mismatch between files. Aborting merge.")
        return None

    merged_results = dict(data1["results"])
    for val, energies in data2["results"].items():
        if val in merged_results:
            merged_results[val] = np.concatenate([merged_results[val], energies])
        else:
            merged_results[val] = energies

    run_counts = {len(arr) for arr in merged_results.values()}
    merged_meta = dict(meta1)
    merged_meta["N_runs"] = run_counts.pop() if len(run_counts) == 1 else max(run_counts)

    out_path = Path(output_filename)
    if not out_path.is_absolute() and out_path.parent == Path("."):
        data_dir = Path(__file__).resolve().parent / "GA_Data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / out_path

    _save_tune_param_json(out_path, merged_results, merged_meta)
    print(f"Merged into '{out_path}' ({len(merged_results)} parameter values).")
    return str(out_path)


def plot_tune_param(filepath,potential = "LJ"):
    """
    Loads a parameter-sweep `.json` file, prints the top 3 parameter values by
    lowest median and lowest average energy along with the suggested next zoom
    range, and displays a boxplot of final potential energies across all tested
    values.

    Returns:
        dict: The loaded `{"results": ..., "metadata": ...}` dictionary.
    """
    data = load_tune_param_json(filepath)
    meta = data["metadata"]
    results = data["results"]

    param_name = meta["param_name"]
    N_atoms = meta["N_atoms"]
    opt_pot = meta["opt_pot"]

    sorted_vals = sorted(results.keys())
    plot_arrays = [results[val] for val in sorted_vals]

    run_counts = {len(arr) for arr in plot_arrays}
    if len(run_counts) == 1:
        total_runs = run_counts.pop()
        title_runs = f"{total_runs} runs"
    else:
        title_runs = "varying runs"

    medians = [np.median(arr) for arr in plot_arrays]
    means = [np.mean(arr) for arr in plot_arrays]

    top3_median_idx = np.argsort(medians)[:3]
    top3_mean_idx = np.argsort(means)[:3]
    worst_best_mean = [np.argsort(means)[0], np.argsort(means)[-3]]

    best_idx = int(top3_median_idx[0])
    best_val = sorted_vals[best_idx]
    step = (sorted_vals[1] - sorted_vals[0]) if len(sorted_vals) > 1 else 0.0
    next_low = max(0.0, best_val - step)
    next_high = best_val + step

    print(f"--- {potential}_{N_atoms} Sweep Summary: {param_name} ({title_runs}) ---")
    print("Top 3 lowest medians:")
    for rank, idx in enumerate(top3_median_idx, start=1):
        print(f"  {rank}. {param_name}={sorted_vals[idx]:.4f} | median E = {medians[idx]:.4f} (mean E = {means[idx]:.4f})")

    print("Top 3 lowest averages:")
    for rank, idx in enumerate(top3_mean_idx, start=1):
        print(f"  {rank}. {param_name}={sorted_vals[idx]:.4f} | mean E = {means[idx]:.4f} (median E = {medians[idx]:.4f})")
    print("highest_lowest mean")
    print(f"lowest {param_name}={sorted_vals[worst_best_mean[0]]:.4f} | mean E = {means[worst_best_mean[0]]:.4f})")
    print(f"highest {param_name}={sorted_vals[worst_best_mean[1]]:.4f} | mean E = {means[worst_best_mean[1]]:.4f})")
    print(f"Suggested next zoom range (around best median): low={next_low:.4f}, high={next_high:.4f}\n")

    is_int_param = param_name in ("pop_size", "total_evaluations")
    tick_labels = [str(v) if is_int_param else f"{v:.3f}" for v in sorted_vals]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(plot_arrays, tick_labels=tick_labels, showmeans=True)
    ax.set_title(f"{potential}_{N_atoms} Parameter tune: {param_name} ({title_runs})")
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
    return data

if __name__ == "__main__":
    # Run via: mpiexec -n 10 ".\.venv\Scripts\python.exe" -m "src.benchmarking.GA_parameter_tuning"
    if False:
        """ json_path = run_ga_size_tuning_parallel(
            N_atoms=120,
            N_runs=100,
            budget=1000,
            pop_sizes=[10,20,25,40,50,100],
            filename= "OP_ga_size_N120_B1000_R100.json",
            potential= OscillatingPair()
        ) """
        #run_tune_param_parallel("elitism",low=0.0,high=1.0,n_steps=11,N_atoms=50,N_runs=100,potential=OscillatingPair())
        #run_tune_param_parallel("p_crossover",low=0.0,high=1.0,n_steps=11,N_atoms=120,N_runs=100,potential=OscillatingPair())
        #run_tune_param_parallel("max_frac",low=0.01,high=1.0,n_steps=11,N_atoms=120,N_runs=100,potential=OscillatingPair()) 
        #run_tune_param_parallel("cutoff_perc",low=0.0,high=0.9,n_steps=10,N_atoms=120,N_runs=100,potential=OscillatingPair())
    # param tune LJ
    if False:    
        plot_tune_param("src/benchmarking/GA_data/tune_cutoff_perc_N120_0.0-0.9_S10_R100.json")
        plot_tune_param("src/benchmarking/GA_data/tune_elitism_N120_0.0-1.0_S11_R100.json")
        plot_tune_param("src/benchmarking/GA_data/tune_max_frac_N120_0.01-1.0_S11_R100.json")    
        plot_tune_param("src/benchmarking/GA_data/tune_p_crossover_N120_0.0-1.0_S11_R100.json") 
    # size tun LJ
    if False:
        plot_ga_size_tuning("src/benchmarking/GA_data/ga_size_N120_B1000_R100.json")
        plot_ga_size_tuning("src/benchmarking/GA_data/ga_size_N150_B1000_R100.json")
    # size tune OP
    if False:
        plot_ga_size_tuning("src/benchmarking/GA_data/OP_ga_size_N120_B1000_R100.json",potential="OP")
        plot_ga_size_tuning("src/benchmarking/GA_data/OP_ga_size_N150_B1000_R100.json",potential="OP")
    # parameter tune OP
    if True:    
            plot_tune_param("src/benchmarking/GA_data/OP_tune_elitism_N120_0.0-1.0_S11_R100.json",potential="OP")
            plot_tune_param("src/benchmarking/GA_data/OP_tune_p_crossover_N120_0.0-1.0_S11_R100.json",potential="OP")
            plot_tune_param("src/benchmarking/GA_data/OP_tune_max_frac_N120_0.01-1.0_S11_R100.json",potential="OP")    
            plot_tune_param("src/benchmarking/GA_data/OP_tune_cutoff_perc_N120_0.0-0.9_S10_R100.json",potential="OP")
    
 
    


