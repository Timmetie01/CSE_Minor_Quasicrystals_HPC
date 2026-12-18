import os, socket, platform, uuid, json, argparse
from datetime import datetime
from pathlib import Path
from collections.abc import Callable
import numpy as np
from data.data_handling import (
    ALLOWED_METHODS,
    ALLOWED_POTENTIALS,
    BENCHMARKS_DIR,
    read_LJwales_data,
    DeferredKeyboardInterrupt,
)
from src.main_code.classes import Potential, LennardJones, OscillatingPair, RawOscillatingPair


def detect_hardware_and_partition() -> dict[str, str]:
    """Auto-detects Slurm partition and host hardware/OS metadata."""
    partition = os.environ.get("SLURM_JOB_PARTITION") or os.environ.get("SLURM_QUEUE")
    hostname = socket.gethostname()
    if not partition:
        partition = "login" if "login" in hostname.lower() else "local"

    cluster = os.environ.get("SLURM_CLUSTER_NAME", "")
    node = os.environ.get("SLURMD_NODENAME") or hostname
    sys_info = f"{platform.system()} {platform.machine()}"

    hardware_id = f"{cluster} ({node}, {sys_info})" if cluster else f"{node} ({sys_info})"

    return {
        "hardware_id": hardware_id,
        "slurm_partition": partition,
        "hostname": hostname,
    }


def log_benchmark_run(
    coords: np.ndarray,
    method_str: str,
    local_optimizer_str: str,
    potential: Potential,
    runtime_s: float,
    total_evaluations: int,
    budget_type: str,
    budget_limit: float | int,
    history: list[tuple[float, int, float]] | None = None,
    seed: int | None = None,
    n_workers: int = 1,
    n_nodes: int = 1,
    target_energy: float | None = None,
    solve_tol: float = 1e-4,
    hyperparams: dict | None = None,
    hardware_id: str | None = None,
) -> Path:
    """
    Saves a self-contained JSON benchmark record for a single global optimization run.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 1:
        raise ValueError(f"Expected (N, 3) array with N > 0, got {coords.shape}.")
    if potential.potential_str not in ALLOWED_POTENTIALS:
        raise ValueError(f"potential_str must be in {ALLOWED_POTENTIALS}, got {potential.potential_str}.")

    method_str = method_str.lower()
    if method_str not in ALLOWED_METHODS:
        raise ValueError(f"method_str must be in {ALLOWED_METHODS}, got {method_str}.")

    potential_parameters = potential.potential_parameters
    n_atoms = int(coords.shape[0])
    final_energy = float(potential.potential(coords))

    # Automatically populate Wales target energy for standard LJ (1, 1) if not explicitly given
    if target_energy is None and potential.potential_str.upper() == "LJ" and tuple(potential_parameters) == (1.0, 1.0) and n_atoms <= 150:
        target_energy = float(potential.potential(read_LJwales_data(n_atoms)))

    energy_gap = (final_energy - target_energy) if target_energy is not None else None
    solved = bool(energy_gap <= solve_tol) if energy_gap is not None else None

    # Extract time/evaluations when the final best energy was first reached
    formatted_history = [
        {"elapsed_s": float(t_el), "evals": int(ev), "energy": float(en)}
        for t_el, ev, en in (history or [])
    ]
    if formatted_history:
        best_entry = min(formatted_history, key=lambda item: item["energy"])
        time_to_best_s = best_entry["elapsed_s"]
        evals_to_best = best_entry["evals"]
    else:
        time_to_best_s = float(runtime_s)
        evals_to_best = int(total_evaluations)

    # Principal moments of inertia for structural isomer identification
    centered = coords - np.mean(coords, axis=0)
    r_sq = np.sum(centered ** 2, axis=1)
    inertia_tensor = np.eye(3) * np.sum(r_sq) - (centered.T @ centered)
    principal_inertia = [float(x) for x in np.linalg.eigvalsh(inertia_tensor)]

    param_tag = "_".join(str(p) for p in potential_parameters)
    out_dir = BENCHMARKS_DIR / f"{potential.potential_str.upper()}_{param_tag}" / f"N_{n_atoms}" / method_str

    #Generate a unique identifier (since multi-core jobs on Delftblue can finish in the same second)
    run_id = uuid.uuid4().hex[:8]
    now = datetime.now()
    timestamp_tag = now.strftime("%Y%m%d_%H%M%S")
    seed_tag = f"seed{seed}" if seed is not None else "noseed"
    out_path = out_dir / f"{timestamp_tag}_{seed_tag}_{run_id}.json"

    hw_info = detect_hardware_and_partition()
    if hardware_id is not None:
        hw_info["hardware_id"] = hardware_id

    record = {
        "run_id": run_id,
        "timestamp": now.isoformat(),
        "hardware_id": hw_info["hardware_id"],
        "slurm_partition": hw_info["slurm_partition"],
        "hostname": hw_info["hostname"],
        "method": method_str,
        "local_optimizer": local_optimizer_str,
        "potential": potential.potential_str.upper(),
        "potential_parameters": [float(p) for p in potential_parameters],
        "n_atoms": n_atoms,
        "n_workers": int(n_workers),
        "n_nodes": int(n_nodes),
        "seed": seed,
        "budget_type": budget_type,
        "budget_limit": float(budget_limit),
        "final_energy": final_energy,
        "energy_per_atom": final_energy / n_atoms,
        "target_energy": target_energy,
        "energy_gap": energy_gap,
        "solved": solved,
        "runtime_s": float(runtime_s),
        "total_evaluations": int(total_evaluations),
        "time_to_best_s": time_to_best_s,
        "evals_to_best": evals_to_best,
        "principal_inertia": principal_inertia,
        "hyperparams": hyperparams or {},
        "history": formatted_history,
    }

    with DeferredKeyboardInterrupt():
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

    return out_path

def build_potential_default(potential_str):
    """Creates an instance of the Potential class with the default parameters. LJ, OP or raw_OP"""
    pot_key = potential_str.upper()
    if pot_key == "LJ":
        return LennardJones()
    if pot_key == "OP":
        return OscillatingPair()
    if pot_key == "RAW_OP":
        return RawOscillatingPair()
    raise ValueError(f"Unsupported potential '{potential_str}'.")

def _optional_int(val: str) -> int | None:
    if val.lower() in ("none", "null", ""):
        return None
    return int(val)


def _optional_float(val: str) -> float | None:
    if val.lower() in ("none", "null", ""):
        return None
    return float(val)


def parse_benchmark_args(
    description: str,
    extra_args_fn: Callable[[argparse.ArgumentParser], None] | None = None,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """
    Parses standardized arguments for optimizer benchmark scripts.
    The standard way to run benchmarks is to run bench_your_opt.py with all parameters you want.
    This function universally parses those for all possible optimizers

    Returns an argparse.Namespace with:
      - `potential_obj`: instantiated Potential object with default parameters
      - `budget_type`: "time" or "evals"
      - `budget_limit`: float or int budget value
      - `seed_list`: list[int] of exact seeds to execute
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Problem definition
    parser.add_argument("--n-atoms", type=int, required=True, help="Number of atoms in the cluster.")
    parser.add_argument(
        "--potential",
        type=str,
        default="OP",
        choices=["LJ", "OP", "raw_OP"],
        help="Interaction potential (uses class default parameters).",
    )
    parser.add_argument(
        "--local-opt",
        type=str,
        default="lbfgs_njit",
        help="Local optimizer name (e.g., lbfgs_njit, BFGS, FIRE).",
    )
    parser.add_argument(
        "--target-energy",
        type=float,
        default=None,
        help="Known ground-state energy for gap/solve-rate metrics (auto-filled for standard LJ).",
    )

    # Budget (can specify time, evaluations, or both as a safety cap)
    parser.add_argument(
    "--budget-s",
    type=_optional_float,
    default=None,
    help="Wall-clock limit per trial in seconds (can be combined with --budget-evals as a safety cap).",
)
    parser.add_argument(
    "--budget-evals",
    type=_optional_int,
    default=None,
    help="Evaluation/iteration budget per trial.",
)
    # Reproducibility & Slurm array slicing
    parser.add_argument("--seeds", type=int, default=1, help="Number of independent random seeds to run.")
    parser.add_argument("--seed-offset", type=int, default=0, help="Starting seed index (for Slurm job arrays).")

    # Parallelism metadata / ProcessPool control
    default_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
    default_tasks = int(os.environ.get("SLURM_NTASKS", 1))
    parser.add_argument(
        "--workers",
        type=int,
        default=default_tasks,
        help="Number of parallel workers (MPI ranks or ProcessPool workers).",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=default_nodes,
        help="Number of compute nodes allocated to this run.",
    )

    if extra_args_fn is not None:
        extra_args_fn(parser)

    args = parser.parse_args(argv)

    if args.n_atoms < 2:
        parser.error("--n-atoms must be >= 2.")
    if args.seeds < 1:
        parser.error("--seeds must be >= 1.")
    if args.workers < 1 or args.nodes < 1:
        parser.error("--workers and --nodes must be >= 1.")

    if args.budget_evals is not None and args.budget_evals <= 0:
        parser.error("--budget-evals must be > 0.")
    if args.budget_s is not None and args.budget_s <= 0:
        parser.error("--budget-s must be > 0.")

    if args.budget_evals is not None:
        args.budget_type = "evals"
        args.budget_limit = int(args.budget_evals)
        args.max_evals = int(args.budget_evals)
        args.max_runtime_s = float(args.budget_s) if args.budget_s is not None else None
    else:
        budget_s = 30.0 if args.budget_s is None else float(args.budget_s)
        args.budget_type = "time"
        args.budget_limit = budget_s
        args.max_evals = None
        args.max_runtime_s = budget_s

    args.potential_obj = build_potential_default(args.potential)
    args.seed_list = list(range(args.seed_offset, args.seed_offset + args.seeds))

    return args