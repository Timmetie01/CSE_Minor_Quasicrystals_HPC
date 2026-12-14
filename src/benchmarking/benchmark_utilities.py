import os, socket, platform, datetime, uuid, json, warnings
import numpy as np
from pathlib import Path
from data.data_handling import ALLOWED_METHODS, ALLOWED_POTENTIALS, BENCHMARKS_DIR, read_LJwales_data, DeferredKeyboardInterrupt
from src.main_code.potentials_calculations import cluster_potential
from src.main_code.classes import Potential


def _detect_hardware_info() -> dict[str, str]:
    """Detects Slurm partition/cluster when running on HPC, or local hostname/CPU on a laptop."""
    partition = os.environ.get("SLURM_JOB_PARTITION")
    cluster = os.environ.get("SLURM_CLUSTER_NAME")
    hostname = socket.gethostname()

    if partition:
        # "delftblue:compute-p1" or "compute-p2"
        hardware_id = f"{cluster}:{partition}" if cluster else partition
    else:
        # Local machine fallback (e.g. "MY_LAPTOP")
        hardware_id = hostname

    return {
        "hardware_id": hardware_id,
        "slurm_partition": partition or "local",
        "hostname": hostname,
        "cpu_model": platform.processor() or "unknown",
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
    Lock-free and safe across single-node and multi-node HPC jobs.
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
    pot_func = potential.potential
    final_energy = float(cluster_potential(coords, pot_func))

    # Automatically populate Wales target energy for standard LJ (1, 1) if not explicitly given
    if target_energy is None and potential.potential_str.upper() == "LJ" and potential_parameters == (1.0, 1.0) and n_atoms <= 150:
        target_energy = float(cluster_potential(read_LJwales_data(n_atoms), pot_func))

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

    run_id = uuid.uuid4().hex[:8]
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_tag = f"seed{seed}" if seed is not None else "noseed"
    out_path = out_dir / f"{timestamp_tag}_{seed_tag}_{run_id}.json"
    
    hw_info = _detect_hardware_info()
    if hardware_id is not None:
        hw_info["hardware_id"] = hardware_id

    record = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "hardware_id": hw_info["hardware_id"],
        "method": method_str,
        "local_optimizer": local_optimizer_str,
        "potential": potential.potential_str.upper(),
        "potential_parameters": list(potential_parameters),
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


def load_benchmarks(
    potential_str: str | None = None,
    potential_parameters: tuple | list | None = None,
    n_atoms: int | None = None,
    method_str: str | None = None,
    local_optimizer_str: str | None = None,
    budget_type: str | None = None,
    budget_limit: float | int | None = None,
    slurm_partition: str | None = None,
    hardware_id: str | None = None,
) -> list[dict]:
    """
    Loads matching JSON benchmark records into a list of dicts for plotting.
    """
    if not BENCHMARKS_DIR.exists():
        return []

    target_params = [float(p) for p in potential_parameters] if potential_parameters is not None else None
    records = []

    for path in BENCHMARKS_DIR.rglob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if potential_str is not None and rec["potential"] != potential_str.upper():
            continue
        if target_params is not None and rec["potential_parameters"] != target_params:
            continue
        if n_atoms is not None and rec["n_atoms"] != n_atoms:
            continue
        if method_str is not None and rec["method"] != method_str.lower():
            continue
        if local_optimizer_str is not None and rec["local_optimizer"].lower() != local_optimizer_str.lower():
            continue
        if budget_type is not None and rec["budget_type"] != budget_type:
            continue
        if budget_limit is not None and not np.isclose(rec["budget_limit"], float(budget_limit)):
            continue
        if slurm_partition is not None and rec.get("slurm_partition") != slurm_partition:
            continue
        if hardware_id is not None and rec.get("hardware_id") != hardware_id:
            continue
        records.append(rec)

    # Sanity check: warn if loaded records span multiple partitions/machines
    hw_set = {r.get("hardware_id", "unknown") for r in records}
    if len(hw_set) > 1:
        warnings.warn(
            f"Loaded benchmark records come from multiple hardware environments: {sorted(hw_set)}. "
            "Pass `slurm_partition='compute-p2'` to enforce controlled hardware conditions.",
            RuntimeWarning,
        )

    return records
