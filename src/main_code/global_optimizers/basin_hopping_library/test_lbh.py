"""Parallel benchmark for V13 random-restart layered basin hopping.

Save as test_lbh.py beside LBH.py and config.py; run from the repo root:

    python -m src.main_code.global_optimizers.basin_hopping_library.test_lbh --dry-run
    caffeinate -i python -u -m src.main_code.global_optimizers.basin_hopping_library.test_lbh --workers 4

LJ38 only, five runs, same seeds as V12, 20,000
attempted perturbations maximum per run. Stop upon reaching the known
minimum plus 1e-5, including initial or random-restart relaxation hits.
V13 normal parameters are unchanged from V12. After 5,000 attempted
proposals without meaningful historical global improvement, generate and
relax an entirely new random cluster and start from surface. No escape
mode or restoration of the saved best. Historical best remains preserved.

Each random restart adds a relaxation, not an accepted proposal or attempt.
Both its generation and relaxation time are recorded separately. Per-run
wall time includes restart work and logging, but not initial raw geometry
generation. relaxation_time_seconds includes proposal and restart relaxation
and energy evaluation, excluding initial relaxation (as with V12); a
separate n_local_relaxations count includes initial and restart relaxations.

Spawn four independent worker processes by default; one numerical thread
each. Record complete proposal CSV, per-run metadata, initial and best
coordinates, restart events and episode summaries. Parent checkpoints the
aggregate runs.csv and cluster_summary.csv as tasks complete. No prior
experiment folders or training databanks are modified.
"""

import argparse
import csv
import hashlib
import inspect
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

# Set before numerical imports, including in spawned workers.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

CLUSTER_SIZES = (38,)
RUNS_PER_CLUSTER = 5
MAX_ITER = 20_000
TOLERANCE = 1e-5
DENSITY = 0.5
MIN_SEPARATION = 0.8
DEFAULT_WORKERS = 4
ALGORITHM = "cyclic_layered_basin_hopping_v13"
STRATEGY = "perturb_all_atoms"
LAYERS = ("surface", "intermediate", "core")
REFERENCE = {38: -173.928427}
FIELDS = ["iteration", "layer", "patience", "atom_indices", "n_perturbed_atoms",
          "displacement_magnitudes", "radial_cosines", "energy_before",
          "energy_after_optimization", "delta_energy", "success", "accepted",
          "new_global_best", "phase_best_energy", "best_energy", "stagnation",
          "switch_layer", "relaxation_time", "global_stagnation", "global_restart",
          "restart_to_layer", "search_mode", "metropolis_beta", "escape_steps_remaining",
          "episode", "episode_best_energy", "proposal_best_energy", "proposal_new_global_best",
          "restart_seed", "restart_energy", "restart_generation_time", "restart_relaxation_time",
          "restart_new_global_best"]
LIST_FIELDS = ("atom_indices", "displacement_magnitudes", "radial_cosines")
RUN_FIELDS = ["n_atoms", "run_id", "seed", "status", "target_energy", "target_reached",
              "first_target_iteration", "n_iterations", "initial_relaxed_energy", "best_energy",
              "energy_gap", "acceptance_rate", "success_rate", "n_global_restarts",
              "normal_attempts", "escape_attempts", "meaningful_global_records",
              "relaxation_time_seconds", "restart_relaxation_time_seconds", "restart_generation_time_seconds",
              "n_local_relaxations", "restart_global_records", "time_to_target_seconds", "total_time",
              "termination_reason", "run_directory", "error"]


def write_json(path, value):
    """Atomically replace a metadata file after successful serialization."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fields):
    """Atomically write a campaign table, preserving empty/missing values."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_v13(LBH):
    """Fail early if installed module defaults differ from the frozen V13."""
    expected = {
        "LAYERS": LAYERS,
        "MIN_IMPROVEMENT": 1e-5,
        "DEFAULT_GLOBAL_PATIENCE": 5000,
        "ALGORITHM": ALGORITHM,
        "RESTART_DENSITY": DENSITY,
        "RESTART_MIN_SEPARATION": MIN_SEPARATION,
        "SURFACE_MAX_RADIAL_COSINE": 0.5,
        "COLLECTIVE_DISPLACEMENT_BOUNDS": dict(zip(LAYERS, [(0., 1.), (0., 1.), (.125, 1.125)])),
        "COLLECTIVE_BETA_SHAPES": dict(zip(LAYERS, [(1.7, 2.3), (1.9, 2.1), (2., 2.)])),
        "DEFAULT_LAYER_BETAS": dict(zip(LAYERS, [2., 1.2, 1.])),
        "DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS": dict(zip(LAYERS, [2., 3., 2.])),
    }
    for key, value in expected.items():
        if getattr(LBH, key, None) != value:
            raise RuntimeError(f"Installed LBH.py does not match frozen V13: {key}")
    parameters = inspect.signature(LBH.layered_basin_hopping).parameters
    for name, value in {"global_patience": 5000,
                        "perturbation_func": LBH.perturb_all_atoms}.items():
        if parameters[name].default != value:
            raise RuntimeError(f"Unexpected optimiser default: {name}")
    return hashlib.sha256(Path(LBH.__file__).read_bytes()).hexdigest()


def snapshot_settings(LBH, n_atoms, run_id, seed, target, max_iter, coords, source_hash, workers):
    """Record actual V13 defaults and size-dependent layer populations."""
    _, layers = LBH.classify_layers(coords)
    populations = {layer: len(layers[layer]) for layer in LAYERS}
    expected_populations = {"surface": n_atoms * 30 // 100, "core": n_atoms * 20 // 100}
    expected_populations["intermediate"] = n_atoms - sum(expected_populations.values())
    if populations != expected_populations:
        raise RuntimeError("Unexpected layer population; check installed LBH.py.")
    bounds = LBH.COLLECTIVE_DISPLACEMENT_BOUNDS
    multipliers = LBH.DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS
    settings = {
        "algorithm": ALGORITHM, "perturbation_func": STRATEGY,
        "lbh_source_sha256": source_hash, "n_atoms": n_atoms, "run_id": run_id,
        "potential": "LJ", "epsilon": 1.0, "sigma": 1.0,
        "seed": seed, "max_iter": max_iter, "target_energy": target,
        "tolerance": TOLERANCE, "stop_on_target": True,
        "initial_density": DENSITY, "initial_min_separation_factor": MIN_SEPARATION,
        "layer_fractions": {"surface": .3, "intermediate": .5, "core": .2},
        "layer_populations": populations, "patience_multipliers": dict(multipliers),
        "patience_by_layer": {layer: max(1, int(multipliers[layer] * populations[layer])) for layer in LAYERS},
        "layer_betas": dict(LBH.DEFAULT_LAYER_BETAS),
        "displacement_bounds": {layer: list(bounds[layer]) for layer in LAYERS},
        "magnitude_distribution": "scaled_beta",
        "min_phase_improvement": LBH.MIN_IMPROVEMENT,
        "min_global_improvement": LBH.MIN_IMPROVEMENT,
        "min_perturbed_atoms": min(populations.values()), "max_perturbed_atoms": max(populations.values()),
        "surface_radial_cosine_bounds": [-1., LBH.SURFACE_MAX_RADIAL_COSINE],
        "surface_polar_angle_degrees": [float(np.degrees(np.arccos(LBH.SURFACE_MAX_RADIAL_COSINE))), 180.],
        "surface_acceptance": "metropolis", "other_acceptance": "metropolis",
        "random_restarts": True, "global_patience": LBH.DEFAULT_GLOBAL_PATIENCE,
        "global_best_restarts": False, "global_restart_layer": "surface",
        "restart_density": LBH.RESTART_DENSITY, "restart_min_separation_factor": LBH.RESTART_MIN_SEPARATION,
        "restart_patience_reference": "historical_global_best", "escape_iterations": 0,
        "restart_counts_as_proposal": False, "restart_counts_as_acceptance": False,
        "execution": "parallel_processes", "workers": workers, "numeric_threads": 1,
    }
    shapes = LBH.COLLECTIVE_BETA_SHAPES
    settings["magnitude_beta_shapes"] = {layer: list(shapes[layer]) for layer in LAYERS}
    settings["magnitude_concentration"] = {layer: sum(shapes[layer]) for layer in LAYERS}
    settings["expected_magnitude"] = {
        layer: bounds[layer][0] + (bounds[layer][1] - bounds[layer][0]) * shapes[layer][0] / sum(shapes[layer])
        for layer in LAYERS}
    return settings


class ObservationLog(list):
    """Stream full proposal rows and validate random-restart boundaries.

    Proposal fields describe the old episode. The next energy is the
    separately logged restart energy, never an assumed best-state restoration.
    Only scalar records are retained in memory. Flush every 100 proposals and
    at each restart, so interrupted runs leave partial diagnostic data.
    """

    def __init__(self, file, settings):
        super().__init__()
        self.file = file
        self.settings = settings
        self.writer = csv.DictWriter(file, fieldnames=FIELDS)
        self.writer.writeheader()
        self.file.flush()
        self.layer = LAYERS[0]
        self.episode = 1
        self.previous_end = None
        self.previous_best = None
        self.episode_best = None
        self.global_anchor = None
        self.global_counter = 0

    def append(self, row):
        s = self.settings
        layer = row["layer"]
        if (row["iteration"] != len(self) + 1 or layer != self.layer
                or row["episode"] != self.episode or row["search_mode"] != "normal"
                or row["escape_steps_remaining"] != 0
                or row["metropolis_beta"] != s["layer_betas"][layer]
                or row["patience"] != s["patience_by_layer"][layer]
                or row["n_perturbed_atoms"] != s["layer_populations"][layer]):
            raise RuntimeError("V13 proposal violates saved layer or episode settings.")
        lo, hi = s["displacement_bounds"][layer]
        if (any(not lo - 1e-9 <= d <= hi + 1e-9 for d in row["displacement_magnitudes"])
                or (row["delta_energy"] <= 0 and not row["accepted"])):
            raise RuntimeError("Invalid magnitude or Metropolis acceptance.")
        if self.previous_end is not None and not np.isclose(row["energy_before"], self.previous_end, rtol=0, atol=1e-7):
            raise RuntimeError("Broken energy continuity, including restart boundary.")
        if self.global_anchor is None:
            self.global_anchor = self.previous_best = self.episode_best = row["energy_before"]
        current = row["energy_after_optimization"] if row["accepted"] else row["energy_before"]
        proposal_best = min(self.previous_best, current)
        self.episode_best = min(self.episode_best, current)
        if (row["proposal_best_energy"] != proposal_best
                or row["proposal_new_global_best"] != (proposal_best < self.previous_best)
                or row["episode_best_energy"] != self.episode_best):
            raise RuntimeError("Proposal/episode record is inconsistent.")
        if self.global_anchor - proposal_best >= s["min_global_improvement"]:
            self.global_anchor, self.global_counter = proposal_best, 0
        else:
            self.global_counter += 1
        due = (self.global_counter >= s["global_patience"]
               and row["iteration"] < s["max_iter"]
               and proposal_best > s["target_energy"] + s["tolerance"])
        dest = "surface" if due else ""
        if (row["global_stagnation"] != self.global_counter or row["global_restart"] != due
                or row["restart_to_layer"] != dest or (due and row["switch_layer"])):
            raise RuntimeError("Invalid global counter or random restart destination.")
        restart_fields = ("restart_seed", "restart_energy", "restart_generation_time", "restart_relaxation_time")
        if due:
            if any(row[key] is None or not np.isfinite(row[key]) for key in restart_fields):
                raise RuntimeError("Missing or invalid restart diagnostics.")
            if row["restart_generation_time"] < 0 or row["restart_relaxation_time"] < 0:
                raise RuntimeError("Negative restart timing.")
            expected_best = min(proposal_best, row["restart_energy"])
            if row["restart_new_global_best"] != (expected_best < proposal_best):
                raise RuntimeError("Restart record flag is inconsistent.")
            self.previous_end = self.episode_best = row["restart_energy"]
            self.episode += 1
            self.layer = dest
            self.global_anchor, self.global_counter = expected_best, 0
        else:
            if any(row[key] is not None for key in restart_fields) or row["restart_new_global_best"]:
                raise RuntimeError("Restart fields present on ordinary proposal.")
            expected_best = proposal_best
            self.previous_end = current
            if row["switch_layer"]:
                self.layer = LAYERS[(LAYERS.index(layer) + 1) % len(LAYERS)]
        if (row["best_energy"] != expected_best
                or row["new_global_best"] != (expected_best < self.previous_best)):
            raise RuntimeError("Historical best is inconsistent.")
        self.previous_best = expected_best
        encoded = row.copy()
        for field in LIST_FIELDS:
            encoded[field] = json.dumps(row[field], allow_nan=False)
        self.writer.writerow(encoded)
        super().append({key: value for key, value in row.items() if key not in LIST_FIELDS})
        if row["iteration"] % 100 == 0 or due:
            self.file.flush()


def summarise_rows(rows):
    """Count meaningful transitions, separately from neutral acceptances."""
    count = len(rows)
    accepted = sum(row["accepted"] for row in rows)
    success = sum(row["success"] for row in rows)
    return {"attempts": count, "accepted": accepted, "successes": success,
            "acceptance_rate": accepted / count if count else None,
            "success_rate": success / count if count else None,
            "neutral_proposals": sum(abs(row["delta_energy"]) <= TOLERANCE for row in rows),
            "meaningful_uphill_accepted": sum(row["accepted"] and row["delta_energy"] > TOLERANCE for row in rows)}


def write_episode_diagnostics(directory, rows, initial_energy, initial_seed, target, total_iterations):
    """Save restart events and episode-best energies, including zero-attempt hits.

    The outgoing proposal belongs to the old episode. A restart is a new
    episode's initial relaxation, even if it immediately reaches the target.
    Episode end energies never include a jump to the next random cluster.
    """
    events, episodes = [], []
    start_energy, seed, start_iter = initial_energy, initial_seed, 1
    start_historical_best = initial_energy
    start_generation, start_relaxation = None, None
    segment = []

    def finish(end_iter, reason):
        last = segment[-1] if segment else None
        end_energy = (last["energy_after_optimization"] if last["accepted"] else last["energy_before"]) if last else start_energy
        best = last["episode_best_energy"] if last else start_energy
        historical_best = last["proposal_best_energy"] if last else min(start_historical_best, start_energy)
        stats = summarise_rows(segment)
        episodes.append({
            "episode": len(episodes) + 1, "seed": seed, "start_iteration": start_iter,
            "end_iteration": end_iter, "initial_relaxed_energy": start_energy,
            "episode_best_energy": best, "episode_best_gap": best - target,
            "end_energy": end_energy, "historical_best_before_episode": start_historical_best,
            "historical_best_at_episode_end": historical_best,
            "historical_best_improvement": start_historical_best - historical_best,
            "episode_energy_improvement": start_energy - best,
            "generation_time_seconds": start_generation, "initial_relaxation_time_seconds": start_relaxation,
            "proposal_relaxation_time_seconds": sum(r["relaxation_time"] for r in segment),
            "end_reason": reason, **stats,
        })

    for row in rows:
        segment.append(row)
        if not row["global_restart"]:
            continue
        finish(row["iteration"], "random_restart")
        end_energy = episodes[-1]["end_energy"]
        events.append({
            "iteration": row["iteration"], "outgoing_episode": row["episode"],
            "incoming_episode": row["episode"] + 1, "restart_seed": row["restart_seed"],
            "outgoing_layer": row["layer"], "restart_to_layer": row["restart_to_layer"],
            "energy_before_restart": end_energy, "restart_energy": row["restart_energy"],
            "restart_energy_jump": row["restart_energy"] - end_energy,
            "historical_best_before_restart": row["proposal_best_energy"],
            "historical_best_after_restart": row["best_energy"],
            "restart_new_global_best": row["restart_new_global_best"],
            "restart_generation_time": row["restart_generation_time"],
            "restart_relaxation_time": row["restart_relaxation_time"],
        })
        start_energy, seed = row["restart_energy"], row["restart_seed"]
        start_iter = row["iteration"] + 1
        start_historical_best = row["proposal_best_energy"]
        start_generation, start_relaxation = row["restart_generation_time"], row["restart_relaxation_time"]
        segment = []
    final_best = rows[-1]["best_energy"] if rows else initial_energy
    finish(total_iterations, "target_reached" if final_best <= target + TOLERANCE else "max_iter")
    event_fields = ["iteration", "outgoing_episode", "incoming_episode", "restart_seed", "outgoing_layer",
                    "restart_to_layer", "energy_before_restart", "restart_energy", "restart_energy_jump",
                    "historical_best_before_restart", "historical_best_after_restart", "restart_new_global_best",
                    "restart_generation_time", "restart_relaxation_time"]
    write_csv(directory / "global_restarts.csv", events, event_fields)
    write_csv(directory / "global_episodes.csv", episodes, list(episodes[0]))
    return events, episodes


def run_one(campaign, n_atoms, run_id, seed, target, source_hash, workers, max_iter=MAX_ITER):
    """Run one independent LJ trajectory using the existing V13 optimiser.

    Return a compact result to the parent; save the full raw trajectory
    and metadata to a private per-seed directory. The optional max_iter
    argument is for controlled testing; the campaign always passes 20,000.
    """
    from src.main_code.classes import LennardJones
    from .config import BHConfig, ProblemConfig
    from .feature_extraction import random_cluster
    from . import LBH

    if validate_v13(LBH) != source_hash:
        raise RuntimeError("LBH.py changed after campaign creation.")
    directory = Path(campaign) / f"LJ{n_atoms}" / f"run_{run_id:02d}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    problem = ProblemConfig(n_atoms=n_atoms, potential=LennardJones())
    initial = random_cluster(problem, density=DENSITY, min_separation=MIN_SEPARATION, seed=seed)
    np.save(directory / "initial_coords.npy", initial)
    settings = snapshot_settings(LBH, n_atoms, run_id, seed, target, max_iter, initial, source_hash, workers)
    write_json(directory / "settings.json", settings)
    np.random.seed(seed)  # Match V13's original RNG interface; independent per run.
    print(f"START LJ{n_atoms} | run {run_id}/{RUNS_PER_CLUSTER} | seed={seed}", flush=True)
    with (directory / "perturbations.csv").open("w", newline="", encoding="utf-8") as file:
        observations = ObservationLog(file, settings)
        result = LBH.layered_basin_hopping(
            initial.copy(), problem, BHConfig(max_iter=max_iter), timed=True,
            target_energy=target, tolerance=TOLERANCE, observations=observations,
        )
    best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time = result
    best_energy, n_iter, n_accepted = float(best_energy), int(n_iter), int(n_accepted)
    reached = best_energy <= target + TOLERANCE
    if (len(observations) != n_iter or n_iter > max_iter or (not reached and n_iter != max_iter)
            or sum(row["accepted"] for row in observations) != n_accepted):
        raise RuntimeError("Unexpected optimiser termination or inconsistent counts.")
    initial_energy = float(observations[0]["energy_before"]) if n_iter else best_energy
    first_hit = (0 if initial_energy <= target + TOLERANCE else
                 next((row["iteration"] for row in observations if row["best_energy"] <= target + TOLERANCE), None))
    if reached != (first_hit is not None) or (reached and first_hit != n_iter):
        raise RuntimeError("Early stopping disagrees with logged target attainment.")
    np.save(directory / "best_coords.npy", best_coords)
    previous_best = np.r_[initial_energy, [row["best_energy"] for row in observations[:-1]]] if n_iter else np.empty(0)
    gains = previous_best - np.asarray([row["best_energy"] for row in observations], dtype=float)
    counts = summarise_rows(observations)
    restart_rows = [row for row in observations if row["global_restart"]]
    mode_summary = {"normal": counts, "escape": summarise_rows([])}
    _, episodes = write_episode_diagnostics(directory, observations, initial_energy, seed, target, n_iter)
    restart_relaxation = sum(row["restart_relaxation_time"] for row in restart_rows)
    restart_generation = sum(row["restart_generation_time"] for row in restart_rows)
    summary = {
        **settings, "status": "completed", "target_reached": bool(reached),
        "first_target_iteration": first_hit, "termination_reason": "target_reached" if reached else "max_iter",
        "initial_relaxed_energy": initial_energy, "best_energy": best_energy,
        "energy_gap": best_energy - target, "n_iterations": n_iter, "n_accepted": n_accepted,
        "acceptance_rate": counts["acceptance_rate"], "success_rate": counts["success_rate"],
        "meaningful_global_records": int(np.count_nonzero(gains > TOLERANCE)),
        "time_to_best": float(time_to_best), "total_time": float(total_time),
        "time_to_target_seconds": float(time_to_best) if reached else None,
        "relaxation_time_seconds": float(sum(row["relaxation_time"] for row in observations) + restart_relaxation),
        "proposal_relaxation_time_seconds": float(sum(row["relaxation_time"] for row in observations)),
        "restart_relaxation_time_seconds": float(restart_relaxation),
        "restart_generation_time_seconds": float(restart_generation),
        "n_local_relaxations": 1 + n_iter + len(restart_rows),
        "restart_global_records": sum(row["restart_new_global_best"] for row in restart_rows),
        "restart_meaningful_global_records": sum(row["proposal_best_energy"] - row["best_energy"] > TOLERANCE for row in restart_rows),
        "n_episodes": len(episodes),
        "restart_seeds": [row["restart_seed"] for row in restart_rows],
        "restart_initial_relaxed_energies": [row["restart_energy"] for row in restart_rows],
        "n_global_restarts": len(restart_rows),
        "global_restart_iterations": [row["iteration"] for row in restart_rows],
        "global_restart_destinations": [row["restart_to_layer"] for row in restart_rows],
        "normal_attempts": mode_summary["normal"]["attempts"], "escape_attempts": mode_summary["escape"]["attempts"],
        "mode_summary": mode_summary,
        "layer_summary": {layer: summarise_rows([row for row in observations if row["layer"] == layer]) for layer in LAYERS},
        "run_directory": str(directory.relative_to(campaign)),
    }
    write_json(directory / "summary.json", summary)
    return {key: summary.get(key) for key in RUN_FIELDS}


def summarise_campaign(campaign, results):
    """Checkpoint per-run results and per-size statistics after each future.

    Hit-rate denominators include completed budget-limited misses, but not
    execution errors or unfinished runs. Explicit counts make this distinction
    visible. Success-only medians are accompanied by the mean attempts used
    across ALL completed trajectories (misses contribute the full budget).
    """
    rows = sorted(results, key=lambda row: (CLUSTER_SIZES.index(row["n_atoms"]), row["run_id"]))
    write_csv(campaign / "runs.csv", rows, RUN_FIELDS)
    summaries = []
    for n_atoms in CLUSTER_SIZES:
        group = [row for row in rows if row["n_atoms"] == n_atoms]
        completed = [row for row in group if row["status"] == "completed"]
        hits = [row for row in completed if row["target_reached"]]
        summaries.append({
            "n_atoms": n_atoms, "target_energy": REFERENCE[n_atoms], "planned_runs": RUNS_PER_CLUSTER,
            "completed_runs": len(completed), "failed_runs": len(group) - len(completed),
            "pending_runs": RUNS_PER_CLUSTER - len(group), "target_hits": len(hits),
            "budget_limited_misses": len(completed) - len(hits),
            "hit_rate": len(hits) / len(completed) if completed else None,
            "best_energy": min((row["best_energy"] for row in completed), default=None),
            "mean_final_energy_gap": mean(row["energy_gap"] for row in completed) if completed else None,
            "median_final_energy_gap": median(row["energy_gap"] for row in completed) if completed else None,
            "median_iterations_to_target_successes": median(row["first_target_iteration"] for row in hits) if hits else None,
            "median_seconds_to_target_successes": median(row["time_to_target_seconds"] for row in hits) if hits else None,
            "mean_attempts_used_all_completed": mean(row["n_iterations"] for row in completed) if completed else None,
            "mean_runtime_seconds_all_completed": mean(row["total_time"] for row in completed) if completed else None,
            "total_attempts": sum(row["n_iterations"] for row in completed),
            "total_global_restarts": sum(row["n_global_restarts"] for row in completed),
        })
    write_csv(campaign / "cluster_summary.csv", summaries, list(summaries[0]))
    return summaries


def main():
    """Validate the frozen configuration, then dispatch and monitor five LJ38 tasks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the plan without running optimisation.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    from . import LBH
    from .feature_extraction import LJ_GLOBAL_MINIMA
    source_hash = validate_v13(LBH)
    targets = {n: float(LJ_GLOBAL_MINIMA[n]) for n in CLUSTER_SIZES}
    if targets != REFERENCE:
        raise RuntimeError(f"Repository LJ reference energies differ from expected values: {targets}")
    tasks = [(n, i + 1, n * 100_000 + i, targets[n])
             for n in CLUSTER_SIZES for i in range(RUNS_PER_CLUSTER)]
    workers = min(args.workers, len(tasks))
    print(f"V13 only | {len(tasks)} runs | {MAX_ITER:,} attempts max/run | {workers} workers", flush=True)
    for n in CLUSTER_SIZES:
        print(f"  LJ{n}: target={targets[n]:.6f}; seeds {n * 100_000}–{n * 100_000 + RUNS_PER_CLUSTER - 1}")
    print(f"Maximum total attempts: {len(tasks) * MAX_ITER:,}", flush=True)
    if args.dry_run:
        return 0
    root = Path(__file__).resolve().parents[4]
    campaign = root / "basin_hopping_data" / "layered_basin_hopping" / "benchmarks" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_v13_random_restart_LJ38"
    campaign.mkdir(parents=True, exist_ok=False)
    metadata = {"algorithm": ALGORITHM, "lbh_source_sha256": source_hash, "cluster_sizes": list(CLUSTER_SIZES),
                "runs_per_cluster": RUNS_PER_CLUSTER, "max_iter": MAX_ITER, "stop_on_target": True,
                "tolerance": TOLERANCE, "workers": workers, "numeric_threads": 1,
                "global_patience": LBH.DEFAULT_GLOBAL_PATIENCE, "random_restarts": True,
                "restart_patience_reference": "historical_global_best", "escape_iterations": 0,
                "restart_layer": "surface", "restart_relaxation_counts_as_proposal": False,
                "tasks": [{"n_atoms": n, "run_id": i, "seed": seed, "target_energy": target} for n, i, seed, target in tasks],
                "status": "running"}
    write_json(campaign / "campaign.json", metadata)
    results = []
    summarise_campaign(campaign, results)
    start = perf_counter()
    print(f"Campaign: {campaign}", flush=True)
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
            futures = {executor.submit(run_one, campaign, n, i, seed, target, source_hash, workers): (n, i, seed, target)
                       for n, i, seed, target in tasks}
            for future in as_completed(futures):
                n, i, seed, target = futures[future]
                try:
                    row = future.result()
                    outcome = "HIT" if row["target_reached"] else "BUDGET"
                    detail = f"{outcome} | {row['n_iterations']:,} attempts | E={row['best_energy']:.8f} | {row['total_time']:.2f}s"
                except Exception as exc:
                    row = {"n_atoms": n, "run_id": i, "seed": seed, "target_energy": target,
                           "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                           "run_directory": f"LJ{n}/run_{i:02d}_seed_{seed}"}
                    detail = row["error"]
                results.append(row)
                summarise_campaign(campaign, results)
                print(f"[{len(results)}/{len(tasks)}] LJ{n} run {i} | {detail}", flush=True)
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    else:
        metadata["status"] = "completed" if all(row["status"] == "completed" for row in results) else "completed_with_errors"
    finally:
        metadata["campaign_wall_time_seconds"] = perf_counter() - start
        metadata["completed_runs"] = sum(row["status"] == "completed" for row in results)
        metadata["failed_runs"] = sum(row["status"] == "failed" for row in results)
        metadata["pending_runs"] = len(tasks) - len(results)
        write_json(campaign / "campaign.json", metadata)
    print(f"Finished: {campaign}\nUpload runs.csv, cluster_summary.csv and campaign.json first.", flush=True)
    return 0 if metadata["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
