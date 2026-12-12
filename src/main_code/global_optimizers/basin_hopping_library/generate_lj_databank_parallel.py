"""Overnight LJ databank regeneration and paired LJ98 BH/ML-BH benchmark.

Place inside the project repository (root or basin_hopping_library).
Run from the root using the active project Python environment.

    python overnight_lj98.py --dry-run --workers 4
    caffeinate -i python -u overnight_lj98.py --reset --workers 4
    caffeinate -i python -u overnight_lj98.py --resume --workers 4

--reset PERMANENTLY deletes only LJ/databank and LJ/data_generation.
Never use --reset to resume. Stop other databank writers before running.
The script checks the episode-restart fix before deleting anything. First
regenerate 162 full-length standard-BH trajectories, then verify every CSV,
train one generalised LJ98 model and run 50 paired seeds per algorithm.
The benchmark stops at the known global minimum or 50,000 iterations.
Benchmark runs never modify the databank. Results are checkpointed per run.
No external backup is created; OP data and team highscore records are untouched.
"""

import argparse
import fcntl
import hashlib
import inspect
import re
import shutil
import time
import csv
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Prevent nested BLAS/Numba threading from oversubscribing the CPU.
# Set these before importing NumPy or the optimisation modules.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

def find_repo_root():
    """Find the repository root above this script, independent of the CWD.

    Return the ancestor containing pyproject.toml and src/main_code. Raise
    a clear error if the script has not been placed inside the repository.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "main_code").is_dir():
            return parent
    raise RuntimeError("Place this script inside CSE_Minor_Quasicrystals_HPC.")


# Add the repository root before importing project modules, whether the
# script is stored in the root or a subdirectory. Spawned workers perform
# the same setup when they import this script.
REPO_ROOT = find_repo_root()
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import numba
import xgboost
from xgboost import XGBClassifier
from src.main_code.classes import LennardJones
from src.main_code.local_optimizers.bfgs import lbfgs_njit
from src.main_code.global_optimizers.basin_hopping_library import basin_hopping as bh
from src.main_code.global_optimizers.basin_hopping_library.config import BHConfig, MLConfig, ProblemConfig
from src.main_code.global_optimizers.basin_hopping_library import ml_assisted_bh as ml
from src.main_code.global_optimizers.basin_hopping_library.feature_extraction import random_cluster, LJ_GLOBAL_MINIMA

# Inclusive lower and upper bounds, followed by iterations per trajectory.
SCHEDULE = (
    (20, 29, 1000),
    (30, 39, 1800),
    (40, 49, 2500),
    (50, 59, 3000),
    (60, 69, 3500),
    (70, 79, 4000),
    (80, 89, 4500),
    (90, 100, 5000),
)
RUNS_PER_SIZE = 2
BETA = 1.0
DELTA = 3.5
RESTART_PATIENCE = 100

# Initialised separately in each worker; no closures are passed between processes.
_worker_potential = None


def make_config(iterations):
    """Return the production standard-BH configuration for one trajectory."""
    return BHConfig(beta=BETA, delta=DELTA, max_iter=iterations,
                    restart_patience=RESTART_PATIENCE)


def completed_run(path, n_atoms, iterations):
    """Check that a stored CSV is a compatible, complete standard-BH trajectory.

    This checks identity, physical parameters, budget and iteration sequence.
    It does not independently revalidate every numerical feature or energy.
    """
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = csv.DictReader(handle)
            first = next(rows, None)
            if first is None:
                return False
            expected_id = path.stem.removeprefix("run_")
            if not (
                first["run_id"] == expected_id
                and int(first["n_atoms"]) == n_atoms
                and first["potential"] == "LJ"
                and json.loads(first["potential_parameters"]) == [1.0, 1.0]
                and first["selection_strategy"] == "standard_bh"
                and int(first["max_iter"]) == iterations
                and float(first["beta"]) == BETA
                and float(first["delta"]) == DELTA
                and int(first["restart_patience"]) == RESTART_PATIENCE
                and first["run_completed"].lower() == "true"
                and not first["target_energy"].strip()
                and int(first["iteration"]) == 1
            ):
                return False
            count = 1
            for count, row in enumerate(rows, start=2):
                if int(row["iteration"]) != count or row["run_id"] != expected_id:
                    return False
            return count == iterations
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        return False


def campaign_job(problem, config, run_index, seed):
    """Derive a unique master seed and the exact filename generate_data uses.

    Every job calls generate_data(n_bh_runs=1), so its internal run index is
    always zero. The job-specific master seed separates the two trajectories.
    The deterministic filename enables safe resumption of completed work.
    """
    n_atoms = problem.n_atoms
    job_seed = seed * 1000 + 2 * n_atoms + run_index
    sequence = np.random.SeedSequence(job_seed, spawn_key=(0, n_atoms, 0))
    initial, trajectory = sequence.spawn(2)
    run_id = bh._standard_databank_run_id(
        problem, config, int(initial.generate_state(1)[0]),
        int(trajectory.generate_state(1)[0]),
    )
    path = bh._databank_root(problem) / f"LJ{n_atoms}" / f"run_{run_id}.csv"
    return n_atoms, config.max_iter, run_index, job_seed, path


def initialise_worker():
    """Construct the physical potential once in each independent process."""
    global _worker_potential
    _worker_potential = LennardJones(epsilon=1.0, sigma=1.0)


def local_relaxation(coords):
    """Apply the Numba L-BFGS optimiser and return only relaxed coordinates."""
    return lbfgs_njit(coords, _worker_potential.potential_derivative_njit,
                      _worker_potential.potential_func_njit)[0]


def run_job(job):
    """Generate one fixed-length standard-BH run and verify its saved CSV."""
    n_atoms, iterations, run_index, job_seed, path = job
    problem = ProblemConfig(n_atoms=n_atoms, potential=_worker_potential,
                            local_optimizer_wrapper=local_relaxation)
    config = make_config(iterations)
    print(f"START LJ{n_atoms} | run {run_index + 1}/2 | {iterations} iterations",
          flush=True)
    bh.generate_data(problem_config=problem, bh_config=config, n_bh_runs=1,
                     until_global_minimum=False, master_seed=job_seed)
    if not completed_run(path, n_atoms, iterations):
        raise RuntimeError(f"Generated trajectory failed completion check: {path}")
    return n_atoms, run_index + 1, iterations


# Benchmark configuration: all runs share the same fixed training snapshot.
BENCHMARK_N = 98
BENCHMARK_RUNS = 50
BENCHMARK_BUDGET = 50_000
TOLERANCE = 1e-5
TRAINING_CLUSTERS = 10
HALF_LIFE = 5.0
CANDIDATES = 80
MODEL_SEED = 42
_worker_model = None


def benchmark_ml_config():
    """Use production Hybrid K80, but never write benchmark data to training."""
    return MLConfig(n_pert_candidates=CANDIDATES,
                    n_training_clusters=TRAINING_CLUSTERS,
                    selection_strategy="hybrid", record_databank=False)


def problem_for(n_atoms):
    """Return a worker-local physical problem with the same Numba optimiser."""
    return ProblemConfig(n_atoms=n_atoms, potential=_worker_potential,
                         local_optimizer_wrapper=local_relaxation)


def verify_restart_fix():
    """Fail before deletion if either BH engine still tracks global stagnation.

    This is a source-level guard for the replacement blocks supplied earlier,
    not a substitute for the numerical/regression tests in the repository.
    """
    for engine in (bh._run_bh, ml._run_ml_bh):
        source = inspect.getsource(engine)
        compact = "".join(source.split())
        required = ("episode_best_energy=energy",
                    "episode_best_energy=min(episode_best_energy,energy)",
                    "stagnation.restart_due(n_iter,episode_best_energy)",
                    "stagnation.reset(n_iter,episode_best_energy)")
        if any(fragment not in compact for fragment in required):
            raise RuntimeError(f"Apply the corrected restart blocks first: {engine.__name__}")
        if "stagnation.restart_due(n_iter,best_energy)" in compact:
            raise RuntimeError(f"Old global-best restart policy remains in {engine.__name__}")


def sha_file(path):
    """Hash file bytes for reproducible campaign and training provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    """Publish a complete JSON checkpoint atomically, never a partial file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_csv(path, frame):
    """Publish a complete CSV rather than modifying an existing file in place."""
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def all_campaign_jobs(seed):
    """Plan precisely two newly generated trajectories for each LJ20–100 size."""
    potential = LennardJones(epsilon=1.0, sigma=1.0)
    jobs = []
    for first, last, iterations in SCHEDULE:
        for n_atoms in range(first, last + 1):
            problem = ProblemConfig(n_atoms=n_atoms, potential=potential,
                                    local_optimizer_wrapper=local_relaxation)
            for run_index in range(RUNS_PER_SIZE):
                job = campaign_job(problem, make_config(iterations), run_index, seed)
                jobs.append((*job[:-1], job[-1].resolve()))
    jobs.sort(key=lambda job: (job[0], job[2]), reverse=True)
    assert len(jobs) == 162 and sum(job[1] for job in jobs) == 516_000
    return jobs


def verify_bank(jobs, databank, complete=False):
    """Reject foreign or malformed trajectories; return unfinished campaign jobs.

    A completed campaign contains exactly the expected CSVs and row counts.
    On resume, completed CSVs are reused only inside this specific campaign.
    """
    expected = {job[-1]: job for job in jobs}
    actual = {p.resolve() for p in databank.rglob("*.csv")}
    unexpected = actual - expected.keys()
    if unexpected:
        raise RuntimeError(f"Unexpected databank CSVs: {sorted(map(str, unexpected))[:5]}")
    missing = []
    for path, job in expected.items():
        if not path.exists():
            missing.append(job)
        elif not completed_run(path, job[0], job[1]):
            raise RuntimeError(f"Incomplete or incompatible trajectory: {path}")
    if complete and missing:
        raise RuntimeError(f"Training databank is incomplete: {len(missing)} missing runs")
    return missing


def run_generation(jobs, workers):
    """Execute independent fixed-budget training runs, abort on any failed job."""
    if not jobs:
        print("All 162 training trajectories already present.", flush=True)
        return
    print(f"\nSTAGE 1: {len(jobs)} missing trajectories, "
          f"{sum(j[1] for j in jobs):,} observations", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=mp.get_context("spawn"),
                             initializer=initialise_worker) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                n, run, budget = future.result()
                print(f"[TRAIN {count}/{len(jobs)}] DONE LJ{n} run {run}: {budget} rows", flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"TRAIN FAILED {futures[future][:3]}: {exc!r}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} generation jobs failed; benchmark not started. Resume after repair.")


def prepare_model(out, jobs):
    """Train one classifier after verification, or reload the exact saved snapshot.

    The hash inventory prevents silently reusing a model trained on different
    data. Every benchmark worker loads the same serialized classifier once.
    """
    inventory = {str(j[-1].relative_to(REPO_ROOT)): sha_file(j[-1]) for j in jobs}
    snapshot_path = out / "training_snapshot.json"
    model_path = out / "lj98_model.json"
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text())
        if snapshot["databank_sha256"] != inventory:
            raise RuntimeError("Training databank changed since model preparation; refusing to mix results.")
        if not model_path.is_file() or sha_file(model_path) != snapshot["model_sha256"]:
            raise RuntimeError("Saved model missing or changed; cannot safely resume benchmark.")
        print("Reusing the fixed trained model.", flush=True)
        return model_path
    if any((out / "runs").glob("*.json")):
        raise RuntimeError("Benchmark checkpoints exist without a verified training snapshot.")
    initialise_worker()
    problem = problem_for(BENCHMARK_N)
    start = time.perf_counter()
    model, X, y = ml.train_generalised_model(
        model=XGBClassifier(random_state=MODEL_SEED, n_jobs=1),
        problem_config=problem, ml_config=benchmark_ml_config(), half_life=HALF_LIFE)
    provenance = ml._get_model_provenance(model)
    training = provenance["training"]
    if training["training_cluster_sizes"] != list(range(88, 98)) or len(X) != 98_000:
        raise RuntimeError(f"Unexpected LJ98 training set: {training}")
    temp = out / "lj98_model.tmp.json"
    model.save_model(str(temp))
    os.replace(temp, model_path)
    atomic_json(snapshot_path, {"databank_sha256": inventory,
                               "model_sha256": sha_file(model_path),
                               "training_seconds": time.perf_counter() - start,
                               "training_observations": len(X),
                               "training_successes": int(y.sum()),
                               "provenance": provenance})
    return model_path


def initialise_benchmark_worker(model_path):
    """Load the common model and warm up both algorithms outside measured runs."""
    global _worker_model
    initialise_worker()
    _worker_model = XGBClassifier(n_jobs=1)
    _worker_model.load_model(str(model_path))
    _worker_model.set_params(n_jobs=1)
    problem = problem_for(BENCHMARK_N)
    coords = random_cluster(problem, seed=1234567)
    config = make_config(1)
    # Use an unreachable reference to force one iteration through each path.
    np.random.seed(1234567)
    bh.bh_rec_std_clusters(coords.copy(), problem, config, target_energy=-1e9)
    np.random.seed(1234567)
    ml.ml_bh_rec_std_clusters(coords.copy(), _worker_model, problem, config,
                             benchmark_ml_config(), target_energy=-1e9)


def benchmark_run(task):
    """Run one independently seeded LJ98 optimisation, save a durable checkpoint.

    Matching run indices use the same initial coordinates and initial NumPy
    RNG state. Subsequent random draws may differ between the algorithms.
    The CPU timer measures process CPU seconds; the library reports wall time.
    Both exclude model training, warm-up, random initialisation and output I/O.
    """
    algorithm, index, out = task
    seed = BENCHMARK_N * 100_000 + index
    problem = problem_for(BENCHMARK_N)
    config = make_config(BENCHMARK_BUDGET)
    coords = random_cluster(problem, seed=seed)
    np.random.seed(seed)
    target = float(LJ_GLOBAL_MINIMA[BENCHMARK_N])
    print(f"START {algorithm} run {index+1}/{BENCHMARK_RUNS} seed={seed}", flush=True)
    cpu_start = time.process_time()
    if algorithm == "standard_bh":
        result = bh.bh_rec_std_clusters(coords, problem, config, tolerance=TOLERANCE)
    elif algorithm == "ml_bh":
        result = ml.ml_bh_rec_std_clusters(coords, _worker_model, problem, config,
                                           benchmark_ml_config(), tolerance=TOLERANCE)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    cpu = time.process_time() - cpu_start
    best_coords, energy, iterations, accepted, elapsed = result
    reached = bool(energy <= target + TOLERANCE)
    if not reached and iterations != BENCHMARK_BUDGET:
        raise RuntimeError("Optimiser terminated without reaching target or full budget")
    row = {"algorithm": algorithm, "run_index": index, "seed": seed,
           "target_energy": target, "best_energy": float(energy),
           "energy_gap": float(energy - target), "iterations": int(iterations),
           "accepted_iterations": int(accepted), "target_reached": reached,
           "runtime_seconds": float(elapsed), "cpu_seconds": float(cpu),
           "best_coords": np.asarray(best_coords).tolist()}
    atomic_json(out / "runs" / f"{algorithm}_{index:03d}.json", row)
    return row


def load_results(out):
    """Load complete result checkpoints and validate run identity and termination."""
    results = {}
    target = float(LJ_GLOBAL_MINIMA[BENCHMARK_N])
    for path in sorted((out / "runs").glob("*.json")):
        row = json.loads(path.read_text())
        algorithm, index = row["algorithm"], row["run_index"]
        if (algorithm not in ("standard_bh", "ml_bh")
            or not isinstance(index, int) or not 0 <= index < BENCHMARK_RUNS
            or path.name != f"{algorithm}_{index:03d}.json"
            or row["seed"] != BENCHMARK_N * 100_000 + index
            or row["target_energy"] != target
            or row["target_reached"] != (row["best_energy"] <= target + TOLERANCE)
            or not 0 <= row["accepted_iterations"] <= row["iterations"] <= BENCHMARK_BUDGET
            or (not row["target_reached"] and row["iterations"] != BENCHMARK_BUDGET)
            or not np.isfinite([row["best_energy"], row["runtime_seconds"], row["cpu_seconds"]]).all()
            or row["runtime_seconds"] < 0 or row["cpu_seconds"] < 0
            or np.asarray(row["best_coords"]).shape != (BENCHMARK_N, 3)
            or not np.isfinite(row["best_coords"]).all()):
            raise RuntimeError(f"Invalid benchmark checkpoint: {path}")
        results[(algorithm, index)] = row
    return results


def publish_results(out, results):
    """Write trajectory CSVs and summary statistics including censored failures.

    EIT = total attempted iterations / successes; ERT = total wall seconds /
    successes; CPU ERT uses total process CPU seconds / successes. These are
    undefined when no run succeeds. Partial summaries are explicitly marked.
    """
    if not results:
        return
    df = pd.DataFrame([{k: v for k, v in row.items() if k != "best_coords"}
                       for row in results.values()]).sort_values(["algorithm", "run_index"])
    atomic_csv(out / "trajectories.csv", df)
    rows = []
    for algorithm, group in df.groupby("algorithm"):
        successes = int(group["target_reached"].sum())
        n = len(group)
        rows.append({"algorithm": algorithm, "runs_completed": n,
                     "runs_planned": BENCHMARK_RUNS, "complete": n == BENCHMARK_RUNS,
                     "successes": successes, "success_rate": successes/n,
                     "best_energy": group["best_energy"].min(),
                     "mean_best_energy": group["best_energy"].mean(),
                     "mean_iterations": group["iterations"].mean(),
                     "mean_runtime_seconds": group["runtime_seconds"].mean(),
                     "total_iterations": group["iterations"].sum(),
                     "total_runtime_seconds": group["runtime_seconds"].sum(),
                     "total_cpu_seconds": group["cpu_seconds"].sum(),
                     "EIT": group["iterations"].sum()/successes if successes else np.nan,
                     "ERT_seconds": group["runtime_seconds"].sum()/successes if successes else np.nan,
                     "CPU_ERT_seconds": group["cpu_seconds"].sum()/successes if successes else np.nan,
                     "runtime_ms_per_iteration": 1000*group["runtime_seconds"].sum()/group["iterations"].sum()
                     if group["iterations"].sum() else np.nan})
        best = min((v for (a, _), v in results.items() if a == algorithm),
                   key=lambda row: row["best_energy"])
        temp = out / f"best_{algorithm}.tmp.npy"
        np.save(temp, np.asarray(best["best_coords"]))
        os.replace(temp, out / f"best_{algorithm}.npy")
    summary = pd.DataFrame(rows)
    atomic_csv(out / "summary.csv", summary)
    if len(results) == 2 * BENCHMARK_RUNS:
        by = summary.set_index("algorithm")
        comparison = {"complete": True}
        for metric in ("EIT", "ERT_seconds", "CPU_ERT_seconds"):
            standard, assisted = by.loc["standard_bh", metric], by.loc["ml_bh", metric]
            comparison[metric + "_standard_over_ml"] = (
                float(standard/assisted) if np.isfinite(standard) and np.isfinite(assisted) and assisted > 0 else None)
        atomic_json(out / "comparison.json", comparison)


def run_benchmark(out, model_path, workers):
    """Run 50 paired seeds per algorithm, with per-run persistent checkpoints."""
    results = load_results(out)
    publish_results(out, results)
    jobs = []
    for index in range(BENCHMARK_RUNS):
        # Alternate submission order to reduce systematic order effects.
        order = ("standard_bh", "ml_bh") if index % 2 == 0 else ("ml_bh", "standard_bh")
        jobs.extend((a, index, out) for a in order if (a, index) not in results)
    print(f"\nSTAGE 2: {len(results)}/100 benchmark runs complete; {len(jobs)} remaining", flush=True)
    failures = []
    if jobs:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=mp.get_context("spawn"),
                                 initializer=initialise_benchmark_worker,
                                 initargs=(model_path,)) as pool:
            futures = {pool.submit(benchmark_run, task): task for task in jobs}
            for future in as_completed(futures):
                try:
                    row = future.result()
                    results[(row["algorithm"], row["run_index"])] = row
                    publish_results(out, results)
                    print(f"[BENCH {len(results)}/100] {row['algorithm']} #{row['run_index']+1} "
                          f"E={row['best_energy']:.8f} iterations={row['iterations']} "
                          f"time={row['runtime_seconds']:.2f}s success={row['target_reached']}", flush=True)
                except Exception as exc:
                    failures.append(str(exc))
                    print(f"BENCH FAILED {futures[future][:2]}: {exc!r}", flush=True)
    results = load_results(out)
    publish_results(out, results)
    if failures or len(results) != 2 * BENCHMARK_RUNS:
        raise RuntimeError("Benchmark incomplete; retain checkpoints and use --resume.")
    print(pd.read_csv(out / "summary.csv").to_string(index=False), flush=True)
    print(f"\nCOMPLETE: {out}", flush=True)


def main():
    """Explicitly reset once or resume the same fingerprinted overnight campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reset", action="store_true", help="DELETE old LJ databank and data_generation, then start a new campaign.")
    mode.add_argument("--resume", action="store_true", help="Continue the existing campaign without deletion.")
    mode.add_argument("--dry-run", action="store_true", help="Check the restart fix and print the plan without changing files.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--campaign-name", default="overnight_LJ98_episode_restart")
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0:
        parser.error("--workers must be positive and --seed non-negative")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.campaign_name) or args.campaign_name in {"databank", "data_generation"}:
        parser.error("Invalid or reserved campaign name")
    os.chdir(REPO_ROOT)
    verify_restart_fix()
    root = REPO_ROOT / "basin_hopping_data" / "xgboost_basin_hopping" / "LJ"
    databank, generation = root / "databank", root / "data_generation"
    out = root / args.campaign_name
    # No symlinked deletion targets or redirected ancestors.
    for path in (root, databank, generation, out):
        if path.is_symlink() or path.resolve() != path:
            raise RuntimeError(f"Refusing redirected path: {path}")
    jobs = all_campaign_jobs(args.seed)
    if any(not j[-1].is_relative_to(databank) for j in jobs):
        raise RuntimeError("Library databank location differs from the intended LJ path")
    files = sorted((REPO_ROOT / "src" / "main_code").rglob("*.py"))
    fingerprint = {str(p.relative_to(REPO_ROOT)): sha_file(p) for p in files
                   if p.resolve() != Path(__file__).resolve()}
    settings = {"restart_policy": "episode_best_v1", "local_optimizer": "lbfgs_njit",
                "restart_min_improvement": bh.RESTART_MIN_IMPROVEMENT,
                "schedule": [list(x) for x in SCHEDULE], "runs_per_size": RUNS_PER_SIZE,
                "data_seed": args.seed, "workers": args.workers,
                "potential": "LJ", "potential_parameters": [1.0, 1.0],
                "beta": BETA, "delta": DELTA, "restart_patience": RESTART_PATIENCE,
                "benchmark_n_atoms": BENCHMARK_N, "benchmark_runs_per_algorithm": BENCHMARK_RUNS,
                "benchmark_max_iter": BENCHMARK_BUDGET, "target_energy": LJ_GLOBAL_MINIMA[BENCHMARK_N],
                "tolerance": TOLERANCE, "benchmark_record_databank": False,
                "selection_strategy": "hybrid", "candidates": CANDIDATES,
                "training_clusters": TRAINING_CLUSTERS, "half_life": HALF_LIFE,
                "model_parameters": {"random_state": MODEL_SEED, "n_jobs": 1},
                "benchmark_seed_policy": "9800000 + run_index, zero-based",
                "source_sha256": fingerprint, "script_sha256": sha_file(Path(__file__)),
                "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                             "xgboost": xgboost.__version__, "numba": numba.__version__}}
    print(f"Plan: 162 training runs / 516,000 observations; then 50 standard + 50 ML LJ98 runs.\n"
          f"Workers: {args.workers}. Max benchmark iterations per run: {BENCHMARK_BUDGET:,}.\n"
          f"Reset targets: {databank}\n               {generation}\nOutput: {out}", flush=True)
    if args.dry_run:
        print("DRY RUN: no files deleted or written.", flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    # Prevent two copies of this overnight campaign from using the same databank.
    with (root / ".overnight.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another overnight campaign is running.") from None
        manifest = out / "campaign.json"
        if args.reset:
            if out.exists():
                raise FileExistsError(f"Campaign already exists: {out}. Use --resume or a new campaign name.")
            out.mkdir()
            (out / "runs").mkdir()
            atomic_json(manifest, {"settings": settings, "reset_complete": False})
            # Exact paths only; unrelated OP data, highscore records, plots and
            # prior benchmark folders are untouched. No backup is created.
            for path in (databank, generation):
                if path.exists():
                    shutil.rmtree(path)
                print(f"CLEARED {path}", flush=True)
            databank.mkdir()
            atomic_json(manifest, {"settings": settings, "reset_complete": True})
        else:
            if not manifest.is_file():
                raise RuntimeError("No existing overnight campaign. Start with --reset.")
            previous = json.loads(manifest.read_text())
            if not previous.get("reset_complete"):
                raise RuntimeError("Reset was interrupted. Inspect the paths and use a new campaign name with --reset.")
            if previous["settings"] != settings:
                raise RuntimeError("Campaign settings, worker count, source code or environment changed; cannot safely resume.")
        started = time.perf_counter()
        missing = verify_bank(jobs, databank)
        if missing and (out / "training_snapshot.json").exists():
            raise RuntimeError("Databank changed after training; refusing to mix benchmark results.")
        run_generation(missing, args.workers)
        verify_bank(jobs, databank, complete=True)
        print("Verified exactly 162 fixed-length trajectories and 516,000 rows.", flush=True)
        model_path = prepare_model(out, jobs)
        run_benchmark(out, model_path, args.workers)
        print(f"Elapsed for this invocation: {(time.perf_counter()-started)/3600:.2f} hours", flush=True)


if __name__ == "__main__":
    main()
