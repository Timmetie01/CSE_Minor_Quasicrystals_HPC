"""OP70 tuning sandbox. Put this file in the project root.

    python sandbox.py --dry-run     Validate settings and show the plan only.
    python -u sandbox.py            Run the selected mode.

Edit the configuration block below. All workers use the same search settings
and different seeds. Importing this module never starts an optimisation.
"""

import argparse
import os
from pathlib import Path

# Set before numerical imports. Each walker already has its own process.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[name] = "1"

from src.main_code.classes import LennardJones, OscillatingPair
from src.main_code.global_optimizers.basin_hopping_library.config import (
    BenchmarkConfig,
    LayerConfig,
    LBHConfig,
    ParallelConfig,
    ProblemConfig,
)
from src.main_code.global_optimizers.basin_hopping_library.LBH import (
    _op_connected,
    _op_interaction_range,
    coordination_numbers,
    parallel_layered_basin_hopping,
)

# ===================== EDIT YOUR SETTINGS HERE =====================

# False returns results in memory and prints minima. True also saves every
# proposal and generates excel_input.csv in a new timestamped directory.
RUN_EXPERIMENT = True
OUTPUT_ROOT = (
    Path(__file__).resolve().parent / "basin_hopping_data" / "layered_basin_hopping" / "benchmarks"
)

N_ATOMS = 70
POTENTIAL = "OP"  # "LJ" or "OP" (tapered oscillating pair)
LJ_EPSILON, LJ_SIGMA = 1.0, 1.0
LOCAL_OPTIMIZER = None  # Repo Numba L-BFGS. Override with a callable returning (N,3) coordinates.
OP_FREQUENCY, OP_PHASE = 7.5, 0.59  # Geometric defaults calibrated for this OP only.

# beta sets Metropolis acceptance. magnitude_beta controls the distribution
# of lengths. Use magnitude_kind="uniform" to ignore both shape parameters.
# Each moved atom gets an independent length and direction. A cosine cap
# of 1.0 gives a full sphere. A cap of 0.5 favours inward motion.
SEARCH = LBHConfig(
    max_iter=50000,  # Per walker, including rejections and all restarts.
    global_patience=5_000,  # Stale proposals since the last episode improvement.
    min_improvement=1e-5,  # Cumulative reset threshold and target tolerance.
    accept_neutral=True,  # False rejects abs(delta_energy) <= min_improvement.
    neighbor_cutoff=None,  # Auto LJ 1.4 or OP 2.141793928. Set a float to override.
    surface_cn_less_than=10,  # Surface includes counts 0 through 8.
    core_radius=None,  # Auto LJ 1.3 or scaled OP radius. Surface takes priority.
    restart_density=0.5,
    restart_min_separation=0.8,  # Multiple of the potential's characteristic distance.
    op_max_start_draws=100,  # OP only. Disconnected relaxed trials are rejected.
    # Layer patience = max(1, floor(multiplier * atoms at phase entry)).
        surface=LayerConfig(
        patience_multiplier=3,
        beta=5.0,
        magnitude_kind="uniform",
        magnitude_lower=0.05,
        magnitude_upper=0.8,
        max_radial_cosine=0.6,
    ),
    intermediate=LayerConfig(
        patience_multiplier=5,
        beta=5.0,
        magnitude_kind="uniform",
        magnitude_lower=0.05,
        magnitude_upper=1,
        max_radial_cosine=1.0,
    ),
    core=LayerConfig(
        patience_multiplier=3,
        beta=5.0,
        magnitude_kind="uniform",
        magnitude_lower=0.05,
        magnitude_upper=1.2,
        max_radial_cosine=1.0,
    ),
)

PARALLEL = ParallelConfig(
    workers=10,
    runs=10,
    seed_start=7530,

    cooperative=True,
    warmup_episodes=0,
    adoption_fraction=1.0,
    min_global_improvement=1e-5,
    allow_self_adoption=False,

    # Alternate between standard and exploitative
    # acceptance policies after adoption.
    alternate_adoption_beta_multiplier=1.0,
)

# The project's LJ_GLOBAL_MINIMA table supplies this unit-LJ70 value.
# For another problem, set your own target here or keep the automatic None.
USE_LJ70_TARGET = POTENTIAL == "LJ" and N_ATOMS == 70 and (LJ_EPSILON, LJ_SIGMA) == (1.0, 1.0)
BENCHMARK = BenchmarkConfig(
    experiment="OP70_V3_AdaptiveBeta",
    target=-366.892251 if USE_LJ70_TARGET else None,
    reference_energy=None,  # Optional second energy threshold for Excel.
    stop_at_target=False,  # True stops each walker on its own first hit.
    progress_every=1_000,  # Applies to both modes. Zero silences progress.
    coordinates=True,  # Experiment only. False leaves structural metrics blank.
    chunk_size=1_000,  # Maximum buffered proposal rows per walker.
    convergence_every=1_000,  # Checkpoint spacing for convergence.csv.
)

# ======================= END OF SETTINGS =======================


def _print_op_diagnostics(problem, result):
    """Report each lean walker's best geometry and overall rejection counts.

    The first-shell test is diagnostic only. It also flags a detached group
    linked to the main cluster only by a longer-range OP interaction.
    """
    s = result.summary
    x = result.best_coords
    first_shell = problem.cutoff
    isolated = int((coordination_numbers(x, first_shell) == 0).sum())
    print(
        f"  OP best | first-shell connected {_op_connected(x, first_shell)} | "
        f"atoms without a first-shell neighbour {isolated}"
    )
    print(
        f"  OP run  | start retries {s['op_start_retries']} | "
        f"disconnected trials rejected {s['op_disconnected_trials']}"
    )


def main():
    """Validate model and geometry, then launch the chosen run with a macOS spawn guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print settings without running or saving")
    args = parser.parse_args()
    if POTENTIAL == "LJ":
        potential = LennardJones(LJ_EPSILON, LJ_SIGMA)
    elif POTENTIAL == "OP":
        potential = OscillatingPair(OP_FREQUENCY, OP_PHASE)
    else:
        raise ValueError("POTENTIAL must be LJ or OP")
    problem = ProblemConfig(n_atoms=N_ATOMS, potential=potential, local_optimizer_wrapper=LOCAL_OPTIMIZER)
    mode = "cooperative" if PARALLEL.cooperative else "independent"
    print(
        f"{POTENTIAL}{N_ATOMS} | {mode} | {PARALLEL.runs} runs | {min(PARALLEL.workers, PARALLEL.runs)} workers | "
        f"{PARALLEL.runs * SEARCH.max_iter:,} proposals maximum | recording {RUN_EXPERIMENT}"
    )
    print("Neighbour cutoff and core radius", SEARCH.resolved_geometry(problem))
    if POTENTIAL == "OP":
        print(f"OP connectivity limit {_op_interaction_range(problem):.9f} | first shell {problem.cutoff:.9f}")
    print(SEARCH, PARALLEL, BENCHMARK, sep="\n")
    if RUN_EXPERIMENT:
        print("Output root", OUTPUT_ROOT)
        if BENCHMARK.coordinates:
            size = PARALLEL.runs * SEARCH.max_iter * (74 * N_ATOMS + 8)
            print(f"Coordinate snapshots up to {size / 1e9:.2f} GB, plus CSV files.")
    if args.dry_run:
        return
    if RUN_EXPERIMENT:
        from src.main_code.global_optimizers.basin_hopping_library.LBH_experiments import (
            run_experiment,
        )

        return run_experiment(problem, SEARCH, PARALLEL, BENCHMARK, OUTPUT_ROOT)
    results = parallel_layered_basin_hopping(
        problem,
        SEARCH,
        PARALLEL,
        target=BENCHMARK.target,
        stop_at_target=BENCHMARK.stop_at_target,
        progress_every=BENCHMARK.progress_every,
    )
    for result in results:
        s = result.summary
        print(
            f"W{s['worker_id'] + 1} | seed {s['seed']} | best {result.best_energy:.9f} at {result.best_iteration:,} | "
            f"restarts {s['random_restarts']} | adoptions {s['adoptions']} | {s['elapsed_seconds']:.2f} s"
        )
        if POTENTIAL == "OP":
            _print_op_diagnostics(problem, result)
    best = min(results, key=lambda result: result.best_energy)
    print(f"Lowest energy {best.best_energy:.12f}")
    # best.best_coords contains the corresponding (N,3) array for further work.
    return results


if __name__ == "__main__":
    main()
