"""Standard basin-hopping optimisation, training-data generation and benchmarks.

ProblemConfig defines the cluster, pair potential, derivative, characteristic
length, coordination-shell cutoffs and local optimiser. BHConfig defines beta,
delta, restart patience and the fixed iteration budget. Random cluster generation, single-atom
perturbations, feature extraction and LJ reference energies are shared with
feature_extraction.py. All paths are relative to the repository root (working
directory). Standard BH does not use a trained model. Supervised observations
use the configured potential's XGBoost feature schema by default; research
callers may explicitly request other available features.
"""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.main_code import potentials_calculations as pot
from .config import BHConfig, ProblemConfig

from .feature_extraction import (
    FEATURE_NAMES,
    LJ_GLOBAL_MINIMA,
    production_feature_names,
    create_observation,
    random_cluster,
    random_perturbation,
)


# Shared metadata schema for both potentials and both BH algorithms.
DATABANK_METADATA_COLUMNS = [
    "n_atoms",
    "run_id",
    "iteration",
    "energy_before",
    "energy_after_optimization",
    "delta_energy",
    "success",
    "accepted",
    "predicted_probability",
    "best_energy_before",
    "selection_strategy",
    "n_pert_candidates",
    "beta",
    "delta",
]

DATABANK_RUN_METADATA_COLUMNS = [
    "potential",
    "potential_parameters",
    "max_iter",
    "restart_patience",
    "run_completed",
    "target_energy",
    "tolerance",
    "initial_seed",
    "trajectory_seed",
]


def _validate_coordinates(
    input_coords: np.ndarray,
    problem_config: ProblemConfig,
    min_atoms: int = 1,
) -> np.ndarray:
    """Copy coordinates and check consistency with the physical configuration.

    :param input_coords: array_like, shape (N, 3)
        Coordinates to validate; the input is not modified.
    :param problem_config: ProblemConfig
        Configuration specifying the required number of atoms.
    :param min_atoms: int
        Minimum supported cluster size (default 1; feature extraction needs 2).
    :returns: ndarray, shape (N, 3)
        Independent floating-point copy of the input.
    :raises ValueError: If shape, size or finiteness is invalid.
    """
    coords = np.array(input_coords, dtype=float, copy=True)
    if coords.shape != (problem_config.n_atoms, 3):
        raise ValueError("Coordinates must have shape (problem_config.n_atoms, 3)")
    if len(coords) < min_atoms:
        raise ValueError(f"At least {min_atoms} atom(s) required")
    if not np.all(np.isfinite(coords)):
        raise ValueError("Coordinates must contain only finite values")
    return coords

def _relax_and_evaluate(
    coords: np.ndarray,
    problem_config: ProblemConfig,
) -> tuple[np.ndarray, float]:
    """Relax a cluster and evaluate its energy with the configured potential.

    :param coords: ndarray, shape (N, 3)
        Coordinates to relax. The optimiser may modify this array in place.
    :param problem_config: ProblemConfig
        Supplies the configured local optimiser and pair potential.
        The local optimiser wrapper must accept coordinates as its
        only required argument and return only relaxed coordinates.
        Potential-specific arguments must already be bound to the wrapper.

    :returns: tuple[ndarray, float]
        Relaxed coordinates and their finite total pair potential energy.
    :raises ValueError: If relaxed coordinates or energy are invalid.
    :raises TypeError: If the configured optimiser has an incompatible interface.
    """
    relaxed = problem_config.local_optimizer_wrapper(coords)
    relaxed = np.asarray(relaxed, dtype=float)
    if relaxed.shape != (problem_config.n_atoms, 3):
        raise ValueError("Local optimiser must return coordinates of shape (N, 3)")
    if not np.all(np.isfinite(relaxed)):
        raise ValueError("Local optimiser returned non-finite coordinates")
    energy = float(pot.cluster_potential(relaxed, problem_config.potential_function))
    if not np.isfinite(energy):
        raise ValueError("Local optimisation produced a non-finite energy")
    return relaxed, energy

# ============================================================
# PERMANENT RANDOM RESTART POLICY
# ============================================================

RESTART_MIN_IMPROVEMENT = 1e-5

class _StagnationTracker:
    """
    Track meaningful improvements in the best energy of the current episode.

    An episode starts at the initial relaxation or immediately after a
    random restart. The caller supplies the episode best, never the global
    best. Restart after restart_patience attempted BH moves without a
    cumulative improvement of at least RESTART_MIN_IMPROVEMENT.
    """

    def __init__(
        self,
        best_energy: float,
        restart_patience: int,
    ):
        _validate_run_count(restart_patience)
        self.restart_patience = int(restart_patience)
        self.reset(0, best_energy)

    def reset(
        self,
        n_iter: int,
        best_energy: float,
    ) -> None:
        """
        Reset the counter and anchor to the supplied episode energy.

        On a restart, use the newly relaxed cluster energy.
        """

        self.last_improvement_iter = n_iter
        self.improvement_anchor = best_energy

    def restart_due(
        self,
        n_iter: int,
        best_energy: float,
    ) -> bool:
        """
        Determine whether the current episode has stagnated.

        best_energy is the running episode minimum, not the global record.
        """

        # Check for a meaningful cumulative improvement.
        if (
            self.improvement_anchor - best_energy
            >= RESTART_MIN_IMPROVEMENT
        ):

            self.reset(n_iter, best_energy)

        # Check the number of iterations since the last
        # meaningful improvement or restart.
        return (
            n_iter - self.last_improvement_iter
            >= self.restart_patience
        )

def _restart_cluster(
    problem_config: ProblemConfig,
) -> tuple[np.ndarray, float]:
    """
    Generate and locally optimise a fresh random cluster.

    The seed is drawn from NumPy's global random state
    to preserve reproducibility across benchmark runs.
    """

    restart_seed = int(
        np.random.randint(0, 2**31 - 1)
    )

    restart_coords = random_cluster(
        problem_config=problem_config,
        density=0.5,
        min_separation=0.8,
        seed=restart_seed,
    )

    return _relax_and_evaluate(
        restart_coords,
        problem_config,
    )

def _resolve_target_energy(
    problem_config: ProblemConfig,
    target_energy: float | None = None,
) -> float:
    """Resolve the reference energy used in a convergence-based experiment.

    :param problem_config: ProblemConfig
        Supplies cluster size and potential type.
    :param target_energy: float or None
        Explicit reference energy for the configured physical potential. If None,
        use LJ_GLOBAL_MINIMA for standard LJ; OP requires an explicit value.
    :returns: float
        Finite reference energy, in the units of the configured potential.
    :raises ValueError: If the reference is unavailable or invalid.
    :note: The caller must ensure any explicit energy is a valid, attainable
        reference for the exact potential and cluster size being studied.
    """
    if target_energy is None:
        if problem_config.potential_function_type != "LJ":
            raise ValueError("OP convergence runs require an explicit target_energy")
        if problem_config.n_atoms not in LJ_GLOBAL_MINIMA:
            raise ValueError("No LJ reference minimum for this cluster size")
        epsilon, _ = problem_config.potential.potential_parameters
        target_energy = epsilon * LJ_GLOBAL_MINIMA[problem_config.n_atoms]
    if isinstance(target_energy, (bool, np.bool_)) or not isinstance(
        target_energy, (int, float, np.integer, np.floating)
    ) or not np.isfinite(target_energy):
        raise ValueError("target_energy must be a finite numeric value")
    return float(target_energy)

def _validate_tolerance(tolerance: float) -> None:
    """Check the absolute energy tolerance for convergence.

    :param tolerance: float
        Finite, strictly positive absolute energy tolerance.
    :returns: None
    :raises ValueError: If tolerance is not a finite positive number.
    """
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(
        tolerance, (int, float, np.integer, np.floating)
    ) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

def _validate_run_count(n_runs: int) -> None:
    """Validate the number of independent trajectories.

    :param n_runs: int
        Strictly positive number of trajectories, excluding booleans.
    :returns: None
    :raises TypeError: If n_runs is not an integer.
    :raises ValueError: If n_runs is not positive.
    """
    if isinstance(n_runs, (bool, np.bool_)) or not isinstance(n_runs, (int, np.integer)):
        raise TypeError("Number of runs must be an integer")
    if n_runs <= 0:
        raise ValueError("Number of runs must be positive")

def _data_stopping_criterion(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    until_global_minimum: bool,
    target_energy: float | None,
    tolerance: float,
) -> tuple[int, float | None]:
    """Determine the iteration budget and target for data generation.

    :param problem_config: ProblemConfig
        Physical configuration for resolving a reference energy.
    :param bh_config: BHConfig
        Supplies the maximum iteration count for both stopping modes.
    :param until_global_minimum: bool
        True terminates when the reference energy is reached or beaten
        within tolerance, or when bh_config.max_iter is exhausted.
        False selects exactly bh_config.max_iter iterations.
    :param target_energy: float or None
        Optional explicit reference energy, valid only in convergence mode.
    :param tolerance: float
        Energy tolerance for convergence mode.
    :returns: tuple
        Maximum iteration count and reference energy (or None).
    :raises TypeError: If until_global_minimum is not boolean.
    :raises ValueError: If stopping settings are inconsistent or invalid.
    """
    if not isinstance(until_global_minimum, (bool, np.bool_)):
        raise TypeError("until_global_minimum must be a boolean")

    if until_global_minimum:
        _validate_tolerance(tolerance)
        return bh_config.max_iter, _resolve_target_energy(
            problem_config, target_energy
        )

    if target_energy is not None:
        raise ValueError("target_energy is only used in convergence mode")

    return bh_config.max_iter, None

def _run_bh(
    input_coords: np.ndarray,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    perturbation_type: str = "random",
    *,
    reference: float | None = None,
    tolerance: float = 1e-5,
    timed: bool = False,
    record_observations: bool = False,
    run_id: int | None = None,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, float, int, int, float | None, float | None, list[dict]]:
    """Shared standard BH engine. Initial relaxation and restarts are not iterations.

    The current energy, episode best and global best are tracked separately.
    Stagnation is measured against the best energy since the last restart,
    not the global best. A restart resets the episode best to the newly
    relaxed cluster energy while preserving the global record. With recording
    enabled, the pre-relaxation candidate is preserved and its observed label
    is computed using the energies already evaluated by BH.
    """
    coords = _validate_coordinates(
        input_coords, problem_config, min_atoms=2 if record_observations else 1
    )
    if perturbation_type != "random":
        raise ValueError("Unsupported perturbation type")
    if not isinstance(timed, (bool, np.bool_)):
        raise TypeError("timed must be a boolean")

    if record_observations:
        if feature_names is None:
            feature_names = production_feature_names(problem_config)
        else:
            feature_names = list(feature_names)
        if (
            not feature_names
            or len(feature_names) != len(set(feature_names))
            or not set(feature_names).issubset(FEATURE_NAMES)
        ):
            raise ValueError("Invalid observation feature subset")

    beta = bh_config.beta
    delta = bh_config.delta
    max_iter = bh_config.max_iter
    patience = bh_config.restart_patience
    _validate_run_count(patience)
    observations = []
    time_to_best = None
    total_time = None
    start_time = perf_counter() if timed else None

    coords, energy = _relax_and_evaluate(coords, problem_config)
    best_coords = coords.copy()
    best_energy = energy
    # The first search episode starts at the initial relaxed minimum.
    episode_best_energy = energy
    if timed:
        time_to_best = perf_counter() - start_time

    n_iter = 0
    n_accepted = 0
    stagnation = _StagnationTracker(episode_best_energy, patience)

    while n_iter < max_iter and (
        reference is None or best_energy > reference + tolerance
    ):
        n_iter += 1
        pert_coords = random_perturbation(coords, delta, problem_config)
        new_coords, new_energy = _relax_and_evaluate(
            pert_coords.copy() if record_observations else pert_coords,
            problem_config,
        )
        delta_energy = new_energy - energy
        accepted = delta_energy < 0.0 or np.random.rand() < np.exp(-beta * delta_energy)

        if record_observations:
            observations.append(create_observation(
                coords=coords,
                pert_coords=pert_coords,
                best_energy_before=best_energy,
                iteration=n_iter,
                run_id=run_id,
                accepted=accepted,
                problem_config=problem_config,
                initial_energy=energy,
                new_energy=new_energy,
                feature_names=feature_names,
            ))

        if accepted:
            n_accepted += 1
            coords, energy = new_coords, new_energy
            # Uphill moves never erase progress within the episode.
            episode_best_energy = min(episode_best_energy, energy)
            if energy < best_energy:
                best_coords, best_energy = coords.copy(), energy
                if timed:
                    time_to_best = perf_counter() - start_time

        if (
            n_iter < max_iter
            and (reference is None or best_energy > reference + tolerance)
            and stagnation.restart_due(n_iter, episode_best_energy)
        ):
            coords, energy = _restart_cluster(problem_config)
            if energy < best_energy:
                best_coords, best_energy = coords.copy(), energy
                if timed:
                    time_to_best = perf_counter() - start_time
            # Start a new episode independently of the global record.
            episode_best_energy = energy
            stagnation.reset(n_iter, episode_best_energy)

    if timed:
        total_time = perf_counter() - start_time

    return (
        best_coords, best_energy, n_iter, n_accepted,
        time_to_best, total_time, observations,
    )

# lean Basin hopping stop at imax_iter. Does not record any observations
def basin_hopping_opt(
    input_coords: np.ndarray,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    perturbation_type: str = "random",
    timed: bool = False,
) -> tuple[np.ndarray, float, int, int, float | None, float | None]:
    """Perform standard basin hopping for exactly the configured iteration count.

    Relax the initial cluster, then repeatedly perturb one atom, relax the
    candidate and accept downhill moves or uphill moves with probability
    exp(-beta * delta_energy). Track the lowest energy encountered separately
    from the current configuration. No ML features are calculated.

    :param input_coords: ndarray, shape (N, 3)
        Initial coordinates. The original input is not modified.
    :param problem_config: ProblemConfig
        Cluster size, pair potential, derivative and local optimiser.
    :param bh_config: BHConfig
        Validated beta, delta and positive max_iter.
    :param perturbation_type: str
        Perturbation mechanism; only "random" is supported (default).
    :param timed: bool
        Measure elapsed wall-clock time if True (default False). Both timings
        include initial relaxation and energy evaluation.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time).
        n_iter excludes initial relaxation. n_accepted counts accepted moves.
        Timing values are in seconds, or None when timed is False.
    :raises TypeError: If timed is not boolean or the optimiser is incompatible.
    :raises ValueError: If coordinates, perturbation type or relaxation are invalid.
    :note: Does not terminate early on reaching a reference energy. Uses NumPy's
        global random state for perturbations and Metropolis decisions.
    """
    best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time, _ = _run_bh(
        input_coords=input_coords,
        problem_config=problem_config,
        bh_config=bh_config,
        perturbation_type=perturbation_type,
        timed=timed,
    )
    return best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time

#stop either at global min or max iter. records observations to be sent to databank
def bh_data_creation(
    input_coords: np.ndarray,
    run_id: int,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    perturbation_type: str = "random",
    *,
    until_global_minimum: bool = False,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, float, int, int, list[dict]]:
    """Perform standard BH while recording every attempted perturbation.

    The production XGBoost features and seven outcome fields are recorded
    by default, regardless of acceptance. Research callers may supply an
    explicit feature subset. The relaxed candidate is obtained from a copy
    of the perturbation to preserve its pre-relaxation coordinates.
    Previously evaluated energies are passed to create_observation() to
    avoid redundant pair-potential evaluations. Success remains an
    improvement over the current basin by more than 1e-5.

    :param input_coords: ndarray, shape (N, 3)
        Initial coordinates; not modified. At least two atoms are required.
    :param run_id: int
        Trajectory identifier used for grouped ML train/test splitting.
    :param problem_config: ProblemConfig
        Physical parameters, coordination cutoffs and local optimiser.
    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration count for both
        stopping modes.
    :param perturbation_type: str
        Only "random" is supported (default).
    :param until_global_minimum: bool
        False (default) performs exactly bh_config.max_iter iterations.
        True explicitly opts into convergence-based research runs, stopping
        at the reference energy or the iteration limit.
    :param target_energy: float or None
        Explicit reference energy for convergence mode. If None, the standard LJ
        reference table is used for LJ. OP requires a matching explicit reference.
    :param tolerance: float
        Positive energy tolerance (default 1e-5); distinct from the observation
        labelling threshold. Used only in convergence mode.
    :param feature_names: list[str] or None
        Optional ordered research subset; None selects the production
        schema for the configured potential.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, observations).
        observations contains one dict per attempted move, possibly zero if
        the initial relaxed cluster already satisfies the reference criterion.
    :raises ValueError: If coordinates, stopping settings, relaxation or
        perturbation type are invalid, or the reference is unavailable.
    :raises TypeError: If the stopping flag or optimiser interface is invalid.
    :note: Both stopping modes are bounded by bh_config.max_iter.
        Reaching the iteration limit does not imply that the reference
        energy has been reached.
    """
    _, reference = _data_stopping_criterion(
        problem_config, bh_config, until_global_minimum, target_energy, tolerance
    )
    best_coords, best_energy, n_iter, n_accepted, _, _, observations = _run_bh(
        input_coords=input_coords,
        problem_config=problem_config,
        bh_config=bh_config,
        perturbation_type=perturbation_type,
        reference=reference,
        tolerance=tolerance,
        record_observations=True,
        run_id=run_id,
        feature_names=feature_names,
    )
    return best_coords, best_energy, n_iter, n_accepted, observations

#stops at glabal min, unless the max iter is reached. (Usually have high max iter in Problem Config). Does not record observations for every hop
def bh_rec_std_clusters(
    input_coords: np.ndarray,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    tolerance: float = 1e-5,
    *,
    target_energy: float | None = None,
) -> tuple[np.ndarray, float, int, int, float]:
    """Run basin hopping until the reference energy is reached
    or beaten within tolerance, or until the maximum number
    of iterations is exhausted.

    Unlike basin_hopping_opt(), this routine permits early termination
    when the reference energy is reached. It does not record features
    or per-move observations.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates; not modified.
    :param problem_config: ProblemConfig
        Physical problem and matching local optimiser. Without an explicit
        reference, LJ cluster sizes must appear in LJ_GLOBAL_MINIMA.
    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration budget.
    :param tolerance: float
        Positive energy tolerance for reaching the reference (default 1e-5).
    :param target_energy: float or None
        Optional explicit reference energy; required for OP.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, total_time).
        total_time is in seconds and includes initial relaxation.
        n_iter can be zero if the initial relaxation already satisfies
        the reference criterion.
    :raises ValueError: If coordinates, target, tolerance or relaxation
        are invalid.
    :note: Reaching the iteration limit does not imply convergence.
        No global-minimum guarantee is implied by an arbitrary user target.
    """
    _validate_tolerance(tolerance)
    reference = _resolve_target_energy(problem_config, target_energy)
    best_coords, best_energy, n_iter, n_accepted, _, total_time, _ = _run_bh(
        input_coords=input_coords,
        problem_config=problem_config,
        bh_config=bh_config,
        reference=reference,
        tolerance=tolerance,
        timed=True,
    )
    return best_coords, best_energy, n_iter, n_accepted, total_time

def _experiment_metadata(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    reference: float | None,
    tolerance: float,
) -> dict:
    """Common reproducibility metadata for standard BH experiments."""
    parameters = problem_config.potential.potential_parameters
    return {
        "algorithm": "basin_hopping",
        "potential": problem_config.potential_function_type,
        "n_atoms": int(problem_config.n_atoms),
        "potential_parameters": [float(x) for x in parameters],
        "beta": float(bh_config.beta),
        "delta": float(bh_config.delta),
        "max_iter": int(bh_config.max_iter),
        "target_energy": reference,
        "tolerance": float(tolerance) if reference is not None else None,
        "restart_patience": int(bh_config.restart_patience),
        "restart_min_improvement": RESTART_MIN_IMPROVEMENT,
        "density": 0.5,
        "min_separation": 0.8,
    }


def _write_metadata(path: Path, metadata: dict) -> None:
    """Write experiment metadata as JSON."""
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def benchmark_bh(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_runs: int = 40,
    *,
    tolerance: float = 1e-5,
    target_energy: float | None = None,
    experiment_name: str | None = None,
) -> pd.DataFrame:
    """
    Benchmark independent standard basin-hopping runs.

    Each run terminates when the reference energy is reached
    or beaten within tolerance, or when bh_config.max_iter
    is exhausted.

    Individual trajectory results are checkpointed after
    each completed run. A runtime histogram is saved
    upon completion.

    Cluster generation and output I/O are excluded from
    optimisation timing.

    Random seeds are generated internally using the cluster
    size and trajectory index:

        seed = n_atoms * 100_000 + i

    This ensures identical initial configurations across
    experimental configurations, independently of n_runs.

    :param problem_config: ProblemConfig
        Cluster size, potential, characteristic distance
        and local optimiser.

    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration
        budget per run.

    :param n_runs: int
        Positive number of independent trajectories.
        Default is 40.

    :param tolerance: float
        Positive energy convergence tolerance.
        Default is 1e-5.

    :param target_energy: float or None
        Explicit reference energy; required for OP
        and optional for LJ.

    :param experiment_name: str or None
        Optional descriptive experiment identifier.

        May contain letters, numbers, underscores
        and hyphens.

        If supplied, existing files with the same
        experiment name cannot be overwritten.

        If None, a unique experiment ID is generated.
        Every experiment has its own output directory.

    :returns: pd.DataFrame
        Individual trajectory results, including seeds,
        optimisation outcomes, runtime and configuration
        parameters.

        Saves metadata.json, trajectories.csv, summary.csv and a runtime histogram.

    :raises ValueError:
        If run count, reference, tolerance, experiment
        name or relaxation results are invalid.

    :raises TypeError:
        If the run count or experiment name has an
        invalid type.

    :raises FileExistsError:
        If a named experiment already exists.

    :note:
        Reaching the iteration limit does not imply
        convergence.

        The seed formula matches benchmark_ml_bh(),
        allowing paired comparisons between standard
        and ML-assisted basin hopping.

        Estimated runtime per success includes runtime
        spent on unsuccessful optimisation trajectories.
    """

    # ========================================================
    # VALIDATION
    # ========================================================

    _validate_run_count(n_runs)
    _validate_tolerance(tolerance)

    # Validate optional experiment name.
    if experiment_name is not None:

        if not isinstance(experiment_name, str):
            raise TypeError(
                "experiment_name must be a string or None"
            )

        if not experiment_name or not all(
            char.isalnum() or char in "_-"
            for char in experiment_name
        ):
            raise ValueError(
                "experiment_name must contain only letters, "
                "numbers, underscores or hyphens"
            )

    # Resolve reference energy.
    reference = _resolve_target_energy(
        problem_config,
        target_energy,
    )

    n_atoms = problem_config.n_atoms
    potential_type = problem_config.potential_function_type

    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    experiment_id = experiment_name if experiment_name is not None else uuid4().hex
    relative_path = Path("basin_hopping") / potential_type / "benchmarks" / f"{potential_type}{n_atoms}" / experiment_id
    data_dir = Path("basin_hopping_data") / relative_path
    plots_dir = Path("plots") / relative_path

    if data_dir.exists() or plots_dir.exists():
        raise FileExistsError(f"Benchmark experiment already exists: {experiment_id}")
    data_dir.mkdir(parents=True, exist_ok=False)
    plots_dir.mkdir(parents=True, exist_ok=False)

    metadata = _experiment_metadata(problem_config, bh_config, reference, tolerance)
    metadata.update({
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "n_runs": int(n_runs),
        "seed_policy": "n_atoms * 100000 + i",
        "until_global_minimum": True,
    })
    _write_metadata(data_dir / "metadata.json", metadata)

    records = []

    # ========================================================
    # EXPERIMENT CONFIGURATION
    # ========================================================

    print("\n" + "=" * 60)
    print("STANDARD BASIN-HOPPING BENCHMARK")
    print("=" * 60)

    print("Experiment:", experiment_id)
    print("Target cluster:", f"{potential_type}{n_atoms}")
    print("Number of runs:", n_runs)
    print("Beta:", bh_config.beta)
    print("Delta:", bh_config.delta)
    print("Maximum iterations:", bh_config.max_iter)
    print("Reference energy:", reference)
    print("Tolerance:", tolerance)
    print("Restart patience:", bh_config.restart_patience)
    print("Restart improvement threshold:", RESTART_MIN_IMPROVEMENT)

    print("=" * 60 + "\n")

    # ========================================================
    # BENCHMARK LOOP
    # ========================================================

    for i in range(n_runs):

        # Generate deterministic, cluster-specific seeds.
        # Independent of the total number of benchmark runs.
        seed = n_atoms * 100_000 + i

        np.random.seed(seed)

        # Generate the initial random cluster.
        initial_coords = random_cluster(
            problem_config=problem_config,
            density=0.5,
            min_separation=0.8,
            seed=seed,
        )

        # Execute standard basin hopping.
        (
            _,
            best_energy,
            n_iter,
            n_accepted,
            total_time,
        ) = bh_rec_std_clusters(
            input_coords=initial_coords,
            problem_config=problem_config,
            bh_config=bh_config,
            tolerance=tolerance,
            target_energy=reference,
        )

        # Determine whether the reference was reached.
        target_reached = (
            best_energy <= reference + tolerance
        )

        # Record individual trajectory results.
        records.append({
            "experiment_name": experiment_name,
            "potential": potential_type,
            "n_atoms": n_atoms,
            "n_runs": n_runs,
            "run_id": i,
            "seed": seed,
            "best_energy": best_energy,
            "iterations": n_iter,
            "accepted_iterations": n_accepted,
            "time_seconds": total_time,
            "target_reached": target_reached,
            "target_energy": reference,
            "max_iter": bh_config.max_iter,
            "beta": bh_config.beta,
            "delta": bh_config.delta,
            "tolerance": tolerance,
            "density": 0.5,
            "min_separation": 0.8,
            "restart_patience": int(bh_config.restart_patience),
            "restart_min_improvement": RESTART_MIN_IMPROVEMENT,
        })

        # Checkpoint completed trajectories.
        df = pd.DataFrame(records)

        df.to_csv(
            data_dir / "trajectories.csv",
            index=False,
        )

        # Report trajectory results.
        status = "Success" if target_reached else "Failed"

        print(
            f"{potential_type}{n_atoms} | "
            f"Standard BH | "
            f"Run {i + 1}/{n_runs} | "
            f"Time: {total_time:.4f}s | "
            f"Iterations: {n_iter} | "
            f"Best energy: {best_energy:.8f} | "
            f"{status}",
            flush=True,
        )

    # ========================================================
    # AGGREGATE BENCHMARK STATISTICS
    # ========================================================

    successful_runs = df[df["target_reached"]]

    unsuccessful_runs = df[~df["target_reached"]]

    n_success = len(successful_runs)
    n_failed = len(unsuccessful_runs)

    success_rate = n_success / n_runs

    total_runtime = df["time_seconds"].sum()

    total_iterations = df["iterations"].sum()

    total_accepted = df["accepted_iterations"].sum()

    # Estimated computational cost per successful run.
    if n_success > 0:

        estimated_runtime_per_success = (
            total_runtime / n_success
        )

        estimated_iterations_per_success = (
            total_iterations / n_success
        )

    else:

        estimated_runtime_per_success = np.inf

        estimated_iterations_per_success = np.inf

    # Runtime statistics.
    mean_time = df["time_seconds"].mean()

    median_time = df["time_seconds"].median()

    std_time = df["time_seconds"].std()

    # Aggregate acceptance rate.
    acceptance_rate = (
        total_accepted / total_iterations
        if total_iterations > 0
        else np.nan
    )

    pd.DataFrame([{
        "experiment_id": experiment_id,
        "n_runs": n_runs,
        "n_success": n_success,
        "n_failed": n_failed,
        "success_rate": success_rate,
        "total_runtime": total_runtime,
        "mean_runtime": mean_time,
        "median_runtime": median_time,
        "std_runtime": std_time,
        "total_iterations": total_iterations,
        "mean_iterations": df["iterations"].mean(),
        "median_iterations": df["iterations"].median(),
        "total_accepted": total_accepted,
        "acceptance_rate": acceptance_rate,
        "best_energy": df["best_energy"].min(),
        "mean_best_energy": df["best_energy"].mean(),
        "estimated_runtime_per_success": estimated_runtime_per_success,
        "estimated_iterations_per_success": estimated_iterations_per_success,
    }]).to_csv(data_dir / "summary.csv", index=False)

    # ========================================================
    # REPORT BENCHMARK RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print("Experiment:", experiment_id)

    print(f"Successful runs: {n_success}/{n_runs}")
    print(f"Failed runs: {n_failed}/{n_runs}")
    print(f"Success rate: {success_rate:.2%}")

    print(f"Mean runtime: {mean_time:.4f}s")
    print(f"Median runtime: {median_time:.4f}s")
    print(f"Runtime standard deviation: {std_time:.4f}s")
    print(f"Total runtime: {total_runtime:.4f}s")

    print(
        f"Mean iterations: "
        f"{df['iterations'].mean():.2f}"
    )

    print(
        f"Median iterations: "
        f"{df['iterations'].median():.2f}"
    )

    print(f"Total iterations: {total_iterations}")
    print(f"Acceptance rate: {acceptance_rate:.2%}")

    print(
        f"Best energy: "
        f"{df['best_energy'].min():.8f}"
    )

    print(
        f"Mean best energy: "
        f"{df['best_energy'].mean():.8f}"
    )

    print(
        f"Estimated runtime per success: "
        f"{estimated_runtime_per_success:.4f}s"
    )

    print(
        f"Estimated iterations per success: "
        f"{estimated_iterations_per_success:.2f}"
    )

    # ========================================================
    # RUNTIME DISTRIBUTION
    # ========================================================

    # Use common histogram bins for both groups.
    bins = np.histogram_bin_edges(
        df["time_seconds"],
        bins="auto",
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        [
            successful_runs["time_seconds"].to_numpy(),
            unsuccessful_runs["time_seconds"].to_numpy(),
        ],
        bins=bins,
        stacked=True,
        color=["steelblue", "salmon"],
        edgecolor="white",
        label=[
            "Successful runs",
            "Unsuccessful runs",
        ],
    )

    ax.axvline(
        mean_time,
        color="darkred",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean runtime: {mean_time:.2f}s",
    )

    ax.axvline(
        median_time,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Median runtime: {median_time:.2f}s",
    )

    ax.set_title(
        f"{potential_type}{n_atoms} — "
        f"Standard BH Runtime Distribution\n"
        f"Success rate: {success_rate:.1%}"
    )

    ax.set_xlabel("Total runtime (seconds)")
    ax.set_ylabel("Number of runs")

    ax.legend(frameon=False)

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        plots_dir / "runtime_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)

    print(
        "Trajectory results:",
        data_dir / "trajectories.csv",
    )

    print(
        "Runtime histogram:",
        plots_dir / "runtime_distribution.png",
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return df

def _databank_root(problem_config: ProblemConfig) -> Path:
    """Return the absolute databank path for the configured potential."""

    potential_type = problem_config.potential_function_type

    if potential_type not in ("LJ", "OP"):
        raise ValueError("Unsupported potential type")

    repo_root = Path(__file__).resolve().parents[4]

    return (
        repo_root
        / "basin_hopping_data"
        / "xgboost_basin_hopping"
        / potential_type
        / "databank"
    )

def _databank_potential_parameters(
    problem_config: ProblemConfig,
) -> str:
    """Return a consistent representation of the physical parameters."""

    return json.dumps(
        [
            float(value)
            for value in problem_config.potential.potential_parameters
        ],
        separators=(",", ":"),
        allow_nan=False,
    )

def _standard_databank_run_id(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    initial_seed: int,
    trajectory_seed: int,
) -> str:
    """Construct a deterministic identifier for a seeded BH trajectory."""

    identity = [
        problem_config.potential_function_type,
        [
            float(value)
            for value in problem_config.potential.potential_parameters
        ],
        int(problem_config.n_atoms),
        float(bh_config.beta),
        float(bh_config.delta),
        int(bh_config.restart_patience),
        RESTART_MIN_IMPROVEMENT,
        int(initial_seed),
        int(trajectory_seed),
    ]

    encoded = json.dumps(
        identity,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return f"standard_{sha256(encoded).hexdigest()}"

def _save_xgb_databank_run(
    observations: list[dict],
    problem_config: ProblemConfig,
    run_id: str,
    *,
    bh_config: BHConfig,
    run_completed: bool,
    target_energy: float | None,
    tolerance: float,
    initial_seed: int | None = None,
    trajectory_seed: int | None = None,
) -> Path | None:
    """
    Save a labelled BH trajectory with its physical and
    algorithmic provenance.

    Completed trajectories are eligible for training.
    Interrupted trajectories are preserved separately
    within the same cluster-specific directory.
    """

    if not observations:
        return None

    potential_type = problem_config.potential_function_type
    n_atoms = problem_config.n_atoms

    feature_names = production_feature_names(problem_config)

    columns = [
        *feature_names,
        *DATABANK_METADATA_COLUMNS,
    ]

    expected = set(columns)

    # Validate observation-level schema.
    for observation in observations:

        missing = expected - set(observation)
        extra = set(observation) - expected

        if missing or extra:
            raise ValueError(
                f"Incompatible databank observation: "
                f"missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )

    df = pd.DataFrame(observations, columns=columns)

    # Validate feature values and labels.
    if not np.isfinite(
        df[feature_names].to_numpy(dtype=float)
    ).all():
        raise ValueError("Databank features must be finite")

    if not df["success"].isin([0, 1]).all():
        raise ValueError("Databank success labels must be binary")

    if not df["run_id"].eq(run_id).all():
        raise ValueError("Inconsistent run IDs")

    if not df["n_atoms"].eq(n_atoms).all():
        raise ValueError("Inconsistent cluster sizes")

    # Require consecutive iteration numbers.
    if not np.array_equal(
        df["iteration"].to_numpy(),
        np.arange(1, len(df) + 1),
    ):
        raise ValueError("Invalid trajectory iteration sequence")

    if len(df) > bh_config.max_iter:
        raise ValueError("Trajectory exceeds iteration budget")

    if (
        run_completed
        and target_energy is None
        and len(df) != bh_config.max_iter
    ):
        raise ValueError("Incomplete fixed-length trajectory")

    # Attach trajectory-level provenance.
    run_metadata = {
        "potential": potential_type,
        "potential_parameters": (
            _databank_potential_parameters(problem_config)
        ),
        "max_iter": int(bh_config.max_iter),
        "restart_patience": int(bh_config.restart_patience),
        "run_completed": bool(run_completed),
        "target_energy": target_energy,
        "tolerance": (
            tolerance if target_energy is not None else None
        ),
        "initial_seed": initial_seed,
        "trajectory_seed": trajectory_seed,
    }

    for column in DATABANK_RUN_METADATA_COLUMNS:
        df[column] = run_metadata[column]

    # Construct the cluster-specific output directory.
    output_dir = (
        _databank_root(problem_config)
        / f"{potential_type}{n_atoms}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Interrupted runs are excluded from run_*.csv discovery.
    prefix = "run_" if run_completed else "interrupted_run_"

    file_path = output_dir / f"{prefix}{run_id}.csv"

    if file_path.exists():
        raise FileExistsError(
            f"Trajectory already exists: {file_path}"
        )

    # Use a unique temporary filename for concurrent jobs.
    temporary_path = (
        output_dir / f".{uuid4().hex}.tmp"
    )

    try:
        df.to_csv(temporary_path, index=False)

        # Publish atomically without overwriting existing files.
        file_path.hardlink_to(temporary_path)

    finally:
        temporary_path.unlink(missing_ok=True)

    return file_path

def _save_standard_bh_databank_run(
    observations: list[dict],
    problem_config: ProblemConfig,
    run_id: str,
    *,
    bh_config: BHConfig,
    initial_seed: int,
    trajectory_seed: int,
    target_energy: float | None,
    tolerance: float,
) -> Path | None:
    """
    Convert standard BH observations into the shared
    production databank schema without recalculating features.
    """

    if not observations:
        return None

    feature_names = production_feature_names(problem_config)
    databank_observations = []

    for observation in observations:

        databank_observation = {
            feature: observation[feature]
            for feature in feature_names
        }

        energy_after = observation[
            "energy_after_optimization"
        ]

        delta_energy = observation["delta_energy"]

        databank_observation.update({
            "n_atoms": problem_config.n_atoms,
            "run_id": run_id,
            "iteration": observation["iteration"],
            "energy_before": energy_after - delta_energy,
            "energy_after_optimization": energy_after,
            "delta_energy": delta_energy,
            "success": observation["success"],
            "accepted": observation["accepted"],
            "predicted_probability": np.nan,
            "best_energy_before": observation["best_energy_before"],
            "selection_strategy": "standard_bh",
            "n_pert_candidates": 1,
            "beta": bh_config.beta,
            "delta": bh_config.delta,
        })

        databank_observations.append(databank_observation)

    return _save_xgb_databank_run(
        observations=databank_observations,
        problem_config=problem_config,
        run_id=run_id,
        bh_config=bh_config,
        run_completed=True,
        target_energy=target_energy,
        tolerance=tolerance,
        initial_seed=initial_seed,
        trajectory_seed=trajectory_seed,
    )

def generate_data(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    output_dir: str | Path | None = None,
    *,
    until_global_minimum: bool = False,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
    master_seed: int | None = None,
) -> None:
    """
    Generate and persist independent labelled standard BH trajectories.

    By default, each trajectory evaluates exactly bh_config.max_iter
    perturbations, even if a known minimum is reached.

    Observations are stored directly in the corresponding potential's
    XGBoost databank. Experiment metadata and trajectory summaries
    are stored separately.

    Independent initial-cluster and trajectory seeds are derived from
    a master seed using NumPy SeedSequence. Seeds are separated by
    potential type, cluster size and trajectory index.

    :param problem_config: ProblemConfig
        Physical configuration of the atomic cluster.

    :param bh_config: BHConfig
        Basin-hopping parameters.

    :param n_bh_runs: int
        Number of independent trajectories.

    :param output_dir: str, Path or None
        Optional base directory for generation experiment outputs.
        The databank location is unaffected.

    :param until_global_minimum: bool
        False (default) runs exactly bh_config.max_iter iterations.
        True explicitly enables convergence-based data generation.

    :param target_energy: float or None
        Explicit reference energy for convergence mode.

    :param tolerance: float
        Positive reference-energy tolerance in convergence mode.

    :param master_seed: int or None
        Non-negative integer controlling experiment reproducibility.
        If None, a fresh seed is generated from system entropy.
        The resolved master seed and individual trajectory seeds
        are recorded in the experiment outputs.

    :returns: None
    """

    _validate_run_count(n_bh_runs)

    if problem_config.n_atoms < 2:
        raise ValueError(
            "At least two atoms are required for data generation"
        )

    # Validate the optional master seed.
    if master_seed is not None:

        if isinstance(master_seed, (bool, np.bool_)) or not isinstance(
            master_seed, (int, np.integer)
        ):
            raise TypeError("master_seed must be an integer or None")

        if master_seed < 0:
            raise ValueError("master_seed must be non-negative")

        master_seed = int(master_seed)

    # Resolve the stopping criterion.
    _, reference = _data_stopping_criterion(
        problem_config,
        bh_config,
        until_global_minimum,
        target_energy,
        tolerance,
    )

    n_atoms = problem_config.n_atoms
    potential_type = problem_config.potential_function_type
    feature_names = production_feature_names(problem_config)

    # Generate or resolve the experiment-level seed.
    master_seed = int(
        np.random.SeedSequence(master_seed).entropy
    )

    # Separate random streams for different physical potentials.
    potential_code = {"LJ": 0, "OP": 1}[potential_type]

    experiment_id = uuid4().hex

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    if output_dir is None:
        output_dir = (
            Path("basin_hopping_data")
            / "xgboost_basin_hopping"
            / potential_type
            / "data_generation"
            / f"{potential_type}{n_atoms}"
        )

    experiment_dir = Path(output_dir) / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=False)

    # ========================================================
    # EXPERIMENT METADATA
    # ========================================================

    metadata = _experiment_metadata(
        problem_config,
        bh_config,
        reference,
        tolerance,
    )

    metadata.update({
        "experiment_id": experiment_id,
        "n_runs": int(n_bh_runs),
        "until_global_minimum": bool(until_global_minimum),
        "feature_names": feature_names,
        "master_seed": master_seed,
        "numpy_version": np.__version__,
        "initial_cluster_seed_policy": (
            "SeedSequence child 0"
        ),
        "trajectory_rng_policy": (
            "SeedSequence child 1; NumPy global MT19937"
        ),
        "seed_spawn_key": [
            potential_code,
            int(n_atoms),
            "run_index",
        ],
        "observation_storage": "databank",
    })

    _write_metadata(
        experiment_dir / "metadata.json",
        metadata,
    )

    print("Master seed:", master_seed)

    summary_records = []
    total_observations = 0

    # ========================================================
    # DATA-GENERATION LOOP
    # ========================================================

    for i in range(n_bh_runs):

        # Derive a reproducible random stream for this trajectory.
        run_sequence = np.random.SeedSequence(
            master_seed,
            spawn_key=(
                potential_code,
                int(n_atoms),
                i,
            ),
        )

        initial_sequence, trajectory_sequence = (
            run_sequence.spawn(2)
        )

        initial_seed = int(
            initial_sequence.generate_state(1)[0]
        )

        trajectory_seed = int(
            trajectory_sequence.generate_state(1)[0]
        )
        run_id = _standard_databank_run_id(
            problem_config=problem_config,
            bh_config=bh_config,
            initial_seed=initial_seed,
            trajectory_seed=trajectory_seed,
        )

        existing_path = (
            _databank_root(problem_config)
            / f"{potential_type}{n_atoms}"
            / f"run_{run_id}.csv"
        )

        if existing_path.exists():
            raise FileExistsError(
                f"Seeded trajectory already exists: {existing_path}"
            )
        # Preserve the caller's global NumPy random state.
        previous_rng_state = np.random.get_state()

        try:

            # Seed perturbations, Metropolis draws and restarts.
            np.random.seed(trajectory_seed)

            initial_coords = random_cluster(
                problem_config=problem_config,
                density=0.5,
                min_separation=0.8,
                seed=initial_seed,
            )

            (
                _,
                best_energy,
                n_iter,
                n_accepted,
                observations,
            ) = bh_data_creation(
                input_coords=initial_coords,
                run_id=i,
                problem_config=problem_config,
                bh_config=bh_config,
                until_global_minimum=until_global_minimum,
                target_energy=reference,
                tolerance=tolerance,
                feature_names=feature_names,
            )

        finally:

            # Restore the original global random state.
            np.random.set_state(previous_rng_state)

        # Verify fixed-length trajectory completeness.
        if not until_global_minimum and (
            n_iter != bh_config.max_iter
            or len(observations) != n_iter
        ):
            raise RuntimeError(
                "Incomplete fixed-length data-generation trajectory"
            )

        # ====================================================
        # SAVE DATABANK OBSERVATIONS
        # ====================================================

        databank_run_id = None
        databank_path = None

        if observations:

            databank_run_id = run_id

            databank_path = _save_standard_bh_databank_run(
                observations=observations,
                problem_config=problem_config,
                run_id=databank_run_id,
                bh_config=bh_config,
                initial_seed=initial_seed,
                trajectory_seed=trajectory_seed,
                target_energy=reference,
                tolerance=tolerance,
            )

        n_observations = len(observations)
        total_observations += n_observations

        # Determine trajectory status.
        target_reached = (
            None if reference is None
            else best_energy <= reference + tolerance
        )

        status = (
            "Completed" if reference is None
            else ("Success" if target_reached else "Failed")
        )

        # ====================================================
        # RECORD TRAJECTORY SUMMARY
        # ====================================================

        summary_records.append({
            "run_id": i,
            "initial_seed": initial_seed,
            "trajectory_seed": trajectory_seed,
            "databank_run_id": databank_run_id,
            "databank_path": (
                str(databank_path)
                if databank_path is not None
                else None
            ),
            "n_observations": n_observations,
            "best_energy": best_energy,
            "iterations": n_iter,
            "accepted_iterations": n_accepted,
            "target_reached": target_reached,
            "target_energy": reference,
            "max_iter": bh_config.max_iter,
            "beta": bh_config.beta,
            "delta": bh_config.delta,
            "tolerance": tolerance,
            "restart_patience": int(
                bh_config.restart_patience
            ),
            "restart_min_improvement": (
                RESTART_MIN_IMPROVEMENT
            ),
        })

        # Checkpoint after each completed trajectory.
        pd.DataFrame(summary_records).to_csv(
            experiment_dir / "summary.csv",
            index=False,
        )

        print(
            f"Run {i + 1}/{n_bh_runs} | "
            f"Best energy: {best_energy:.8f} | "
            f"Accepted: {n_accepted}/{n_iter} | "
            f"{status}",
            flush=True,
        )

        # Release observations from the completed trajectory.
        del observations

    # ========================================================
    # GENERATION SUMMARY
    # ========================================================

    if total_observations == 0:
        print("Warning: no perturbations recorded.")

    if until_global_minimum:

        n_success = sum(
            bool(record["target_reached"])
            for record in summary_records
        )

        print(f"Successful runs: {n_success}/{n_bh_runs}")
        print(f"Success rate: {n_success / n_bh_runs:.2%}")

    print("Total observations:", total_observations)
    print("Generation summary:", experiment_dir / "summary.csv")
    print(
        "Databank:",
        _databank_root(problem_config)
        / f"{potential_type}{n_atoms}",
    )


    