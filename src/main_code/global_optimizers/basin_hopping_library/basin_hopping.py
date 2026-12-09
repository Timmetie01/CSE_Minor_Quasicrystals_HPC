"""Standard basin-hopping optimisation, training-data generation and benchmarks.

ProblemConfig defines the cluster, pair potential, derivative, characteristic
length, coordination-shell cutoffs and local optimiser. BHConfig defines beta,
delta and the fixed iteration budget. Random cluster generation, single-atom
perturbations, feature extraction and LJ reference energies are shared with
feature_extraction.py. All paths are relative to the repository root (working
directory). Standard BH does not use a trained model or model-specific feature
subsets; its supervised training datasets retain all canonical FEATURE_NAMES.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.main_code import potentials_calculations as pot
from .config import BHConfig, ProblemConfig

from .feature_extraction import (
    FEATURE_NAMES,
    LJ_GLOBAL_MINIMA,
    FEATURE_NAMES_XGB_LJ,
    create_observation,
    random_cluster,
    random_perturbation,
)


# Column order shared by all training datasets, including empty datasets.
OBSERVATION_COLUMNS = [
    *FEATURE_NAMES,
    "energy_after_optimization",
    "delta_energy",
    "success",
    "best_energy_before",
    "iteration",
    "run_id",
    "accepted",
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
    coords = _validate_coordinates(input_coords, problem_config)
    if perturbation_type != "random":
        raise ValueError("Unsupported perturbation type")
    if not isinstance(timed, (bool, np.bool_)):
        raise TypeError("timed must be a boolean")

    beta = bh_config.beta
    delta = bh_config.delta
    max_iter = bh_config.max_iter

    time_to_best = None
    total_time = None
    if timed:
        start_time = perf_counter()

    coords, energy = _relax_and_evaluate(coords, problem_config)
    best_coords = coords.copy()
    best_energy = energy
    if timed:
        time_to_best = perf_counter() - start_time

    n_iter = 0
    n_accepted = 0
    while n_iter < max_iter:
        n_iter += 1
        pert_coords = random_perturbation(coords, delta, problem_config)
        new_coords, new_energy = _relax_and_evaluate(pert_coords, problem_config)
        delta_energy = new_energy - energy

        # Accept downhill moves; sample uphill moves using the Metropolis rule.
        accepted = delta_energy < 0.0 or np.random.rand() < np.exp(-beta * delta_energy)
        if accepted:
            n_accepted += 1
            coords = new_coords
            energy = new_energy
            if energy < best_energy:
                best_coords = coords.copy()
                best_energy = energy
                if timed:
                    time_to_best = perf_counter() - start_time

    if timed:
        total_time = perf_counter() - start_time
    return best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time

def bh_data_creation(
    input_coords: np.ndarray,
    run_id: int,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    perturbation_type: str = "random",
    *,
    until_global_minimum: bool = True,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
) -> tuple[np.ndarray, float, int, int, list[dict]]:
    """Perform standard BH while recording every attempted perturbation.

    All 20 pre-relaxation features and seven outcome fields are recorded by
    create_observation(), regardless of acceptance. The relaxed candidate is
    obtained from a copy of the perturbation to preserve its pre-relaxation
    coordinates for feature extraction. Success remains an improvement over
    the current basin energy by more than the default labelling epsilon (1e-5),
    not necessarily an improvement over the best energy found.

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
        True (default) terminates when the reference energy is reached or
        beaten within tolerance, or when bh_config.max_iter is exhausted.
        False performs exactly bh_config.max_iter iterations.
    :param target_energy: float or None
        Explicit reference energy for convergence mode. If None, the standard LJ
        reference table is used for LJ. OP requires a matching explicit reference.
    :param tolerance: float
        Positive energy tolerance (default 1e-5); distinct from the observation
        labelling threshold. Used only in convergence mode.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, observations).
        observations contains one dict per attempted move, possibly zero if
        the initial relaxed cluster already satisfies the reference criterion.
    :raises ValueError: If coordinates, stopping settings, relaxation or
        perturbation type are invalid, or the reference is unavailable.
    :raises TypeError: If the stopping flag or optimiser interface is invalid.
    :note: Both stopping modes are bounded by bh_config.max_iter.
        Reaching the iteration limit does not imply that the reference
        energy has been reached. No feature subsets are applied here.
    """
    coords = _validate_coordinates(input_coords, problem_config, min_atoms=2)

    if perturbation_type != "random":
        raise ValueError("Unsupported perturbation type")

    max_iter, reference = _data_stopping_criterion(
        problem_config, bh_config, until_global_minimum, target_energy, tolerance
    )

    beta = bh_config.beta
    delta = bh_config.delta
    observations = []

    coords, energy = _relax_and_evaluate(coords, problem_config)
    best_coords = coords.copy()
    best_energy = energy
    n_iter = 0
    n_accepted = 0

    while n_iter < max_iter and (
        reference is None or best_energy > reference + tolerance
    ):
        n_iter += 1
        pert_coords = random_perturbation(coords, delta, problem_config)
        new_coords, new_energy = _relax_and_evaluate(pert_coords.copy(), problem_config)
        delta_energy = new_energy - energy
        accepted = delta_energy < 0.0 or np.random.rand() < np.exp(-beta * delta_energy)

        # Record both accepted and rejected moves before updating current state.
        observation = create_observation(
            coords=coords,
            pert_coords=pert_coords,
            new_coords=new_coords,
            best_energy_before=best_energy,
            iteration=n_iter,
            run_id=run_id,
            accepted=accepted,
            problem_config=problem_config,
        )
        observations.append(observation)

        if accepted:
            n_accepted += 1
            coords = new_coords
            energy = new_energy

            if energy < best_energy:
                best_coords = coords.copy()
                best_energy = energy

    return best_coords, best_energy, n_iter, n_accepted, observations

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
    coords = _validate_coordinates(input_coords, problem_config)
    _validate_tolerance(tolerance)
    reference = _resolve_target_energy(problem_config, target_energy)
    beta = bh_config.beta
    delta = bh_config.delta

    start_time = perf_counter()
    coords, energy = _relax_and_evaluate(coords, problem_config)
    best_coords = coords.copy()
    best_energy = energy
    n_iter = 0
    n_accepted = 0

    while (
        best_energy > reference + tolerance
        and n_iter < bh_config.max_iter
    ):
        n_iter += 1
        pert_coords = random_perturbation(coords, delta, problem_config)
        new_coords, new_energy = _relax_and_evaluate(pert_coords, problem_config)
        delta_energy = new_energy - energy
        accepted = delta_energy < 0.0 or np.random.rand() < np.exp(-beta * delta_energy)
        if accepted:
            n_accepted += 1
            coords = new_coords
            energy = new_energy
            if energy < best_energy:
                best_coords = coords.copy()
                best_energy = energy

    total_time = perf_counter() - start_time
    return best_coords, best_energy, n_iter, n_accepted, total_time

def find_optimal_bh_parameters(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    beta_values: list[float],
    delta_values: list[float],
    k: int = 40,
    *,
    tolerance: float = 1e-5,
    target_energy: float | None = None,
) -> tuple[float | None, float | None, pd.DataFrame]:
    """Find the best combination of beta and delta using grid search.

    Each parameter combination is evaluated using k independent BH runs
    with identical initial configurations and random seeds across
    combinations.

    Parameter combinations are ranked by decreasing success rate,
    increasing estimated runtime per success and increasing median
    best energy.

    :param problem_config: ProblemConfig
        Physical configuration, potential and local optimiser.
    :param bh_config: BHConfig
        Base BH configuration supplying the maximum iteration budget.
        Beta and delta are replaced for each parameter combination.
    :param beta_values: list of float
        Candidate inverse temperatures.
    :param delta_values: list of float
        Candidate perturbation magnitudes.
    :param k: int
        Number of independent runs per parameter combination.
    :param tolerance: float
        Positive energy tolerance for reaching the reference energy.
    :param target_energy: float or None
        Explicit reference energy. If None, the standard LJ reference
        table is used for LJ. OP requires an explicit reference.
    :returns: tuple
        (best_beta, best_delta, results), where results is a DataFrame
        containing the performance statistics for every combination.
        Both selected parameters are None if no run reaches the reference.
    :raises ValueError: If candidate lists are empty, parameters are
        invalid, k is not positive, or the reference is unavailable.
    :raises TypeError: If parameter types are invalid.
    """
    _validate_run_count(k)

    if len(beta_values) == 0 or len(delta_values) == 0:
        raise ValueError("Beta and delta candidate lists must not be empty")

    _validate_tolerance(tolerance)

    reference = _resolve_target_energy(
        problem_config, target_energy
    )

    # Construct and validate all candidate configurations.
    trial_configs = [
        replace(bh_config, beta=beta, delta=delta)
        for beta in beta_values
        for delta in delta_values
    ]

    # Use the same initial configurations for every combination.
    seeds = [42 + i for i in range(k)]

    initial_clusters = [
        random_cluster(
            problem_config=problem_config,
            seed=seed
        )
        for seed in seeds
    ]

    results = []

    for trial_config in trial_configs:

        runtimes = []
        iterations = []
        best_energies = []
        successful_runtimes = []
        successful_iterations = []

        total_accepted = 0

        for seed, initial_coords in zip(seeds, initial_clusters):

            # Reset the random seed for comparable experiments.
            np.random.seed(seed)

            (
                _,
                best_energy,
                n_iter,
                n_accepted,
                runtime
            ) = bh_rec_std_clusters(
                input_coords=initial_coords.copy(),
                problem_config=problem_config,
                bh_config=trial_config,
                tolerance=tolerance,
                target_energy=reference
            )

            runtimes.append(runtime)
            iterations.append(n_iter)
            best_energies.append(best_energy)

            total_accepted += n_accepted

            if best_energy <= reference + tolerance:
                successful_runtimes.append(runtime)
                successful_iterations.append(n_iter)

        n_success = len(successful_runtimes)
        success_rate = n_success / k

        if n_success > 0:
            estimated_runtime_per_success = sum(runtimes) / n_success
            median_success_time = np.median(successful_runtimes)
            median_success_iterations = np.median(successful_iterations)
        else:
            estimated_runtime_per_success = np.inf
            median_success_time = np.nan
            median_success_iterations = np.nan

        total_iterations = sum(iterations)

        if total_iterations > 0:
            acceptance_rate = total_accepted / total_iterations
        else:
            acceptance_rate = np.nan

        results.append({
            "beta": trial_config.beta,
            "delta": trial_config.delta,
            "n_runs": k,
            "max_iter": trial_config.max_iter,
            "target_energy": reference,
            "n_success": n_success,
            "success_rate": success_rate,
            "estimated_runtime_per_success": estimated_runtime_per_success,
            "median_success_time": median_success_time,
            "median_success_iterations": median_success_iterations,
            "median_best_energy": np.median(best_energies),
            "acceptance_rate": acceptance_rate,
            "mean_runtime": np.mean(runtimes),
        })

        print(
            f"Beta: {trial_config.beta:6.2f} | "
            f"Delta: {trial_config.delta:6.2f} | "
            f"Successes: {n_success}/{k} | "
            f"ERT: {estimated_runtime_per_success:.4f} s | "
            f"Median energy: {np.median(best_energies):.8f}"
        )

    results = pd.DataFrame(results)

    # Rank combinations by reliability, efficiency and energy.
    results = results.sort_values(
        by=[
            "success_rate",
            "estimated_runtime_per_success",
            "median_best_energy"
        ],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    # Do not select optimal parameters if every run failed.
    if results.iloc[0]["n_success"] == 0:
        return None, None, results

    best_beta = float(results.iloc[0]["beta"])
    best_delta = float(results.iloc[0]["delta"])

    return best_beta, best_delta, results

def find_optimal_delta(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    k: int = 40,
    *,
    delta_values: list[float] | None = None,
    tolerance: float = 1e-5,
    target_energy: float | None = None,
) -> float | None:
    """Find the optimal perturbation magnitude for a fixed beta.

    Uses find_optimal_bh_parameters() to evaluate candidate delta values
    while keeping beta constant. Candidates are ranked by decreasing
    success rate, increasing estimated runtime per success and
    increasing median best energy.

    :param problem_config: ProblemConfig
        Physical configuration, potential and local optimiser.
    :param bh_config: BHConfig
        Supplies the fixed beta and maximum iteration budget.
    :param k: int
        Number of independent runs per candidate delta.
    :param delta_values: list of float or None
        Candidate perturbation magnitudes. If None, potential-specific
        default candidate values are used.
    :param tolerance: float
        Positive energy tolerance for reaching the reference energy.
    :param target_energy: float or None
        Explicit reference energy. If None, the standard LJ reference
        table is used for LJ. OP requires an explicit reference.
    :returns: float or None
        Best-performing delta, or None if no run reaches the reference.
    :raises ValueError: If candidate values, stopping settings or the
        reference energy are invalid.
    :raises TypeError: If parameter types are invalid.
    """
    if delta_values is None:
        if problem_config.potential_function_type == "LJ":
            delta_values = [1.6, 1.7, 1.8, 1.9, 2.0, 2.1]

        elif problem_config.potential_function_type == "OP":
            delta_values = [0.5, 1.0, 1.5, 2.0, 2.5]

        else:
            raise ValueError("Unsupported potential type")

    _, best_delta, _ = find_optimal_bh_parameters(
        problem_config=problem_config,
        bh_config=bh_config,
        beta_values=[bh_config.beta],
        delta_values=delta_values,
        k=k,
        tolerance=tolerance,
        target_energy=target_energy,
    )

    return best_delta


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

        If None, the original filename convention
        and overwrite behaviour are preserved.

    :returns: pd.DataFrame
        Individual trajectory results, including seeds,
        optimisation outcomes, runtime and configuration
        parameters.

        Saves the trajectory CSV and runtime histogram.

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

    data_dir = (
        Path("basin_hopping_data")
        / potential_type
        / "basin_hopping"
        / "run_times_for_global_min"
    )

    plots_dir = (
        Path("plots")
        / potential_type
        / "basin_hopping"
        / "run_times"
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the original filename convention.
    file_name = f"{n_atoms}atoms_{n_runs}runs"

    # Append the experiment name when supplied.
    if experiment_name is not None:

        file_name += f"_{experiment_name}"

        # Prevent accidental overwriting of named experiments.
        if (
            (data_dir / f"{file_name}.csv").exists()
            or (plots_dir / f"{file_name}.png").exists()
        ):
            raise FileExistsError(
                f"Benchmark experiment already exists: "
                f"{file_name}"
            )

    records = []

    # ========================================================
    # EXPERIMENT CONFIGURATION
    # ========================================================

    print("\n" + "=" * 60)
    print("STANDARD BASIN-HOPPING BENCHMARK")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Target cluster:", f"{potential_type}{n_atoms}")
    print("Number of runs:", n_runs)
    print("Beta:", bh_config.beta)
    print("Delta:", bh_config.delta)
    print("Maximum iterations:", bh_config.max_iter)
    print("Reference energy:", reference)
    print("Tolerance:", tolerance)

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
        })

        # Checkpoint completed trajectories.
        df = pd.DataFrame(records)

        df.to_csv(
            data_dir / f"{file_name}.csv",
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

    # ========================================================
    # REPORT BENCHMARK RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print("Experiment:", experiment_name)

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
        plots_dir / f"{file_name}.png",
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
        data_dir / f"{file_name}.csv",
    )

    print(
        "Runtime histogram:",
        plots_dir / f"{file_name}.png",
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return df


def _save_xgb_databank_run(
    observations: list[dict],
    problem_config: ProblemConfig,
    run_id: str,
) -> Path | None:
    """
    Save the labelled observations generated during one
    five-feature XGBoost-assisted basin-hopping trajectory.

    Each trajectory is stored in a separate CSV file within
    its corresponding cluster-size directory.

    Observations include both accepted and rejected
    perturbations that have undergone local optimisation.

    :param observations: list[dict]
        Recorded features, realised outcomes and metadata
        for each evaluated perturbation.
    :param problem_config: ProblemConfig
        Physical configuration supplying the potential type
        and number of atoms in the cluster.
    :param run_id: str
        Unique identifier of the optimisation trajectory.
    :returns: Path or None
        Path to the saved CSV file, or None if no
        observations were generated.
    :raises ValueError:
        If the potential type or observation metadata
        is inconsistent.
    :raises FileExistsError:
        If a trajectory with the same run ID already exists.
    :raises OSError:
        If the directory or CSV file cannot be written.
    """

    # No perturbations were evaluated.
    if not observations:
        return None

    potential_type = problem_config.potential_function_type
    n_atoms = problem_config.n_atoms

    # Generalised training currently supports LJ only.
    if potential_type != "LJ":
        raise ValueError(
            "XGBoost databank currently supports LJ only"
        )

    # Convert the recorded observations to a DataFrame.
    df = pd.DataFrame(observations)

    # Verify that all observations belong to the same run.
    if not df["run_id"].eq(run_id).all():
        raise ValueError("Inconsistent run IDs")

    if not df["n_atoms"].eq(n_atoms).all():
        raise ValueError("Inconsistent cluster sizes")

    if df["iteration"].duplicated().any():
        raise ValueError("Duplicate iteration numbers")

    # Construct the cluster-specific databank directory.
    output_dir = (
        Path("basin_hopping_data")
        / potential_type
        / "ml_assisted_bh"
        / "XG_Boost"
        / "Generalised"
        / "5_features"
        / "Databank"
        / f"{potential_type}{n_atoms}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Construct a unique trajectory filename.
    file_path = output_dir / f"run_{run_id}.csv"

    if file_path.exists():
        raise FileExistsError(
            f"Trajectory already exists: {file_path}"
        )

    # Write to a temporary file before publishing the CSV.
    temporary_path = file_path.with_suffix(".tmp")

    try:
        df.to_csv(temporary_path, index=False)

        temporary_path.replace(file_path)

    finally:
        temporary_path.unlink(missing_ok=True)

    return file_path

def _save_standard_bh_databank_run(
    observations: list[dict],
    problem_config: ProblemConfig,
    run_id: str,
    beta: float = np.nan,
    delta: float = np.nan,
) -> Path | None:
    """
    Convert standard basin-hopping observations into the
    five-feature XGBoost databank format and save them.

    Retain the selected features and realised outcomes
    without performing additional feature calculations
    or potential energy evaluations.

    :param observations: list[dict]
        Standard BH observations from one trajectory,
        containing all canonical features and outcomes.
    :param problem_config: ProblemConfig
        Physical configuration of the cluster.
    :param run_id: str
        Unique identifier assigned to the databank trajectory.
    :param beta: float
        Inverse temperature used during the trajectory.
        NaN if unknown.
    :param delta: float
        Maximum perturbation magnitude used during the
        trajectory. NaN if unknown.
    :returns: Path or None
        Path to the saved CSV, or None if no observations
        were generated.
    :raises ValueError:
        If the potential or feature configuration is invalid.
    :raises KeyError:
        If required observation fields are missing.
    :raises OSError:
        If the trajectory cannot be saved.
    """

    if not observations:
        return None

    if problem_config.potential_function_type != "LJ":
        raise ValueError(
            "The XGBoost databank currently supports LJ only"
        )

    feature_names = FEATURE_NAMES_XGB_LJ

    if len(feature_names) != 5:
        raise ValueError(
            "The XGBoost baseline must contain five features"
        )

    databank_observations = []

    for observation in observations:

        # Retain only the five selected features.
        databank_observation = {
            feature: observation[feature]
            for feature in feature_names
        }

        # Extract the recorded energies.
        energy_after = observation[
            "energy_after_optimization"
        ]

        delta_energy = observation["delta_energy"]

        # Construct the common databank observation.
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
            "best_energy_before": observation[
                "best_energy_before"
            ],
            "selection_strategy": "standard_bh",
            "n_pert_candidates": 1,
            "beta": beta,
            "delta": delta,
        })

        databank_observations.append(
            databank_observation
        )

    return _save_xgb_databank_run(
        observations=databank_observations,
        problem_config=problem_config,
        run_id=run_id,
    )

def generate_data(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    output_dir: str | Path | None = None,
    *,
    until_global_minimum: bool = True,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
) -> None:
    """Generate and save supervised learning observations from standard BH runs.

    Generate independent initial clusters with the original seeds i*11.
    Perturbations and Metropolis draws use NumPy's global random state,
    which can be seeded by the caller.

    Each trajectory receives a unique run_id. Store all canonical features,
    outcomes and metadata in a shared dataset for RF and XGBoost.
    Model-specific feature selection happens during training.

    A separate summary CSV records the outcome of each trajectory,
    including whether the reference energy was reached, if applicable.

    :param problem_config: ProblemConfig
        Physical problem, local optimiser and feature extraction settings.
        At least two atoms are required.
    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration budget per trajectory.
    :param n_bh_runs: int
        Positive number of independent trajectories to record.
    :param output_dir: str, Path or None
        Optional directory override. None selects
        basin_hopping_data/{potential}/ml_assisted_bh/training_datasets/.
    :param until_global_minimum: bool
        True terminates when the reference energy is reached or beaten
        within tolerance, or when bh_config.max_iter is exhausted.
        False runs exactly bh_config.max_iter iterations per trajectory.
    :param target_energy: float or None
        Explicit reference energy for convergence mode, required for OP.
        Not used in fixed-length mode; leave as None in that mode.
    :param tolerance: float
        Positive reference-energy tolerance (default 1e-5).
    :returns: None
        Writes ml_bh_{n_atoms}atoms_{n_bh_runs}runs_{iter_label}_iter.csv
        and a corresponding _summary.csv.
        iter_label is "glob_max" for convergence mode or
        str(bh_config.max_iter) for fixed-length mode.
        The training CSV retains all 20 feature and 7 outcome columns.
    :raises ValueError: If cluster size, run count or stopping settings are invalid.
    :raises TypeError: If run count or stopping flag has an invalid type.
    :note: Observations from both successful and unsuccessful runs are retained.
        Observations are accumulated in memory and saved after all runs finish.
        Existing files with identical filenames are overwritten.
    :note: Each completed LJ trajectory is also saved to
        the five-feature XGBoost databank using a unique
        trajectory identifier.
    """
    _validate_run_count(n_bh_runs)

    if problem_config.n_atoms < 2:
        raise ValueError("At least two atoms are required for data generation")

    _, reference = _data_stopping_criterion(
        problem_config,
        bh_config,
        until_global_minimum,
        target_energy,
        tolerance,
    )

    n_atoms = problem_config.n_atoms
    potential_type = problem_config.potential_function_type

    if output_dir is None:
        output_dir = (
            Path("basin_hopping_data") / potential_type
            / "ml_assisted_bh" / "training_datasets"
        )
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    obs_list = []
    summary_records = []

    for i in range(n_bh_runs):
        initial_coords = random_cluster(
            problem_config=problem_config,
            density=0.5,
            min_separation=0.8,
            seed=i * 10 + i,
        )

        _, best_energy, n_iter, n_accepted, observations = bh_data_creation(
            input_coords=initial_coords,
            run_id=i,
            problem_config=problem_config,
            bh_config=bh_config,
            until_global_minimum=until_global_minimum,
            target_energy=reference,
            tolerance=tolerance,
        )

        obs_list.extend(observations)

        # Also save the trajectory to the five-feature XGBoost databank.
        if potential_type == "LJ" and observations:

            databank_run_id = f"standard_{uuid4().hex}"

            _save_standard_bh_databank_run(
                observations=observations,
                problem_config=problem_config,
                run_id=databank_run_id,
                beta=bh_config.beta,
                delta=bh_config.delta,
            )

        if reference is not None:
            target_reached = best_energy <= reference + tolerance
            status = "Success" if target_reached else "Failed"
        else:
            target_reached = None
            status = "Completed"

        summary_records.append({
            "run_id": i,
            "best_energy": best_energy,
            "iterations": n_iter,
            "accepted_iterations": n_accepted,
            "target_reached": target_reached,
            "target_energy": reference,
            "max_iter": bh_config.max_iter,
            "beta": bh_config.beta,
            "delta": bh_config.delta,
            "tolerance": tolerance,
        })

        print(
            f"Run {i+1}/{n_bh_runs} | "
            f"Best energy: {best_energy:.8f} | "
            f"Accepted: {n_accepted}/{n_iter} | "
            f"{status}"
        )

    iter_label = (
        "glob_max" if until_global_minimum
        else str(bh_config.max_iter)
    )

    file_name = (
        f"ml_bh_{n_atoms}atoms_{n_bh_runs}runs_{iter_label}_iter"
    )

    # Save the original supervised learning dataset.
    df = pd.DataFrame(obs_list, columns=OBSERVATION_COLUMNS)
    df.to_csv(output_dir / f"{file_name}.csv", index=False)

    # Save the outcome of each trajectory separately.
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(
        output_dir / f"{file_name}_summary.csv",
        index=False,
    )

    if df.empty:
        print(
            "Warning: no perturbations recorded; "
            "dataset contains column headers only."
        )

    if until_global_minimum:
        n_success = int(summary_df["target_reached"].sum())
        print(f"Successful runs: {n_success}/{n_bh_runs}")
        print(f"Success rate: {n_success / n_bh_runs:.2%}")

    print(f"Total observations: {len(df)}")
    print("Files added to " + str(output_dir))

def training_iteration_budget(n_atoms: int) -> int:
    """
    Estimate the fixed iteration budget per BH trajectory
    for training data generation.

    Based on an ordinary power-law fit to the median
    convergence iterations of LJ10-LJ29, using 30 independent
    standard BH trajectories per cluster size.

    :param n_atoms: int
        Number of atoms in the cluster.
    :returns: int
        Estimated iteration budget per trajectory.
    :raises ValueError:
        If the number of atoms is smaller than two.
    """

    if n_atoms < 2:
        raise ValueError("At least two atoms are required")

    return int(np.ceil(0.000355581793 * n_atoms**3.886166068))








