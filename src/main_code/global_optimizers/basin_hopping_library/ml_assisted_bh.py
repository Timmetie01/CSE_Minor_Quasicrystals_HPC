"""XGBoost-assisted basin hopping, classifier training and model analysis.

Production observations use the configured potential's ordered feature schema. Fitted
models may use other named feature subsets for research, without recording
incompatible observations in the production databank. All output paths
are relative to the repository root.
"""

import json
from numbers import Real
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from .config import ProblemConfig, BHConfig, MLConfig
from .basin_hopping import (
    _validate_coordinates,
    _relax_and_evaluate,
    _resolve_target_energy,
    _validate_tolerance,
    _validate_run_count,
    _save_xgb_databank_run,
    _databank_root,
    _StagnationTracker,
    _restart_cluster,
    _experiment_metadata,
    _write_metadata,
    _databank_potential_parameters,
    DATABANK_RUN_METADATA_COLUMNS,
    RESTART_MIN_IMPROVEMENT,
    DATABANK_METADATA_COLUMNS,
)
from .feature_extraction import (
    FEATURE_NAMES,
    production_feature_names,
    calculate_features,
    random_cluster,
    random_perturbation,
)


def _validate_feature_names(feature_names: list[str]) -> None:
    """Require a non-empty, unique subset of the available features."""
    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("Feature names must be non-empty and unique")
    if not set(feature_names).issubset(FEATURE_NAMES):
        raise ValueError("Unknown model feature name")

def _set_model_provenance(
    model: XGBClassifier,
    problem_config: ProblemConfig,
    training_details: dict,
) -> None:
    """Store training provenance within the fitted XGBoost model."""

    provenance = {
        "potential": problem_config.potential_function_type,
        "potential_parameters": [
            float(value)
            for value in problem_config.potential.potential_parameters
        ],
        "feature_names": list(model.feature_names_in_),
        "training": training_details,
    }

    model.get_booster().set_attr(
        bh_provenance=json.dumps(
            provenance,
            allow_nan=False,
        )
    )


def _get_model_provenance(
    model: XGBClassifier,
) -> dict | None:
    """Retrieve the provenance of a fitted XGBoost model."""

    raw_provenance = model.get_booster().attr(
        "bh_provenance"
    )

    if raw_provenance is None:
        return None

    provenance = json.loads(raw_provenance)

    if not isinstance(provenance, dict):
        raise ValueError("Invalid model provenance")

    return provenance


def _require_verified_model_provenance(
    model: XGBClassifier,
) -> bool:
    """Require verified training provenance for databank recording."""

    provenance = _get_model_provenance(model)

    if (
        provenance is None
        or provenance.get("training", {}).get("verified") is not True
    ):
        raise ValueError(
            "Production databank recording requires verified "
            "model provenance. Set record_databank=False "
            "for research models."
        )

    return True

def _model_feature_names(
    model: XGBClassifier,
    problem_config: ProblemConfig,
) -> list[str]:
    """
    Return and validate the ordered features of a fitted
    binary XGBoost classifier.

    Where training provenance is available, also verify
    compatibility with the configured physical potential.
    """

    if not isinstance(model, XGBClassifier):
        raise TypeError("Model must be an XGBoost classifier")

    production_feature_names(problem_config)

    names = getattr(model, "feature_names_in_", None)

    if names is None:
        raise ValueError(
            "Train XGBoost on a named DataFrame "
            "to establish feature order"
        )

    feature_names = list(names)

    _check_model_features(model, feature_names)

    provenance = _get_model_provenance(model)

    if provenance is not None:

        if provenance["potential"] != (
            problem_config.potential_function_type
        ):
            raise ValueError(
                "Model was trained for a different potential type"
            )

        expected_parameters = [
            float(value)
            for value in problem_config.potential.potential_parameters
        ]

        if provenance["potential_parameters"] != expected_parameters:
            raise ValueError(
                "Model was trained using different "
                "physical potential parameters"
            )

        if provenance["feature_names"] != feature_names:
            raise ValueError(
                "Model features do not match training provenance"
            )

    return feature_names

def _check_model_features(model: XGBClassifier, feature_names: list[str]) -> None:
    """Verify binary labels and exact feature names/order on a fitted model."""
    if not isinstance(model, XGBClassifier):
        raise TypeError("Model must be an XGBoost classifier")
    _validate_feature_names(feature_names)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Model must be trained on classes 0 and 1")
    names = getattr(model, "feature_names_in_", None)
    if names is None or list(names) != feature_names:
        raise ValueError("Selected features do not match model training names/order")
    if model.n_features_in_ != len(feature_names):
        raise ValueError("Selected feature count does not match the trained model")


def _model_output_dirs(problem_config: ProblemConfig) -> tuple[Path, Path]:
    """Return the algorithm-first data and plot roots for this potential."""
    relative_path = Path("xgboost_basin_hopping") / problem_config.potential_function_type
    return Path("basin_hopping_data") / relative_path, Path("plots") / relative_path


def _validate_half_life(half_life: float) -> None:
    """Require a positive real half-life; infinity gives equal cluster weights."""
    if isinstance(half_life, (bool, np.bool_)) or not isinstance(half_life, Real):
        raise TypeError("half_life must be a real number")
    if np.isnan(half_life) or half_life <= 0:
        raise ValueError("half_life must be positive")


def _validate_experiment_name(experiment_name: str) -> None:
    """Require a non-empty, path-safe experiment name."""
    if not isinstance(experiment_name, str):
        raise TypeError("experiment_name must be a string")
    if not experiment_name or not all(c.isalnum() or c in "_-" for c in experiment_name):
        raise ValueError("experiment_name must contain only letters, numbers, underscores or hyphens")

def _run_ml_bh(
    input_coords: np.ndarray,
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    ml_config: MLConfig,
    timed: bool,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
) -> tuple[np.ndarray, float, int, int, float | None, float | None]:
    """
    Execute XGBoost-assisted basin hopping using one of three
    candidate-selection strategies.

    Selection strategies:

    Probabilistic:
        Generate a fresh candidate pool every iteration and
        select proportionally to predicted success probabilities.

    Hybrid:
        Select probabilistically from a fresh candidate pool.
        After rejection, greedily select the highest-scoring
        remaining candidate.

    Greedy:
        Always select the highest-scoring remaining candidate.

    Hybrid and greedy strategies retain the candidate pool
    after rejection and regenerate it after acceptance or
    pool exhaustion.

    Restart patience measures progress against the best energy of the
    current search episode, not the global best. Each random restart
    resets the episode best to the newly relaxed cluster energy while
    retaining the global best coordinates and energy.

    For models using the configured potential's ordered production
    schema, record every locally optimised perturbation and its
    realised outcome.

    Save observations to the databank at the end of the run,
    including completed observations following an interruption.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates.
    :param model: XGBClassifier
        Fitted binary perturbation success classifier.
    :param problem_config: ProblemConfig
        Physical configuration and local optimiser.
    :param bh_config: BHConfig
        Inverse temperature, perturbation magnitude, maximum
        iteration budget and restart patience.
    :param ml_config: MLConfig
        Number of candidates generated per new pool,
        selection strategy and databank recording configuration.
    :param timed: bool
        Whether to record optimisation timings.
        Timings exclude the final databank CSV write.
    :param target_energy: float or None
        Reference energy for convergence-based stopping.
        If None, execute exactly max_iter iterations.
    :param tolerance: float
        Energy tolerance for convergence.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted,
        time_to_best, total_time).
    :raises ValueError:
        If coordinates, model features, predictions,
        relaxation results or selection settings are invalid.
    :raises TypeError:
        If timed is not boolean or the model is unsupported.
    :raises OSError:
        If the databank observations cannot be saved.
    """

    # ========================================================
    # SELECTION STRATEGY
    # ========================================================

    selection_strategy = ml_config.selection_strategy

    probabilistic = selection_strategy == "probabilistic"
    hybrid = selection_strategy == "hybrid"
    greedy = selection_strategy == "greedy"

    # ========================================================
    # VALIDATION AND CONFIGURATION
    # ========================================================

    coords = _validate_coordinates(
        input_coords,
        problem_config,
        min_atoms=2,
    )

    if not isinstance(timed, (bool, np.bool_)):
        raise TypeError("timed must be a boolean")

    if target_energy is not None:
        _validate_tolerance(tolerance)

    feature_names = _model_feature_names(
        model,
        problem_config,
    )

    beta = bh_config.beta
    delta = bh_config.delta
    max_iter = bh_config.max_iter

    n_pert_candidates = ml_config.n_pert_candidates

    # ========================================================
    # DATABANK CONFIGURATION
    # ========================================================

    record_observations = (
        ml_config.record_databank
        and feature_names == production_feature_names(problem_config)
        and _require_verified_model_provenance(model)
    )

    run_id = uuid4().hex if record_observations else None

    observations = []

    # Classification label threshold.
    label_epsilon = 1e-5

    # ========================================================
    # INITIAL LOCAL OPTIMISATION
    # ========================================================

    time_to_best = None
    total_time = None

    if timed:
        start_time = perf_counter()

    coords, energy = _relax_and_evaluate(
        coords,
        problem_config,
    )

    best_coords = coords.copy()
    best_energy = energy
    # The first search episode starts at the initial relaxed minimum.
    episode_best_energy = energy

    if timed:
        time_to_best = perf_counter() - start_time

    n_iter = 0
    n_accepted = 0

    # Track meaningful improvements within the current search episode.
    stagnation = _StagnationTracker(
        episode_best_energy,
        bh_config.restart_patience,
    )

    # Persistent candidate pools.
    candidates = []
    candidate_features = []
    probabilities = np.empty(0, dtype=float)

    # ========================================================
    # BASIN-HOPPING LOOP
    # ========================================================

    run_completed = False

    try:

        while n_iter < max_iter and (
            target_energy is None
            or best_energy > target_energy + tolerance
        ):

            n_iter += 1

            # Generate a fresh pool if required.
            fresh_pool = probabilistic or not candidates

            if fresh_pool:

                candidates = []
                candidate_features = []

                for _ in range(n_pert_candidates):

                    candidate = random_perturbation(
                        coords,
                        delta,
                        problem_config,
                    )

                    features = calculate_features(
                        coords=coords,
                        pert_coords=candidate,
                        problem_config=problem_config,
                        feature_names=feature_names,
                    )

                    candidates.append(candidate)
                    candidate_features.append(features)

                X_candidates = pd.DataFrame(
                    candidate_features,
                    columns=feature_names,
                )

                predictions = np.asarray(
                    model.predict_proba(X_candidates)
                )

                if predictions.shape != (n_pert_candidates, 2):
                    raise ValueError(
                        "Model must return two class "
                        "probabilities per candidate"
                    )

                probabilities = predictions[:, 1]

                if (
                    probabilities.shape != (n_pert_candidates,)
                    or not np.all(np.isfinite(probabilities))
                    or np.any(
                        (probabilities < 0)
                        | (probabilities > 1)
                    )
                ):
                    raise ValueError(
                        "Model must return finite success "
                        "probabilities between 0 and 1"
                    )

            # ================================================
            # CANDIDATE SELECTION
            # ================================================

            if probabilistic or (hybrid and fresh_pool):

                if probabilities.sum() > 0:

                    selection_probabilities = (
                        probabilities / probabilities.sum()
                    )

                else:

                    selection_probabilities = (
                        np.ones(len(candidates))
                        / len(candidates)
                    )

                selected_idx = np.random.choice(
                    len(candidates),
                    p=selection_probabilities,
                )

            else:

                selected_idx = int(np.argmax(probabilities))

            # Retrieve the selected coordinates, features
            # and predicted success probability.
            pert_coords = candidates[selected_idx]
            selected_features = candidate_features[selected_idx]
            predicted_probability = probabilities[selected_idx]

            # Remove the tested candidate from all persistent
            # pools, maintaining alignment.
            if hybrid or greedy:

                candidates.pop(selected_idx)
                candidate_features.pop(selected_idx)

                probabilities = np.delete(
                    probabilities,
                    selected_idx,
                )

            # ================================================
            # LOCAL OPTIMISATION
            # ================================================

            new_coords, new_energy = _relax_and_evaluate(
                pert_coords,
                problem_config,
            )

            delta_energy = new_energy - energy

            # ================================================
            # METROPOLIS ACCEPTANCE
            # ================================================

            accepted = (
                delta_energy < 0.0
                or np.random.rand() < np.exp(-beta * delta_energy)
            )

            # ================================================
            # RECORD REALISED OUTCOME
            # ================================================

            if record_observations:

                observation = dict(
                    zip(feature_names, selected_features)
                )

                observation.update({
                    "n_atoms": problem_config.n_atoms,
                    "run_id": run_id,
                    "iteration": n_iter,
                    "energy_before": energy,
                    "energy_after_optimization": new_energy,
                    "delta_energy": delta_energy,
                    "success": int(delta_energy < -label_epsilon),
                    "accepted": bool(accepted),
                    "predicted_probability": float(
                        predicted_probability
                    ),
                    "best_energy_before": best_energy,
                    "selection_strategy": selection_strategy,
                    "n_pert_candidates": n_pert_candidates,
                    "beta": beta,
                    "delta": delta,
                })

                observations.append(observation)

            # ================================================
            # UPDATE CURRENT CONFIGURATION
            # ================================================

            if accepted:

                n_accepted += 1

                coords = new_coords
                energy = new_energy

                # Uphill moves never erase progress within the episode.
                episode_best_energy = min(episode_best_energy, energy)

                # Invalidate the remaining candidate pools.
                if hybrid or greedy:

                    candidates.clear()
                    candidate_features.clear()
                    probabilities = np.empty(0, dtype=float)

                # Update the best-known configuration.
                if energy < best_energy:

                    best_coords = coords.copy()
                    best_energy = energy

                    if timed:
                        time_to_best = perf_counter() - start_time

            # ================================================
            # RANDOM RESTART
            # ================================================

            if (
                n_iter < max_iter
                and (
                    target_energy is None
                    or best_energy > target_energy + tolerance
                )
                and stagnation.restart_due(n_iter, episode_best_energy)
            ):

                # Generate and relax a fresh random cluster.
                coords, energy = _restart_cluster(
                    problem_config
                )

                # Preserve the best-known configuration.
                if energy < best_energy:

                    best_coords = coords.copy()
                    best_energy = energy

                    if timed:
                        time_to_best = perf_counter() - start_time

                # All previous candidates are now invalid.
                candidates.clear()
                candidate_features.clear()
                probabilities = np.empty(0, dtype=float)

                # Start a new episode independently of the global record.
                episode_best_energy = energy
                stagnation.reset(n_iter, episode_best_energy)

        # Only reached if the optimisation terminates normally.
        run_completed = True

    finally:

        # Record optimisation runtime before writing to disk.
        if timed:
            total_time = perf_counter() - start_time

        # Preserve all completed observations, including
        # those collected before an interruption.
        if record_observations and observations:

            _save_xgb_databank_run(
                observations=observations,
                problem_config=problem_config,
                run_id=run_id,
                bh_config=bh_config,
                run_completed=run_completed,
                target_energy=target_energy,
                tolerance=tolerance,
            )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return (
        best_coords,
        best_energy,
        n_iter,
        n_accepted,
        time_to_best,
        total_time,
    )

def ml_basin_hopping_opt(
    input_coords: np.ndarray,
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    ml_config: MLConfig,
    timed: bool = False,
) -> tuple[np.ndarray, float, int, int, float | None, float | None]:
    """Perform a fixed number of XGBoost-assisted BH iterations.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates. The original array is not modified.
    :param model: XGBClassifier
        Trained binary classifier predicting successful moves.
    :param problem_config: ProblemConfig
        Cluster size, potential, derivative, cutoffs and local optimiser.
    :param bh_config: BHConfig
        Inverse temperature, perturbation magnitude and exact iteration count.
    :param ml_config: MLConfig
        Number of perturbation candidates per iteration.
    :param timed: bool
        Record wall-clock timings, including initial local relaxation.
        Default False returns None for both times.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, time_to_best,
        total_time). Energies use the configured potential; times are seconds.
    :raises ValueError: If coordinates, features or model outputs are invalid.
    :raises TypeError: If timed or model type is invalid.
    :note: Does not stop early at a known minimum. Eligible runs are recorded if enabled.
    """
    return _run_ml_bh(input_coords, model, problem_config, bh_config, ml_config, timed)


def ml_bh_rec_std_clusters(
    input_coords: np.ndarray,
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    ml_config: MLConfig,
    tolerance: float = 1e-5,
    *,
    target_energy: float | None = None,
) -> tuple[np.ndarray, float, int, int, float]:
    """Run XGBoost-assisted BH until the reference energy is reached or beaten
    within tolerance, or until the maximum iteration budget is exhausted.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates, copied before optimisation.
    :param model: XGBClassifier
        Trained binary success classifier.
    :param problem_config: ProblemConfig
        Physical problem and local optimiser.
    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration budget.
    :param ml_config: MLConfig
        Number of perturbation candidates per iteration.
    :param tolerance: float
        Positive energy tolerance for reaching the reference (default 1e-5).
    :param target_energy: float or None
        Explicit reference energy; required for OP or LJ sizes absent from
        LJ_GLOBAL_MINIMA. Otherwise the LJ table is used.
    :returns: tuple
        (best_coords, best_energy, n_iter, n_accepted, total_time).
        Total runtime in seconds includes initial relaxation and ML work.
        n_iter can be zero if the initial relaxation already satisfies
        the reference criterion.
    :raises ValueError: If the reference, tolerance, coordinates or features
        are invalid or the reference is unavailable.
    :note: Reaching the iteration limit does not imply convergence.
        Reaching a supplied reference energy is not proof of global
        optimality unless that energy is the true global minimum.
    """
    reference = _resolve_target_energy(problem_config, target_energy)

    best_coords, best_energy, n_iter, n_accepted, _, total_time = _run_ml_bh(
        input_coords, model, problem_config, bh_config, ml_config, True,
        target_energy=reference, tolerance=tolerance,
    )

    return best_coords, best_energy, n_iter, n_accepted, total_time


def benchmark_ml_bh(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    ml_config: MLConfig,
    model,
    n_runs: int = 40,
    *,
    tolerance: float = 1e-5,
    target_energy: float | None = None,
    density: float = 0.5,
    min_separation: float = 0.8,
    experiment_name: str = "benchmark",
    half_life: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Benchmark independent XGBoost-assisted basin-hopping runs
    under a fixed experimental configuration.

    Each run terminates when the reference energy is reached
    or beaten within tolerance, or when bh_config.max_iter
    is exhausted.

    Databank recording must be disabled to prevent changes
    to the training data during controlled experiments.

    Individual trajectory results are checkpointed after
    each run. Aggregate performance statistics and a runtime
    histogram are saved upon completion.

    Each experiment receives a unique identifier to prevent
    previous benchmark results from being overwritten.

    Random seeds are generated internally using the cluster
    size and trajectory index:

        seed = n_atoms * 100_000 + i

    This ensures identical initial configurations across
    experimental configurations, independently of n_runs.

    Timing excludes initial cluster generation, classifier
    training and disk I/O.

    :param problem_config: ProblemConfig
        Physical problem and local optimiser.
    :param bh_config: BHConfig
        Supplies beta, delta and the maximum iteration budget
        per trajectory.
    :param ml_config: MLConfig
        Supplies the number of perturbation candidates,
        training cluster count and candidate selection
        strategy. Databank recording must be disabled.
    :param model: XGBClassifier
        Fitted binary classifier used throughout the
        benchmark.
    :param n_runs: int
        Number of independent optimisation trajectories.
        Must be a positive integer. Default is 40.
    :param tolerance: float
        Positive energy tolerance for reaching the reference
        energy. Default is 1e-5.
    :param target_energy: float or None
        Explicit reference energy for OP or unlisted LJ
        cluster sizes. Otherwise, the LJ reference table
        is used.
    :param density: float
        Dimensionless initial cluster density.
        Default is 0.5.
    :param min_separation: float
        Minimum initial separation relative to the
        characteristic distance. Default is 0.8.
    :param experiment_name: str
        Descriptive experiment name recorded in metadata. May contain letters, numbers,
        underscores and hyphens.
    :param half_life: float or None
        Exponential weighting half-life used when training
        the generalised classifier. Recorded as metadata
        only and does not affect the fitted classifier.

    :returns: tuple[pd.DataFrame, dict]
        Individual trajectory results and aggregate
        benchmark statistics.

        Saves metadata.json, trajectories.csv, summary.csv and a runtime histogram in a unique experiment directory.

    :raises TypeError:
        If parameter types or the classifier are invalid.
    :raises ValueError:
        If configuration parameters, reference energy,
        model features or experiment name are invalid.

    :note:
        Reaching the iteration limit does not imply
        convergence.

        Estimated runtime per success includes the runtime
        of both successful and unsuccessful trajectories.

        Training-related metadata describe the supplied
        configuration and are not independently verified
        against the fitted classifier.
    """

    # ========================================================
    # VALIDATION
    # ========================================================

    _validate_run_count(n_runs)
    _validate_tolerance(tolerance)

    if problem_config.n_atoms < 2:
        raise ValueError(
            "At least two atoms are required for XGBoost-assisted BH"
        )

    # Prevent databank accumulation during benchmarking.
    if ml_config.record_databank:
        raise ValueError(
            "Set record_databank=False before benchmarking"
        )

    _validate_experiment_name(experiment_name)
    if half_life is not None:
        _validate_half_life(half_life)

    feature_names = _model_feature_names(model, problem_config)
    model_name = "XGBoost"

    # Resolve reference energy.
    reference = _resolve_target_energy(
        problem_config,
        target_energy,
    )

    # ========================================================
    # EXPERIMENT CONFIGURATION
    # ========================================================

    n_atoms = problem_config.n_atoms

    potential_function_type = (
        problem_config.potential_function_type
    )

    n_pert_candidates = ml_config.n_pert_candidates

    selection_strategy = ml_config.selection_strategy

    experiment_id = uuid4().hex
    model_params = model.get_params()

    # Retain flat CSV metadata for downstream analysis; JSON stores the
    # actual ordered feature list and physical potential parameters.
    metadata = _experiment_metadata(problem_config, bh_config, reference, tolerance)
    metadata.update({
        "algorithm": "xgboost_basin_hopping",
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "classifier": model_name,
        "n_runs": int(n_runs),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "n_pert_candidates": int(n_pert_candidates),
        "n_training_clusters": int(ml_config.n_training_clusters),
        "selection_strategy": selection_strategy,
        "record_databank": bool(ml_config.record_databank),
        "half_life": (
            None if half_life is None else
            "inf" if np.isposinf(half_life) else float(half_life)
        ),
        "n_estimators": model_params.get("n_estimators"),
        "max_depth": model_params.get("max_depth"),
        "learning_rate": model_params.get("learning_rate"),
        "min_child_weight": model_params.get("min_child_weight"),
        "model_parameters": repr(model_params),
        "density": float(density),
        "min_separation": float(min_separation),
    })
    # Convert NumPy scalar hyperparameters to native JSON scalars.
    metadata = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in metadata.items()
    }

    data_base, plots_base = _model_output_dirs(problem_config)
    cluster_label = f"{potential_function_type}{n_atoms}"
    relative_dir = Path("benchmarks") / cluster_label / experiment_id
    data_dir = data_base / relative_dir
    plots_dir = plots_base / relative_dir
    data_dir.mkdir(parents=True, exist_ok=False)
    plots_dir.mkdir(parents=True, exist_ok=False)
    _write_metadata(data_dir / "metadata.json", metadata)

    # Keep feature names and potential parameters as readable CSV fields.
    metadata = {
        **metadata,
        "feature_names": repr(metadata["feature_names"]),
        "potential_parameters": repr(metadata["potential_parameters"]),
    }

    records = []

    # ========================================================
    # BENCHMARK CONFIGURATION SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("XGBOOST-ASSISTED BASIN-HOPPING BENCHMARK")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Experiment ID:", experiment_id)
    print("Classifier:", model_name)
    print("Target cluster:", f"{potential_function_type}{n_atoms}")
    print("Number of runs:", n_runs)
    print("Number of features:", len(feature_names))
    print("Perturbation candidates:", n_pert_candidates)
    print("Training cluster limit:", ml_config.n_training_clusters)
    print("Selection strategy:", selection_strategy)
    print("Weighting half-life:", half_life)
    print("Databank recording:", ml_config.record_databank)
    print("Beta:", bh_config.beta)
    print("Delta:", bh_config.delta)
    print("Maximum iterations:", bh_config.max_iter)
    print("Reference energy:", reference)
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

        # Generate the initial cluster.
        initial_coords = random_cluster(
            problem_config=problem_config,
            density=density,
            min_separation=min_separation,
            seed=seed,
        )

        # Execute XGBoost-assisted basin hopping.
        (
            _,
            best_energy,
            n_iter,
            n_accepted,
            total_time,
        ) = ml_bh_rec_std_clusters(
            input_coords=initial_coords,
            model=model,
            problem_config=problem_config,
            bh_config=bh_config,
            ml_config=ml_config,
            tolerance=tolerance,
            target_energy=reference,
        )

        # Determine whether the reference was reached.
        target_reached = (
            best_energy <= reference + tolerance
        )

        # Record individual trajectory results.
        records.append({
            **metadata,
            "run_id": i,
            "seed": seed,
            "best_energy": best_energy,
            "iterations": n_iter,
            "accepted_iterations": n_accepted,
            "time_seconds": total_time,
            "target_reached": target_reached,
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
            f"{potential_function_type}{n_atoms} | "
            f"{model_name} | "
            f"{selection_strategy} | "
            f"k={n_pert_candidates} | "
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

    # Estimated runtime per successful optimisation.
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

    # Aggregate acceptance rate across all perturbations.
    acceptance_rate = (
        total_accepted / total_iterations
        if total_iterations > 0
        else np.nan
    )

    # ========================================================
    # BENCHMARK SUMMARY
    # ========================================================

    summary = {
        **metadata,
        "n_success": n_success,
        "n_failed": n_failed,
        "success_rate": success_rate,

        # Computational efficiency.
        "estimated_runtime_per_success": (
            estimated_runtime_per_success
        ),
        "estimated_iterations_per_success": (
            estimated_iterations_per_success
        ),

        # Runtime statistics.
        "mean_runtime": mean_time,
        "median_runtime": median_time,
        "std_runtime": std_time,
        "total_runtime": total_runtime,

        # Iteration statistics.
        "mean_iterations": df["iterations"].mean(),
        "median_iterations": df["iterations"].median(),
        "total_iterations": total_iterations,

        # Energy statistics.
        "mean_best_energy": df["best_energy"].mean(),
        "median_best_energy": df["best_energy"].median(),
        "std_best_energy": df["best_energy"].std(),
        "best_energy": df["best_energy"].min(),

        # Acceptance statistics.
        "total_accepted_iterations": total_accepted,
        "acceptance_rate": acceptance_rate,
    }

    # Save aggregate benchmark statistics.
    pd.DataFrame([summary]).to_csv(
        data_dir / "summary.csv",
        index=False,
    )

    # ========================================================
    # REPORT BENCHMARK RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print("Experiment:", experiment_name)
    print("Experiment ID:", experiment_id)
    print("Selection strategy:", selection_strategy)
    print("Weighting half-life:", half_life)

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
        f"{potential_function_type}{n_atoms} — "
        f"{model_name}-Assisted BH\n"
        f"Strategy: {selection_strategy} | "
        f"k={n_pert_candidates} | "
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
        "Benchmark summary:",
        data_dir / "summary.csv",
    )

    print(
        "Runtime histogram:",
        plots_dir / "runtime_distribution.png",
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return df, summary


def _read_databank_run(
    file_path: Path,
    problem_config: ProblemConfig,
    n_atoms: int,
    feature_names: list[str],
) -> pd.DataFrame:
    """Read and validate a completed production trajectory."""

    potential = problem_config.potential_function_type

    expected_dir = (
        _databank_root(problem_config)
        / f"{potential}{n_atoms}"
    )

    if file_path.resolve().parent != expected_dir.resolve():
        raise ValueError(
            f"Trajectory outside expected databank: {file_path}"
        )

    if not file_path.name.startswith("run_"):
        raise ValueError(
            f"Trajectory is not eligible for training: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype={"run_id": str},
    )

    expected_columns = [
        *feature_names,
        *DATABANK_METADATA_COLUMNS,
        *DATABANK_RUN_METADATA_COLUMNS,
    ]

    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Incompatible databank schema: {file_path}"
        )

    if df.empty:
        raise ValueError(
            f"Empty trajectory dataset: {file_path}"
        )

    expected_run_id = file_path.stem.removeprefix("run_")

    if not df["run_id"].eq(expected_run_id).all():
        raise ValueError(
            f"Inconsistent run ID: {file_path}"
        )

    if not df["n_atoms"].eq(n_atoms).all():
        raise ValueError(
            f"Inconsistent cluster size: {file_path}"
        )

    # Validate the physical configuration.
    if not df["potential"].eq(potential).all():
        raise ValueError(
            f"Incompatible potential type: {file_path}"
        )

    expected_parameters = (
        _databank_potential_parameters(problem_config)
    )

    if not df["potential_parameters"].eq(
        expected_parameters
    ).all():
        raise ValueError(
            f"Incompatible physical parameters: {file_path}"
        )

    # Trajectory-level metadata must be constant.
    for column in DATABANK_RUN_METADATA_COLUMNS:

        if df[column].nunique(dropna=False) != 1:
            raise ValueError(
                f"Inconsistent {column}: {file_path}"
            )

    # Interrupted trajectories must never enter training.
    if (
        df["run_completed"].dtype != bool
        or not df["run_completed"].all()
    ):
        raise ValueError(
            f"Incomplete trajectory: {file_path}"
        )

    # Validate trajectory length and iteration sequence.
    if not np.array_equal(
        df["iteration"].to_numpy(),
        np.arange(1, len(df) + 1),
    ):
        raise ValueError(
            f"Invalid iteration sequence: {file_path}"
        )

    max_iter = df["max_iter"].iloc[0]

    _validate_run_count(max_iter)
    _validate_run_count(df["restart_patience"].iloc[0])

    if len(df) > max_iter:
        raise ValueError(
            f"Trajectory exceeds iteration budget: {file_path}"
        )

    if df["target_energy"].isna().all() and len(df) != max_iter:
        raise ValueError(
            f"Incomplete fixed-length trajectory: {file_path}"
        )

    # Validate supervised-learning inputs.
    if not df["success"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid success labels: {file_path}"
        )

    if not np.isfinite(
        df[feature_names].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Non-finite features: {file_path}"
        )

    return df

def _read_generation_experiment(experiment_dir: Path, problem_config: ProblemConfig) -> pd.DataFrame:
    """Load one generation experiment, without duplicating databank storage."""
    metadata = json.loads((experiment_dir / "metadata.json").read_text())
    if (metadata["potential"] != problem_config.potential_function_type
            or metadata["n_atoms"] != problem_config.n_atoms
            or metadata["potential_parameters"] != [
                float(x) for x in problem_config.potential.potential_parameters
            ]):
        raise ValueError(f"Generation experiment does not match physical configuration: {experiment_dir}")
    feature_names = production_feature_names(problem_config)
    if metadata["feature_names"] != feature_names:
        raise ValueError(f"Incompatible generation feature schema: {experiment_dir}")
    summary = pd.read_csv(experiment_dir / "summary.csv", dtype={"databank_run_id": str})
    if len(summary) != metadata["n_runs"] or summary["run_id"].duplicated().any():
        raise ValueError(f"Incomplete generation experiment: {experiment_dir}")
    if metadata["observation_storage"] != "databank":
        raise ValueError("Unsupported observation storage")
    if not metadata["until_global_minimum"] and (
        not summary["iterations"].eq(metadata["max_iter"]).all()
        or not summary["n_observations"].eq(metadata["max_iter"]).all()
    ):
        raise ValueError(f"Incomplete fixed-length trajectories: {experiment_dir}")
    datasets = []
    for row in summary.itertuples(index=False):
        if row.n_observations == 0:
            continue
        path = Path(row.databank_path)
        df = _read_databank_run(path, problem_config, problem_config.n_atoms, feature_names)
        if (len(df) != row.n_observations
                or not df["run_id"].eq(row.databank_run_id).all()):
            raise ValueError(f"Inconsistent databank trajectory: {path}")
        datasets.append(df)
    if not datasets:
        raise ValueError("Generation experiment contains no observations")
    return pd.concat(datasets, ignore_index=True)


def _find_generation_experiment(
    problem_config: ProblemConfig, bh_config: BHConfig,
    n_bh_runs: int, until_global_minimum: bool,
) -> Path:
    """Find a unique complete generation experiment matching the requested settings."""
    data_base, _ = _model_output_dirs(problem_config)
    potential = problem_config.potential_function_type
    root = data_base / "data_generation" / f"{potential}{problem_config.n_atoms}"
    expected = {
        "potential": potential,
        "potential_parameters": [float(x) for x in problem_config.potential.potential_parameters],
        "n_atoms": problem_config.n_atoms,
        "n_runs": n_bh_runs,
        "beta": bh_config.beta,
        "delta": bh_config.delta,
        "max_iter": bh_config.max_iter,
        "restart_patience": bh_config.restart_patience,
        "until_global_minimum": bool(until_global_minimum),
        "feature_names": production_feature_names(problem_config),
    }
    matches = []
    for path in sorted(root.glob("*/metadata.json")):
        metadata = json.loads(path.read_text())
        if all(metadata.get(key) == value for key, value in expected.items()):
            summary_path = path.parent / "summary.csv"
            if summary_path.is_file():
                summary = pd.read_csv(summary_path)
                if len(summary) == n_bh_runs:
                    matches.append(path.parent)
    if not matches:
        raise FileNotFoundError(f"No matching complete generation experiment under {root}")
    if len(matches) != 1:
        raise ValueError("Multiple matching generation experiments; supply data_file_path explicitly")
    return matches[0]


def _load_training_data(
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    data_file_path: str | Path | None,
    until_global_minimum: bool,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    dict,
]:
    """
    Read an explicit CSV or generation experiment and
    split observations by trajectory.

    Return the training and testing datasets together
    with training-data provenance.
    """

    if not isinstance(model, XGBClassifier):
        raise TypeError("Model must be an XGBoost classifier")

    feature_names = production_feature_names(problem_config)

    _validate_feature_names(feature_names)
    _validate_run_count(n_bh_runs)

    if not isinstance(until_global_minimum, (bool, np.bool_)):
        raise TypeError(
            "until_global_minimum must be a boolean"
        )

    # Resolve the source dataset.
    path = (
        _find_generation_experiment(
            problem_config,
            bh_config,
            n_bh_runs,
            until_global_minimum,
        )
        if data_file_path is None
        else Path(data_file_path)
    )

    # Generation experiments undergo physical and
    # trajectory-level provenance validation.
    verified_source = path.is_dir()

    if verified_source:
        df = _read_generation_experiment(
            path,
            problem_config,
        )
    else:
        df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            "Training dataset contains no observations"
        )

    required = [
        *feature_names,
        "run_id",
        "iteration",
        "success",
    ]

    if not set(required).issubset(df.columns):
        raise ValueError(
            f"Missing training columns: "
            f"{sorted(set(required) - set(df.columns))}"
        )

    if (
        df["run_id"].isna().any()
        or df["iteration"].isna().any()
    ):
        raise ValueError(
            "Training trajectory IDs and iterations must be present"
        )

    if df.duplicated(["run_id", "iteration"]).any():
        raise ValueError("Duplicate trajectory observations")

    if df["run_id"].nunique() < 2:
        raise ValueError(
            "At least two non-empty BH runs are required "
            "for a grouped split"
        )

    if not df["success"].isin([0, 1]).all():
        raise ValueError("success labels must be 0 or 1")

    # Construct supervised-learning inputs.
    X = df[feature_names]
    y = df["success"].astype(int)

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features must be finite")

    # Split by trajectory rather than individual observation.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(
            X,
            y,
            groups=df["run_id"],
        )
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data must contain both classes"
        )

    # Retain exact training and testing trajectory IDs.
    training_details = {
        "training_mode": "single_size",
        "verified": verified_source,
        "source_path": str(path),
        "training_cluster_sizes": (
            [int(problem_config.n_atoms)]
            if verified_source
            else None
        ),
        "training_run_ids": sorted(
            df["run_id"].iloc[train_idx].astype(str).unique()
        ),
        "testing_run_ids": sorted(
            df["run_id"].iloc[test_idx].astype(str).unique()
        ),
        "n_observations": len(X_train),
        "n_successes": int(y_train.sum()),
        "split_random_state": 42,
    }

    print("Dataset shape:", df.shape)
    print("Number of runs:", df["run_id"].nunique())
    print("Training success rate:", y_train.mean())
    print("Testing success rate:", y_test.mean())

    return (
        X_test,
        y_test,
        X_train,
        y_train,
        training_details,
    )

def _load_generalised_training_data(
    problem_config: ProblemConfig,
    ml_config: MLConfig,
    half_life: float = 3.0,
) -> pd.DataFrame:
    """
    Load and combine observations from the largest available
    cluster sizes smaller than the target cluster.

    All recorded trajectories within the selected cluster
    directories are included in the training dataset.

    Aggregate cluster weights decrease exponentially with
    atomic cluster size distance. Individual observation
    weights are normalised to have mean one.

    :param problem_config: ProblemConfig
        Physical configuration of the target cluster.
    :param ml_config: MLConfig
        Configuration specifying the maximum number of
        distinct training cluster sizes.
    :param half_life: float
        Number of atoms over which aggregate cluster weight
        decreases by a factor of two.
    :returns: pd.DataFrame
        Combined training observations with sample weights.
    :raises ValueError:
        If training observations or parameters are invalid.
    :raises FileNotFoundError:
        If no eligible training datasets are available.
    """

    # Validate weighting parameter.
    _validate_half_life(half_life)

    target_n_atoms = problem_config.n_atoms
    potential_type = problem_config.potential_function_type

    feature_names = production_feature_names(problem_config)
    _validate_feature_names(feature_names)

    # Only use trajectories for the target potential.
    data_dir = _databank_root(problem_config)

    # Discover available smaller cluster datasets.
    available_datasets = {}

    for cluster_dir in data_dir.glob(f"{potential_type}*"):

        if not cluster_dir.is_dir():
            continue

        size_label = cluster_dir.name[len(potential_type):]

        if not size_label.isdigit():
            continue

        n_atoms = int(size_label)

        if not 2 <= n_atoms < target_n_atoms:
            continue

        trajectory_files = sorted(
            cluster_dir.glob("run_*.csv")
        )

        if trajectory_files:
            available_datasets[n_atoms] = trajectory_files

    # Select the largest available smaller cluster sizes.
    training_sizes = sorted(
        available_datasets,
        reverse=True,
    )[:ml_config.n_training_clusters]

    if not training_sizes:
        raise FileNotFoundError(
            f"No eligible training datasets for {potential_type}{target_n_atoms}"
        )

    training_datasets = []

    # Load observations from each selected cluster.
    for n_atoms in training_sizes:

        trajectory_datasets = []

        for file_path in available_datasets[n_atoms]:

            df = _read_databank_run(file_path, problem_config, n_atoms, feature_names)

            trajectory_datasets.append(df)

        # Combine all trajectories for this cluster size.
        cluster_data = pd.concat(
            trajectory_datasets,
            ignore_index=True,
        )

        # Prevent duplicate training observations.
        if cluster_data.duplicated(
            ["run_id", "iteration"]
        ).any():
            raise ValueError(
                f"Duplicate trajectory observations for {potential_type}{n_atoms}"
            )

        # Calculate aggregate cluster weight.
        # Shift the common exponent to avoid all weights underflowing
        # when the largest available cluster is far from the target.
        distance = training_sizes[0] - n_atoms

        cluster_weight = 2 ** (
            -distance / half_life
        )

        # Distribute aggregate weight across observations.
        cluster_data["sample_weight"] = (
            cluster_weight / len(cluster_data)
        )

        training_datasets.append(cluster_data)

    # Combine all selected cluster datasets.
    training_data = pd.concat(
        training_datasets,
        ignore_index=True,
    )

    if training_data.duplicated(["run_id", "iteration"]).any():
        raise ValueError("Duplicate trajectory observations across training sizes")

    # Normalise sample weights to have mean one.
    training_data["sample_weight"] /= (
        training_data["sample_weight"].mean()
    )

    # Verify both classification labels are present.
    if training_data["success"].nunique() < 2:
        raise ValueError(
            "Combined training data must contain both classes"
        )

    return training_data


def train_generalised_model(
    model,
    problem_config: ProblemConfig,
    ml_config: MLConfig,
    half_life: float = 5.0,
):
    """
    Train a generalised XGBoost classifier
    using observations from smaller atomic clusters.

    Training data are retrieved from the databank.
    All observations from the selected cluster sizes
    are included in training.

    Aggregate cluster weights decrease exponentially
    with atomic cluster size distance.

    :param model: XGBClassifier
        Unfitted classifier with the desired hyperparameters.
    :param problem_config: ProblemConfig
        Physical configuration of the target cluster.
    :param ml_config: MLConfig
        Configuration specifying the maximum number of
        distinct training cluster sizes.
    :param half_life: float
        Number of atoms over which aggregate cluster
        weight decreases by a factor of two.
    :returns: tuple
        (model, X_train, y_train).
    :raises TypeError:
        If the supplied classifier is not XGBoost.
    :raises ValueError:
        If the training data or model features are invalid.
    """

    # Validate classifier type.
    if not isinstance(model, XGBClassifier):
        raise TypeError("Model must be an XGBoost classifier")

    # Retrieve the production feature subset.
    feature_names = production_feature_names(problem_config)

    _validate_feature_names(feature_names)

    # Load weighted training observations.
    training_data = _load_generalised_training_data(
        problem_config=problem_config,
        ml_config=ml_config,
        half_life=half_life,
    )

    # Construct training inputs and labels.
    X_train = training_data[feature_names]
    y_train = training_data["success"].astype(int)

    # Extract observation weights.
    sample_weights = training_data["sample_weight"]

    # Train the weighted classifier.
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    # Validate the fitted classifier.
    _check_model_features(model, feature_names)
    _set_model_provenance(
        model=model,
        problem_config=problem_config,
        training_details={
            "training_mode": "generalised",
            "verified": True,
            "training_cluster_sizes": sorted(
                int(size)
                for size in training_data["n_atoms"].unique()
            ),
            "training_run_ids": sorted(
                training_data["run_id"].astype(str).unique()
            ),
            "n_observations": len(X_train),
            "n_successes": int(y_train.sum()),
            "half_life": (
                "inf" if np.isposinf(half_life)
                else float(half_life)
            ),
        },
    )
    # Report training information.
    print("\nGeneralised model training complete")
    print("Classifier: XGBoost")
    print("Target cluster size:", problem_config.n_atoms)
    print("Training cluster sizes:", sorted(
        training_data["n_atoms"].unique()
    ))
    print("Number of features:", len(feature_names))
    print("Training observations:", len(X_train))
    print("Training successes:", int(y_train.sum()))
    print("Training success rate:", y_train.mean())
    print("Mean sample weight:", sample_weights.mean())

    return model, X_train, y_train


def train_xgb_model(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    data_file_path: str | Path | None = None,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    min_child_weight: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1,
    *,
    until_global_minimum: bool = False,
):
    """
    Train a binary XGBoost classifier on recorded BH perturbations
    and attach training-data provenance to the fitted model.

    :param problem_config: ProblemConfig
        Physical problem used to generate the dataset.
        Determines the production feature subset.

    :param bh_config: BHConfig
        Configuration of the training trajectories, not the
        subsequent ML-assisted basin-hopping run.

    :param n_bh_runs: int
        Number of trajectories in the source generation experiment.

    :param data_file_path: str, Path or None
        Optional CSV or generation experiment directory.
        None resolves a unique matching generation experiment.

    :param n_estimators: int
        Number of boosting rounds (default 200).

    :param max_depth: int
        Maximum tree depth (default 6).

    :param learning_rate: float
        Shrinkage applied to each boosting update (default 0.1).

    :param min_child_weight: float
        Minimum sum of Hessian weights in a child (default 1.0).

    :param random_state: int
        Classifier seed (default 42).
        The independent train/test split seed remains 42.

    :param n_jobs: int
        Number of parallel workers (-1 uses all available processors).

    :param until_global_minimum: bool
        Match the generation stopping mode when resolving
        an experiment automatically.
        False (default) selects fixed-length data generation.

    :returns: tuple
        (model, X_test, y_test, X_train, y_train).

        The fitted classifier contains training provenance,
        and the training and testing sets contain disjoint
        trajectory groups.

    :raises ValueError:
        If training data or classifier parameters are invalid.

    :raises FileNotFoundError:
        If the requested training dataset does not exist.
    """

    # ========================================================
    # INITIALISE CLASSIFIER
    # ========================================================

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        importance_type="total_gain",
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # ========================================================
    # LOAD TRAINING DATA
    # ========================================================

    (
        X_test,
        y_test,
        X_train,
        y_train,
        training_details,
    ) = _load_training_data(
        model=model,
        problem_config=problem_config,
        bh_config=bh_config,
        n_bh_runs=n_bh_runs,
        data_file_path=data_file_path,
        until_global_minimum=until_global_minimum,
    )

    # ========================================================
    # TRAIN CLASSIFIER
    # ========================================================

    model.fit(
        X_train,
        y_train,
    )

    # Validate the fitted classifier and feature order.
    _check_model_features(
        model,
        list(X_train.columns),
    )

    # ========================================================
    # RECORD MODEL PROVENANCE
    # ========================================================

    _set_model_provenance(
        model=model,
        problem_config=problem_config,
        training_details=training_details,
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return (
        model,
        X_test,
        y_test,
        X_train,
        y_train,
    )

def feature_importance_model(
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    *,
    until_global_minimum: bool = False,
) -> None:
    """Save native XGBoost importance scores and bar chart for a fitted model."""
    feature_names = _model_feature_names(model, problem_config)
    data_dir, plots_dir = _analysis_dirs(
        problem_config, bh_config, n_bh_runs, until_global_minimum,
        feature_names, "feature_importance",
    )
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values(by="importance", ascending=False)
    feature_importance.to_csv(data_dir / "importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(feature_importance["feature"], feature_importance["importance"], color="steelblue")
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance")
    ax.set_ylabel("Feature")
    ax.set_title(f"{problem_config.potential_function_type}{problem_config.n_atoms} - XGBoost Feature Importance")
    fig.tight_layout()
    fig.savefig(plots_dir / "importance.png", dpi=300)
    plt.close(fig)
    print("Feature importance saved:", data_dir)


def _analysis_dirs(
    problem_config: ProblemConfig, bh_config: BHConfig,
    n_runs: int, until_global_minimum: bool, feature_names: list[str], purpose: str,
) -> tuple[Path, Path]:
    """Create unique analysis directories and record supplied dataset settings."""
    _validate_run_count(n_runs)
    if not isinstance(until_global_minimum, (bool, np.bool_)):
        raise TypeError("until_global_minimum must be a boolean")
    data_base, plots_base = _model_output_dirs(problem_config)
    cluster_label = f"{problem_config.potential_function_type}{problem_config.n_atoms}"
    experiment_id = uuid4().hex
    relative_dir = Path("feature_analysis") / purpose / cluster_label / experiment_id
    data_dir, plots_dir = data_base / relative_dir, plots_base / relative_dir
    data_dir.mkdir(parents=True, exist_ok=False)
    plots_dir.mkdir(parents=True, exist_ok=False)
    metadata = _experiment_metadata(problem_config, bh_config, None, 1e-5)
    metadata.update({
        "algorithm": "xgboost_basin_hopping",
        "experiment_id": experiment_id,
        "feature_names": feature_names,
        "n_runs_dataset": int(n_runs),
        "until_global_minimum": bool(until_global_minimum),
    })
    _write_metadata(data_dir / "metadata.json", metadata)
    return data_dir, plots_dir


def ml_beeswarm(
    model,
    X_test: pd.DataFrame,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_runs_dataset: int,
    X_train: pd.DataFrame | None = None,
    *,
    until_global_minimum: bool = False,
) -> None:
    """Explain XGBoost success predictions with a SHAP beeswarm.

    Without background data, explain raw log-odds. With X_train, sample up
    to 100 training rows (seed 42) and explain probabilities using
    interventional TreeExplainer. Contributions are not causal effects.
    """
    import shap

    feature_names = _model_feature_names(model, problem_config)
    X_test = X_test.loc[:, feature_names]
    if X_train is None:
        explainer = shap.TreeExplainer(model)
        output_label = "log-odds"
    else:
        X_train = X_train.loc[:, feature_names]
        background = X_train.sample(n=min(100, len(X_train)), random_state=42)
        explainer = shap.TreeExplainer(
            model, data=background,
            feature_perturbation="interventional", model_output="probability",
        )
        output_label = "probability"
    shap_test = explainer(X_test)
    _, plots_dir = _analysis_dirs(
        problem_config, bh_config, n_runs_dataset, until_global_minimum,
        feature_names, "shap",
    )
    shap.plots.beeswarm(
        shap_test, max_display=len(feature_names), plot_size=(14, 9), show=False,
    )
    plt.subplots_adjust(left=0.35)
    plt.title(f"{problem_config.potential_function_type}{problem_config.n_atoms} - XGBoost SHAP Feature Importance")
    plt.xlabel(f"SHAP value (impact on success {output_label})")
    plt.savefig(plots_dir / f"beeswarm_{output_label}.png", dpi=300, bbox_inches="tight")
    plt.close()
