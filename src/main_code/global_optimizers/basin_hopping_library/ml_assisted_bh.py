"""ML-assisted basin hopping, classifier training and model analysis.

Random Forest and XGBoost use the same probability-weighted candidate
selection algorithm. ProblemConfig supplies the physical problem and local
optimiser; BHConfig supplies beta, delta and the fixed iteration budget;
MLConfig supplies the number of proposed moves per iteration.

Training and analysis use the BHConfig and until_global_minimum flag of the
original training dataset, not necessarily those of a subsequent ML run.
Selected feature vectors are calculated in canonical FEATURE_NAMES order before
selecting the appropriate model/potential-specific subset. All paths are
relative to the repository root (working directory).
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from uuid import uuid4
from sklearn.ensemble import RandomForestClassifier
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
)

from .feature_extraction import (
    FEATURE_NAMES,
    FEATURE_NAMES_RF_LJ,
    FEATURE_NAMES_RF_OP,
    FEATURE_NAMES_XGB_LJ,
    FEATURE_NAMES_XGB_OP,
    calculate_features,
    random_cluster,
    random_perturbation,
)


def _get_model_details(
    model,
    problem_config: ProblemConfig,
):
    """
    Identify a classifier and its ordered feature subset.

    For fitted classifiers, use the actual feature names
    recorded during model training.

    For unfitted classifiers, use the predefined
    model-specific and potential-specific feature lists.

    :param model: RandomForestClassifier or XGBClassifier
        Fitted or unfitted classifier.
    :param problem_config: ProblemConfig
        Supplies the potential type (LJ or OP).
    :returns: tuple[str, str, list[str]]
        Directory name, display name and ordered feature list.
    :raises TypeError:
        If the classifier type is unsupported.
    :raises ValueError:
        If the potential type or feature names are invalid.
    """

    potential_function_type = (
        problem_config.potential_function_type
    )

    if potential_function_type not in ("LJ", "OP"):
        raise ValueError(
            "Potential function type must be 'LJ' or 'OP'"
        )

    if isinstance(model, RandomForestClassifier):

        model_folder = "Random_Forest"
        model_name = "Random Forest"

        feature_names = (
            FEATURE_NAMES_RF_LJ
            if potential_function_type == "LJ"
            else FEATURE_NAMES_RF_OP
        )

    elif isinstance(model, XGBClassifier):

        model_folder = "XG_Boost"
        model_name = "XGBoost"

        feature_names = (
            FEATURE_NAMES_XGB_LJ
            if potential_function_type == "LJ"
            else FEATURE_NAMES_XGB_OP
        )

    else:

        raise TypeError(
            "Model must be a Random Forest or XGBoost classifier"
        )

    # Use the actual training feature names when available.
    trained_feature_names = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if trained_feature_names is not None:

        feature_names = list(trained_feature_names)

    else:

        feature_names = list(feature_names)

    _validate_feature_names(feature_names)

    return model_folder, model_name, feature_names

def _validate_feature_names(feature_names: list[str]) -> None:
    """Validate the model-specific subset against the canonical feature names.

    :param feature_names: list[str]
        Ordered subset of FEATURE_NAMES used for training or prediction.
    :returns: None
    :raises ValueError: If the subset is empty, duplicated or unknown.
    """
    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("Feature names must be non-empty and unique")
    if not set(feature_names).issubset(FEATURE_NAMES):
        raise ValueError("Feature list contains names not returned by calculate_features")

def _check_model_features(model, feature_names):
    """Check that a fitted binary classifier agrees with the configured feature list.

    :param model: RandomForestClassifier or XGBClassifier
        Trained classifier with classes 0 (failure) and 1 (success).
    :param feature_names: list[str]
        Expected feature names in the same order used for model training.
    :returns: None
    :raises ValueError: If class labels, feature count or available trained
        feature names disagree with the expected inputs.
    :note: Models trained on unnamed arrays can only be checked by feature count.
        Use named DataFrames for training to check feature ordering as well.
    """
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Model must be trained on classes 0 and 1")
    _validate_feature_names(feature_names)

    trained_names = getattr(model, "feature_names_in_", None)
    if trained_names is not None and list(trained_names) != feature_names:
        raise ValueError("Selected features do not match the model's training feature names/order")
    if model.n_features_in_ != len(feature_names):
        raise ValueError("Selected feature count does not match the trained model")

def _model_output_dirs(problem_config: ProblemConfig, model_folder: str) -> tuple[Path, Path]:
    """Construct the model/potential-specific base output directories.

    :param problem_config: ProblemConfig
        Supplies the LJ or OP directory name.
    :param model_folder: str
        Random_Forest or XG_Boost, obtained from _get_model_details.
    :returns: tuple[Path, Path]
        CSV base directory and PNG base directory, respectively.
        This helper does not create directories.
    """
    relative_path = Path(problem_config.potential_function_type) / "ml_assisted_bh" / model_folder
    return Path("basin_hopping_data") / relative_path, Path("plots") / relative_path

def _dataset_iter_label(bh_config: BHConfig, until_global_minimum: bool) -> str:
    """Return the same dataset iteration label as generate_data().

    :param bh_config: BHConfig
        Configuration used when generating the training data. max_iter is
        used only when until_global_minimum is False.
    :param until_global_minimum: bool
        True for reference-energy datasets; False for fixed-length datasets.
    :returns: str
        glob_max or the fixed iteration count as a string.
    :raises TypeError: If until_global_minimum is not boolean.
    :note: No reference energy is required to read or analyse an existing CSV.
    """
    if not isinstance(until_global_minimum, (bool, np.bool_)):
        raise TypeError("until_global_minimum must be a boolean")
    if until_global_minimum:
        return "glob_max"
    return str(bh_config.max_iter)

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
    Execute ML-assisted basin hopping using one of three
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

    For the five-feature LJ XGBoost model, record every
    locally optimised perturbation and its realised outcome.
    Save observations to the databank at the end of the run,
    including completed observations following an interruption.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates.
    :param model: RandomForestClassifier or XGBClassifier
        Fitted binary perturbation success classifier.
    :param problem_config: ProblemConfig
        Physical configuration and local optimiser.
    :param bh_config: BHConfig
        Inverse temperature, perturbation magnitude and
        maximum iteration budget.
    :param ml_config: MLConfig
        Number of candidates generated per new pool.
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

    _, _, feature_names = _get_model_details(
        model,
        problem_config,
    )

    _check_model_features(model, feature_names)

    beta = bh_config.beta
    delta = bh_config.delta
    max_iter = bh_config.max_iter

    n_pert_candidates = ml_config.n_pert_candidates

    # ========================================================
    # DATABANK CONFIGURATION
    # ========================================================

    record_observations = (
        ml_config.record_databank
        and isinstance(model, XGBClassifier)
        and problem_config.potential_function_type == "LJ"
        and len(feature_names) == 5
        and set(feature_names) == set(FEATURE_NAMES_XGB_LJ)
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

    if timed:
        time_to_best = perf_counter() - start_time

    n_iter = 0
    n_accepted = 0

    # Persistent candidate pools.
    candidates = []
    candidate_features = []
    probabilities = np.empty(0, dtype=float)

    # ========================================================
    # BASIN-HOPPING LOOP
    # ========================================================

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

                probabilities = np.asarray(
                    model.predict_proba(X_candidates)
                )[:, 1]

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

    finally:

        # Record optimisation runtime before writing to disk.
        if timed:
            total_time = perf_counter() - start_time

        # Save all completed observations, including those
        # collected before a KeyboardInterrupt.
        if record_observations and observations:

            _save_xgb_databank_run(
                observations=observations,
                problem_config=problem_config,
                run_id=run_id,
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
    """Perform a fixed number of RF- or XGB-assisted BH iterations.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates. The original array is not modified.
    :param model: RandomForestClassifier or XGBClassifier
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
    :note: Does not stop early at a known minimum or write data to disk.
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
    """Run ML-assisted BH until the reference energy is reached or beaten
    within tolerance, or until the maximum iteration budget is exhausted.

    :param input_coords: ndarray, shape (N, 3)
        Initial cluster coordinates, copied before optimisation.
    :param model: RandomForestClassifier or XGBClassifier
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
    Benchmark independent ML-assisted basin-hopping runs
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
    :param model: RandomForestClassifier or XGBClassifier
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
        Descriptive experiment identifier used in output
        filenames. May contain letters, numbers,
        underscores and hyphens.
    :param half_life: float or None
        Exponential weighting half-life used when training
        the generalised classifier. Recorded as metadata
        only and does not affect the fitted classifier.

    :returns: tuple[pd.DataFrame, dict]
        Individual trajectory results and aggregate
        benchmark statistics.

        Saves individual trajectory results and aggregate
        statistics as CSV files, together with a runtime
        histogram.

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
            "At least two atoms are required for ML-assisted BH"
        )

    # Prevent databank accumulation during benchmarking.
    if ml_config.record_databank:
        raise ValueError(
            "Set record_databank=False before benchmarking"
        )

    # Validate experiment name.
    if not isinstance(experiment_name, str):
        raise TypeError("experiment_name must be a string")

    if not experiment_name or not all(
        char.isalnum() or char in "_-"
        for char in experiment_name
    ):
        raise ValueError(
            "experiment_name must contain only letters, "
            "numbers, underscores or hyphens"
        )

    # Validate optional weighting metadata.
    if half_life is not None:

        if not np.isfinite(half_life) or half_life <= 0:
            raise ValueError(
                "half_life must be finite and positive"
            )

    # Validate classifier and feature configuration.
    model_folder, model_name, feature_names = (
        _get_model_details(
            model,
            problem_config,
        )
    )

    _check_model_features(model, feature_names)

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

    # Generate a unique experiment identifier.
    experiment_id = uuid4().hex[:12]

    # Retrieve classifier hyperparameters.
    model_params = model.get_params()

    # Record the experimental configuration.
    metadata = {
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "potential": potential_function_type,
        "potential_parameters": repr(
            problem_config.potential.potential_parameters
        ),
        "n_atoms": n_atoms,
        "classifier": model_name,
        "n_runs": n_runs,
        "n_features": len(feature_names),
        "feature_names": repr(feature_names),
        "n_pert_candidates": n_pert_candidates,
        "n_training_clusters": ml_config.n_training_clusters,
        "selection_strategy": selection_strategy,
        "record_databank": ml_config.record_databank,
        "half_life": half_life,
        "n_estimators": model_params.get("n_estimators"),
        "max_depth": model_params.get("max_depth"),
        "learning_rate": model_params.get("learning_rate"),
        "min_child_weight": model_params.get(
            "min_child_weight"
        ),
        "model_parameters": repr(model_params),
        "beta": bh_config.beta,
        "delta": bh_config.delta,
        "max_iter": bh_config.max_iter,
        "tolerance": tolerance,
        "target_energy": reference,
        "density": density,
        "min_separation": min_separation,
    }

    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    data_base, plots_base = _model_output_dirs(
        problem_config,
        model_folder,
    )

    data_dir = data_base / "run_times_for_global_min"
    plots_dir = plots_base / "run_times"

    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Unique filenames prevent previous experiments
    # from being overwritten.
    file_name = (
        f"{n_atoms}atoms_"
        f"{n_pert_candidates}candidates_"
        f"{n_runs}runs_"
        f"{selection_strategy}_"
        f"{experiment_name}_"
        f"{experiment_id}"
    )

    records = []

    # ========================================================
    # BENCHMARK CONFIGURATION SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("ML-ASSISTED BASIN-HOPPING BENCHMARK")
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

        # Execute ML-assisted basin hopping.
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
            data_dir / f"{file_name}.csv",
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
        data_dir / f"{file_name}_summary.csv",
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
        "Benchmark summary:",
        data_dir / f"{file_name}_summary.csv",
    )

    print(
        "Runtime histogram:",
        plots_dir / f"{file_name}.png",
    )

    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return df, summary


def _load_training_data(
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    data_file_path: str | Path | None,
    until_global_minimum: bool,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Read a training CSV and split by independent BH trajectory.

    :param model: RandomForestClassifier or XGBClassifier
        Classifier family determines the ordered input feature subset.
    :param problem_config: ProblemConfig
        Cluster size and potential type used to generate the dataset.
    :param bh_config: BHConfig
        Dataset-generation settings; max_iter determines fixed-run filenames.
    :param n_bh_runs: int
        Number of trajectories in the dataset filename.
    :param data_file_path: str, Path or None
        Optional complete CSV path; otherwise use the standard dataset folder.
    :param until_global_minimum: bool
        Select glob_max (True) or fixed-length (False) dataset filename.
    :returns: tuple
        (X_test, y_test, X_train, y_train). GroupShuffleSplit reserves 20%
        of run IDs (not necessarily 20% of observations), with seed 42.
    :raises ValueError: If the dataset is empty, has insufficient runs,
        invalid labels or only one class in the training partition.
    :raises KeyError: If required columns are absent.
    :raises FileNotFoundError: If the selected dataset does not exist.
    """
    _, _, feature_names = _get_model_details(model, problem_config)
    _validate_feature_names(feature_names)
    _validate_run_count(n_bh_runs)
    iter_label = _dataset_iter_label(bh_config, until_global_minimum)
    n_atoms = problem_config.n_atoms
    potential_function_type = problem_config.potential_function_type
    if data_file_path is None:
        file_path = (
            Path("basin_hopping_data") / potential_function_type / "ml_assisted_bh"
            / "training_datasets"
            / f"ml_bh_{n_atoms}atoms_{n_bh_runs}runs_{iter_label}_iter.csv"
        )
    else:
        file_path = Path(data_file_path)

    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError("Training dataset contains no observations")
    if df["run_id"].nunique() < 2:
        raise ValueError("At least two non-empty BH runs are required for a grouped split")
    if not df["success"].isin([0, 1]).all():
        raise ValueError("success labels must be 0 or 1")
    print("Dataset shape:", df.shape)
    print("Number of runs:", df["run_id"].nunique())
    print("Success rate:", df["success"].mean())
    print("Acceptance rate:", df["accepted"].mean())
    print("Missing values:", df.isna().sum().sum())
    print("Near-zero energy changes:", np.mean(np.abs(df["delta_energy"]) < 1e-5))
    print("\nSuccess rate per run:")
    print(df.groupby("run_id")["success"].mean())

    X = df[feature_names]
    y = df["success"].astype(int)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=df["run_id"]))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print("Training success rate:", y_train.mean())
    print("Testing success rate:", y_test.mean())
    if y_train.nunique() < 2:
        raise ValueError("Training data must contain both classes.")
    return X_test, y_test, X_train, y_train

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
    if np.isnan(half_life) or half_life <= 0:
        raise ValueError("half_life must be positive")

    target_n_atoms = problem_config.n_atoms
    potential_type = problem_config.potential_function_type

    if potential_type != "LJ":
        raise ValueError(
            "Generalised training currently supports LJ only"
        )

    # Locate the generalised XGBoost databank.
    data_dir = (
        Path("basin_hopping_data")
        / potential_type
        / "ml_assisted_bh"
        / "XG_Boost"
        / "Generalised"
        / "5_features"
        / "Databank"
    )

    # Discover available smaller cluster datasets.
    available_datasets = {}

    for cluster_dir in data_dir.glob("LJ*"):

        if not cluster_dir.is_dir():
            continue

        size_label = cluster_dir.name[2:]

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
            f"No eligible training datasets for LJ{target_n_atoms}"
        )

    training_datasets = []

    # Load observations from each selected cluster.
    for n_atoms in training_sizes:

        trajectory_datasets = []

        for file_path in available_datasets[n_atoms]:

            df = pd.read_csv(file_path)

            # Validate required columns.
            required_columns = [
                *FEATURE_NAMES_XGB_LJ,
                "success",
                "n_atoms",
                "run_id",
                "iteration",
            ]

            if not set(required_columns).issubset(df.columns):
                raise ValueError(
                    f"Missing required columns in {file_path}"
                )

            if df.empty:
                raise ValueError(
                    f"Empty trajectory dataset: {file_path}"
                )

            # Validate cluster-size metadata.
            if not df["n_atoms"].eq(n_atoms).all():
                raise ValueError(
                    f"Inconsistent cluster size in {file_path}"
                )

            # Validate success labels.
            if not df["success"].isin([0, 1]).all():
                raise ValueError(
                    f"Invalid success labels in {file_path}"
                )

            # Validate feature values.
            if not np.isfinite(
                df[FEATURE_NAMES_XGB_LJ].to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    f"Non-finite features in {file_path}"
                )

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
                f"Duplicate trajectory observations for LJ{n_atoms}"
            )

        # Calculate aggregate cluster weight.
        distance = target_n_atoms - 1 - n_atoms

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
    half_life: float = 3.0,
):
    """
    Train a generalised five-feature XGBoost classifier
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

    # Retrieve the five-feature subset.
    feature_names = list(FEATURE_NAMES_XGB_LJ)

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

def train_rf_model(
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    data_file_path: str | Path | None = None,
    n_estimators: int = 200,
    min_samples_leaf: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    *,
    until_global_minimum: bool = True,
):
    """Train a binary Random Forest classifier on recorded BH perturbations.

    :param problem_config: ProblemConfig
        Physical problem used to generate the dataset; selects the feature subset.
    :param bh_config: BHConfig
        Configuration of the training trajectories, not the later ML run.
    :param n_bh_runs: int
        Number of trajectories in the source dataset filename.
    :param data_file_path: str, Path or None
        Optional explicit CSV path. None selects the potential-specific folder.
    :param n_estimators: int
        Number of trees (default 200).
    :param min_samples_leaf: int
        Minimum number of samples in a leaf (default 5).
    :param random_state: int
        Classifier seed (default 42); the independent split seed remains 42.
    :param n_jobs: int
        Number of parallel workers (-1 uses all available processors).
    :param until_global_minimum: bool
        True selects glob_max data; False uses bh_config.max_iter in filename.
    :returns: tuple
        (model, X_test, y_test, X_train, y_train), with a fitted classifier
        and a group-disjoint train/test split. Feature order matches training.
    :raises ValueError: If training data or classifier parameters are invalid.
    :raises FileNotFoundError: If the chosen CSV is missing.
    :note: RF uses impurity-based feature importance.
        The classifier is fitted once, before running ML-assisted BH.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        random_state=random_state, n_jobs=n_jobs,
    )
    X_test, y_test, X_train, y_train = _load_training_data(
        model, problem_config, bh_config, n_bh_runs, data_file_path, until_global_minimum
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test, X_train, y_train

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
    until_global_minimum: bool = True,
):
    """Train a binary XGBoost classifier on recorded BH perturbations.

    :param problem_config: ProblemConfig
        Physical problem used to generate the dataset; selects the feature subset.
    :param bh_config: BHConfig
        Configuration of the training trajectories, not the later ML run.
    :param n_bh_runs: int
        Number of trajectories in the source dataset filename.
    :param data_file_path: str, Path or None
        Optional explicit CSV path. None selects the potential-specific folder.
    :param n_estimators: int
        Number of boosting rounds (default 200).
    :param max_depth: int
        Maximum tree depth (default 6).
    :param learning_rate: float
        Shrinkage applied to each boosting update (default 0.1).
    :param min_child_weight: float
        Minimum sum of Hessian weights in a child (default 1.0).
    :param random_state: int
        Classifier seed (default 42); the independent split seed remains 42.
    :param n_jobs: int
        Number of parallel workers (-1 uses all available processors).
    :param until_global_minimum: bool
        True selects glob_max data; False uses bh_config.max_iter in filename.
    :returns: tuple
        (model, X_test, y_test, X_train, y_train), with a fitted classifier
        and a group-disjoint train/test split. Feature order matches training.
    :raises ValueError: If training data or classifier parameters are invalid.
    :raises FileNotFoundError: If the chosen CSV is missing.
    :note: XGB uses binary:logistic, logloss, hist and total_gain importance.
        The classifier is fitted once, before running ML-assisted BH.
    """
    model = XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, min_child_weight=min_child_weight,
        objective="binary:logistic", eval_metric="logloss",
        importance_type="total_gain", tree_method="hist",
        random_state=random_state, n_jobs=n_jobs,
    )
    X_test, y_test, X_train, y_train = _load_training_data(
        model, problem_config, bh_config, n_bh_runs, data_file_path, until_global_minimum
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test, X_train, y_train

def feature_importance_model(
    model,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_bh_runs: int,
    *,
    until_global_minimum: bool = True,
) -> None:
    """Save the model's native feature importance scores and bar chart.

    :param model: RandomForestClassifier or XGBClassifier
        Fitted binary classifier. RF uses impurity importance; XGB uses its
        configured importance_type (total_gain for train_xgb_model).
    :param problem_config: ProblemConfig
        Training dataset's potential and cluster size.
    :param bh_config: BHConfig
        Training dataset's BH configuration, not the later ML run budget.
    :param n_bh_runs: int
        Number of BH trajectories in the training dataset.
    :param until_global_minimum: bool
        Determines glob_max or fixed iteration filename label.
    :returns: None
        Saves sorted feature and importance columns as CSV and a PNG chart
        in basin_hopping_data/{potential}/ml_assisted_bh/{model}/feature_importance/
        and plots/{potential}/ml_assisted_bh/{model}/feature_importance/.
        Stem: {n_atoms}atoms_{n_bh_runs}runs_{iter_label}_iter.
    :raises ValueError: If model features or filename parameters are invalid.
    :note: RF impurity and XGB gain scores are not identical measures.
        Existing files with the same names are overwritten.
    """
    model_folder, model_name, feature_names = _get_model_details(model, problem_config)
    _check_model_features(model, feature_names)
    _validate_run_count(n_bh_runs)
    n_atoms = problem_config.n_atoms
    potential_function_type = problem_config.potential_function_type
    iter_label = _dataset_iter_label(bh_config, until_global_minimum)
    data_base, plots_base = _model_output_dirs(problem_config, model_folder)
    importance_dir = data_base / "feature_importance"
    plots_dir = plots_base / "feature_importance"
    importance_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{n_atoms}atoms_{n_bh_runs}runs_{iter_label}_iter"

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values(by="importance", ascending=False)
    feature_importance.to_csv(importance_dir / f"{file_name}.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(feature_importance["feature"], feature_importance["importance"], color="steelblue")
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance")
    ax.set_ylabel("Feature")
    ax.set_title(f"{potential_function_type}{n_atoms} - {model_name} Feature Importance")
    fig.tight_layout()
    fig.savefig(plots_dir / f"{file_name}.png", dpi=300)
    plt.close(fig)
    print(f"{potential_function_type}{n_atoms}: {model_name} model analysis saved.")

def ml_beeswarm(
    model,
    X_test: pd.DataFrame,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    n_runs_dataset: int,
    X_train: pd.DataFrame | None = None,
    *,
    until_global_minimum: bool = True,
) -> None:
    """Explain positive-class model predictions using a SHAP beeswarm.

    :param model: RandomForestClassifier or XGBClassifier
        Fitted binary success classifier.
    :param X_test: pandas.DataFrame
        Observations to explain; must contain the selected training columns.
    :param problem_config: ProblemConfig
        Training dataset's potential and cluster size.
    :param bh_config: BHConfig
        Training dataset's BH configuration for filename generation.
    :param n_runs_dataset: int
        Number of BH trajectories in the training dataset.
    :param X_train: pandas.DataFrame or None
        Optional XGB background. If provided, sample up to 100 training rows
        (seed 42) and explain probabilities with interventional TreeExplainer.
        Otherwise XGB explains raw log-odds. RF explains positive-class
        probabilities and does not use this argument.
    :param until_global_minimum: bool
        Determines glob_max or fixed iteration filename label.
    :returns: None
        Saves and displays a PNG under plots/{potential}/ml_assisted_bh/
        {model}/feature_importance/. Filename preserves original SHAP naming
        with XGB output-space suffix (probability or log-odds).
    :raises ValueError: If model feature names or filename settings are invalid.
    :raises KeyError: If required feature columns are absent.
    :note: Requires SHAP with Explanation-based TreeExplainer and beeswarm
        support. Contributions are model explanations, not causal effects.
    """
    import shap

    model_folder, model_name, feature_names = _get_model_details(model, problem_config)
    _check_model_features(model, feature_names)
    X_test = X_test.loc[:, feature_names]
    _validate_run_count(n_runs_dataset)
    n_atoms = problem_config.n_atoms
    potential_function_type = problem_config.potential_function_type
    iter_label = _dataset_iter_label(bh_config, until_global_minimum)

    if isinstance(model, RandomForestClassifier):
        explainer = shap.TreeExplainer(model)
        output_label = "probability"
        # RF binary classification returns (samples, features, classes).
        shap_test = explainer(X_test)[:, :, 1]
        suffix = ""
    else:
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
        suffix = f"_{output_label}"

    _, plots_base = _model_output_dirs(problem_config, model_folder)
    output_dir = plots_base / "feature_importance"
    output_dir.mkdir(parents=True, exist_ok=True)
    file_name = (
        f"{potential_function_type}_{n_atoms}atoms_{n_runs_dataset}runs_"
        f"{iter_label}_iter_SHAP_beeswarm{suffix}.png"
    )
    shap.plots.beeswarm(
        shap_test, max_display=min(20, len(feature_names)),
        plot_size=(14, 9), show=False,
    )
    plt.subplots_adjust(left=0.35)
    plt.title(f"{potential_function_type}{n_atoms} - {model_name} SHAP Feature Importance")
    plt.xlabel(f"SHAP value (impact on success {output_label})")
    plt.savefig(output_dir / file_name, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()















