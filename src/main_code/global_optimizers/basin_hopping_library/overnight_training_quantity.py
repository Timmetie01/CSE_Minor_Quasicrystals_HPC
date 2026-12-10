
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import xgboost

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
)

from xgboost import XGBClassifier

from src.main_code.classes import LennardJones

from src.main_code.global_optimizers.basin_hopping_library.config import (
    ProblemConfig,
    BHConfig,
    MLConfig,
)

from src.main_code.global_optimizers.basin_hopping_library.feature_extraction import (
    random_cluster,
    production_feature_names,
)

from src.main_code.global_optimizers.basin_hopping_library.basin_hopping import (
    generate_data,
    bh_data_creation,
    bh_rec_std_clusters,
    _resolve_target_energy,
    _standard_databank_run_id,
)

from src.main_code.global_optimizers.basin_hopping_library.ml_assisted_bh import (
    ml_bh_rec_std_clusters,
    _read_databank_run,
    _set_model_provenance,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAINING_SIZES = list(range(40, 50))
TARGET_SIZE = 50

RUN_GRID = [2, 5, 10, 20]
ITERATION_GRID = [100, 500, 1000, 2500]

VALIDATION_RUNS = 10
VALIDATION_ITERATIONS = 1000

MAX_BENCHMARK_ROUNDS = 20
BENCHMARK_ITERATIONS = 5000
MAX_SHORTLIST_MODELS = 4

TIME_BUDGET_HOURS = 8

BETA = 1
DELTA = 3.5
RESTART_PATIENCE = 100

HALF_LIFE = 3.0
N_CANDIDATES = 30
SELECTION_STRATEGY = "hybrid"

MASTER_SEED = 42
VALIDATION_SEED = 200000000
BENCHMARK_ORDER_SEED = 300000000

TOLERANCE = 1e-5

MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "min_child_weight": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "importance_type": "total_gain",
    "tree_method": "hist",
}


# ============================================================
# PATHS AND PROBLEM CONFIGURATION
# ============================================================

BASE_DIR = (
    Path("basin_hopping_data")
    / "xgboost_basin_hopping"
    / "LJ"
)

DATABANK_DIR = BASE_DIR / "databank"

MAX_RUNS = max(RUN_GRID)
MAX_ITERATIONS = max(ITERATION_GRID)

POTENTIAL = LennardJones(epsilon=1, sigma=1)

TARGET_PROBLEM = ProblemConfig(
    n_atoms=TARGET_SIZE,
    potential=POTENTIAL,
)

FEATURES = production_feature_names(TARGET_PROBLEM)

TARGET_ENERGY = _resolve_target_energy(TARGET_PROBLEM)

ML_CONFIG = MLConfig(
    n_pert_candidates=N_CANDIDATES,
    n_training_clusters=len(TRAINING_SIZES),
    selection_strategy=SELECTION_STRATEGY,
    record_databank=False,
)


def make_bh_config(max_iter):

    return BHConfig(
        beta=BETA,
        delta=DELTA,
        max_iter=max_iter,
        restart_patience=RESTART_PATIENCE,
    )


GENERATION_CONFIG = make_bh_config(MAX_ITERATIONS)
VALIDATION_CONFIG = make_bh_config(VALIDATION_ITERATIONS)
BENCHMARK_CONFIG = make_bh_config(BENCHMARK_ITERATIONS)


def heading(message):

    print("\n" + "=" * 70)
    print(message)
    print("=" * 70, flush=True)


def write_json(path, data):

    with open(path, "w") as file:
        json.dump(data, file, indent=4, allow_nan=False)


# ============================================================
# STAGE 1: TRAINING DATA GENERATION
# ============================================================

def expected_trajectories(n_atoms):

    problem = ProblemConfig(
        n_atoms=n_atoms,
        potential=POTENTIAL,
    )

    trajectories = []

    for run_index in range(MAX_RUNS):

        sequence = np.random.SeedSequence(
            MASTER_SEED,
            spawn_key=(0, n_atoms, run_index),
        )

        initial_sequence, trajectory_sequence = sequence.spawn(2)

        initial_seed = int(
            initial_sequence.generate_state(1)[0]
        )

        trajectory_seed = int(
            trajectory_sequence.generate_state(1)[0]
        )

        run_id = _standard_databank_run_id(
            problem_config=problem,
            bh_config=GENERATION_CONFIG,
            initial_seed=initial_seed,
            trajectory_seed=trajectory_seed,
        )

        trajectories.append({
            "run_index": run_index,
            "run_id": run_id,
            "initial_seed": initial_seed,
            "trajectory_seed": trajectory_seed,
            "path": (
                DATABANK_DIR
                / f"LJ{n_atoms}"
                / f"run_{run_id}.csv"
            ),
        })

    return trajectories


def generate_training_data():

    heading("STAGE 1: TRAINING DATA GENERATION")

    manifest = {
        n: expected_trajectories(n)
        for n in TRAINING_SIZES
    }

    # Check every cluster before beginning generation.
    for n_atoms, trajectories in manifest.items():

        existing = sum(
            entry["path"].exists()
            for entry in trajectories
        )

        if 0 < existing < MAX_RUNS:
            raise RuntimeError(
                f"LJ{n_atoms} contains a partially generated "
                f"experiment ({existing}/{MAX_RUNS} runs). "
                "Existing files have been preserved."
            )

    training_data = {}

    for n_atoms in TRAINING_SIZES:

        start = perf_counter()

        trajectories = manifest[n_atoms]

        problem = ProblemConfig(
            n_atoms=n_atoms,
            potential=POTENTIAL,
        )

        if all(entry["path"].exists() for entry in trajectories):

            print(
                f"LJ{n_atoms}: reusing existing trajectories.",
                flush=True,
            )

        else:

            generate_data(
                problem_config=problem,
                bh_config=GENERATION_CONFIG,
                n_bh_runs=MAX_RUNS,
                until_global_minimum=False,
                master_seed=MASTER_SEED,
            )

        cluster_runs = []

        for entry in trajectories:

            df = _read_databank_run(
                file_path=entry["path"],
                problem_config=problem,
                n_atoms=n_atoms,
                feature_names=FEATURES,
            )

            if (
                len(df) != MAX_ITERATIONS
                or not df["max_iter"].eq(MAX_ITERATIONS).all()
                or not df["selection_strategy"].eq("standard_bh").all()
                or not df["target_energy"].isna().all()
                or not df["beta"].eq(BETA).all()
                or not df["delta"].eq(DELTA).all()
                or not df["restart_patience"].eq(RESTART_PATIENCE).all()
                or not df["initial_seed"].eq(entry["initial_seed"]).all()
                or not df["trajectory_seed"].eq(entry["trajectory_seed"]).all()
            ):
                raise ValueError(
                    f"Incompatible trajectory: {entry['path']}"
                )

            cluster_runs.append(
                df[
                    FEATURES + ["run_id", "iteration", "success"]
                ].copy()
            )

        training_data[n_atoms] = cluster_runs

        print(
            f"LJ{n_atoms} ready | "
            f"{MAX_RUNS * MAX_ITERATIONS:,} observations | "
            f"{perf_counter() - start:.2f} seconds",
            flush=True,
        )

    return training_data


# ============================================================
# STAGE 2: INDEPENDENT LJ50 VALIDATION DATA
# ============================================================

def generate_validation_data(output_dir):

    heading("STAGE 2: LJ50 VALIDATION DATA")

    frames = []

    for i in range(VALIDATION_RUNS):

        start = perf_counter()

        sequence = np.random.SeedSequence(
            VALIDATION_SEED,
            spawn_key=(TARGET_SIZE, i),
        )

        initial_sequence, trajectory_sequence = sequence.spawn(2)

        initial_seed = int(
            initial_sequence.generate_state(1)[0]
        )

        trajectory_seed = int(
            trajectory_sequence.generate_state(1)[0]
        )

        np.random.seed(trajectory_seed)

        coords = random_cluster(
            problem_config=TARGET_PROBLEM,
            density=0.5,
            min_separation=0.8,
            seed=initial_seed,
        )

        _, energy, n_iter, _, observations = bh_data_creation(
            input_coords=coords,
            run_id=i,
            problem_config=TARGET_PROBLEM,
            bh_config=VALIDATION_CONFIG,
            until_global_minimum=False,
            feature_names=FEATURES,
        )

        if n_iter != VALIDATION_ITERATIONS or len(observations) != n_iter:
            raise RuntimeError("Incomplete validation trajectory")

        df = pd.DataFrame(observations)

        df = df[
            FEATURES + ["run_id", "iteration", "success"]
        ].copy()

        df["initial_seed"] = initial_seed
        df["trajectory_seed"] = trajectory_seed

        frames.append(df)

        # Checkpoint completed validation trajectories.
        pd.concat(frames, ignore_index=True).to_csv(
            output_dir / "validation_data.csv",
            index=False,
        )

        print(
            f"Validation run {i + 1}/{VALIDATION_RUNS} | "
            f"Energy: {energy:.8f} | "
            f"Time: {perf_counter() - start:.2f}s",
            flush=True,
        )

    validation_data = pd.concat(
        frames,
        ignore_index=True,
    )

    if validation_data["success"].nunique() != 2:
        raise ValueError("Validation data must contain both classes")

    if not np.isfinite(
        validation_data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite validation features")

    return validation_data


# ============================================================
# STAGE 3: CONSTRUCT NESTED TRAINING SUBSETS
# ============================================================

def construct_training_subset(
    training_data,
    n_runs,
    n_iterations,
):

    frames = []

    largest_size = max(TRAINING_SIZES)

    for n_atoms in TRAINING_SIZES:

        selected_runs = training_data[n_atoms][:n_runs]

        cluster_data = pd.concat(
            [
                run.iloc[:n_iterations]
                for run in selected_runs
            ],
            ignore_index=True,
        ).copy()

        distance = largest_size - n_atoms

        cluster_weight = 2 ** (
            -distance / HALF_LIFE
        )

        cluster_data["sample_weight"] = (
            cluster_weight / len(cluster_data)
        )

        frames.append(cluster_data)

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data["sample_weight"] /= data["sample_weight"].mean()

    if data["success"].nunique() != 2:
        raise ValueError("Training subset must contain both classes")

    expected = (
        len(TRAINING_SIZES)
        * n_runs
        * n_iterations
    )

    if len(data) != expected:
        raise RuntimeError("Incorrect training subset size")

    return data


# ============================================================
# STAGE 4: TRAIN AND EVALUATE ALL MODELS
# ============================================================

def train_models(
    training_data,
    validation_data,
    output_dir,
):

    heading("STAGE 3: TRAINING QUANTITY ANALYSIS")

    X_val = validation_data[FEATURES]
    y_val = validation_data["success"].astype(int)

    models = {}
    records = []

    for n_runs in RUN_GRID:

        for n_iterations in ITERATION_GRID:

            name = f"R{n_runs}_T{n_iterations}"

            data = construct_training_subset(
                training_data,
                n_runs,
                n_iterations,
            )

            X_train = data[FEATURES]
            y_train = data["success"].astype(int)
            weights = data["sample_weight"]

            model = XGBClassifier(**MODEL_PARAMS)

            start = perf_counter()

            model.fit(
                X_train,
                y_train,
                sample_weight=weights,
            )

            training_time = perf_counter() - start

            _set_model_provenance(
                model=model,
                problem_config=TARGET_PROBLEM,
                training_details={
                    "training_mode": "training_quantity_study",
                    "verified": True,
                    "training_cluster_sizes": TRAINING_SIZES,
                    "training_run_ids": sorted(
                        data["run_id"].astype(str).unique()
                    ),
                    "runs_per_cluster": n_runs,
                    "iterations_per_run": n_iterations,
                    "n_observations": len(data),
                    "n_successes": int(y_train.sum()),
                    "half_life": HALF_LIFE,
                },
            )

            start = perf_counter()

            probabilities = model.predict_proba(X_val)[:, 1]

            prediction_time = perf_counter() - start

            record = {
                "configuration": name,
                "runs_per_cluster": n_runs,
                "iterations_per_run": n_iterations,
                "n_observations": len(data),
                "n_successes": int(y_train.sum()),
                "training_success_rate": y_train.mean(),
                "validation_success_rate": y_val.mean(),
                "average_precision": average_precision_score(
                    y_val, probabilities
                ),
                "roc_auc": roc_auc_score(
                    y_val, probabilities
                ),
                "log_loss": log_loss(
                    y_val, probabilities
                ),
                "training_time_seconds": training_time,
                "validation_prediction_seconds": prediction_time,
            }

            records.append(record)
            models[name] = model

            pd.DataFrame(records).to_csv(
                output_dir / "predictive_performance.csv",
                index=False,
            )

            print(
                f"{name:12s} | "
                f"N={len(data):>7,} | "
                f"AP={record['average_precision']:.5f} | "
                f"AUC={record['roc_auc']:.5f} | "
                f"Loss={record['log_loss']:.5f} | "
                f"Fit={training_time:.2f}s",
                flush=True,
            )

    results = pd.DataFrame(records)

    return models, results


# ============================================================
# STAGE 5: SELECT OPTIMISATION BENCHMARK MODELS
# ============================================================

def shortlist_models(models, results, output_dir):

    heading("STAGE 4: MODEL SHORTLIST")

    ranked = results.sort_values(
        "average_precision",
        ascending=False,
    )

    best_ap = ranked.iloc[0]

    competitive = ranked[
        ranked["average_precision"]
        >= 0.95 * best_ap["average_precision"]
    ]

    smallest_competitive = competitive.sort_values(
        ["n_observations", "average_precision"],
        ascending=[True, False],
    ).iloc[0]

    largest = results.sort_values(
        "n_observations",
        ascending=False,
    ).iloc[0]

    smallest = results.sort_values(
        "n_observations",
    ).iloc[0]

    candidates = [
        best_ap["configuration"],
        smallest_competitive["configuration"],
        largest["configuration"],
        smallest["configuration"],
        *ranked["configuration"].tolist(),
    ]

    # Remove duplicates while preserving priority.
    selected = list(dict.fromkeys(candidates))
    selected = selected[:MAX_SHORTLIST_MODELS]

    shortlist = results[
        results["configuration"].isin(selected)
    ]

    shortlist.to_csv(
        output_dir / "shortlist.csv",
        index=False,
    )

    for name in selected:

        models[name].save_model(
            output_dir / f"model_{name}.ubj"
        )

    print(shortlist.to_string(index=False), flush=True)

    return {
        name: models[name]
        for name in selected
    }


# ============================================================
# STAGE 6: AGGREGATE OPTIMISATION RESULTS
# ============================================================

def summarise_benchmarks(
    records,
    arm_names,
    predictive_results,
    output_dir,
):

    df = pd.DataFrame(records)

    df.to_csv(
        output_dir / "optimisation_runs.csv",
        index=False,
    )

    # Only use complete paired rounds for comparison.
    counts = df.groupby("round")["configuration"].nunique()

    complete_rounds = counts[
        counts == len(arm_names)
    ].index

    paired = df[df["round"].isin(complete_rounds)]

    if paired.empty:
        return None

    training_times = (
        predictive_results
        .set_index("configuration")["training_time_seconds"]
        .to_dict()
    )

    rows = []

    for name in arm_names:

        group = paired[
            paired["configuration"] == name
        ]

        n_success = int(group["target_reached"].sum())

        total_time = group["time_seconds"].sum()
        total_iterations = group["iterations"].sum()

        training_time = training_times.get(name, 0.0)

        ert = (
            total_time / n_success
            if n_success else np.inf
        )

        eit = (
            total_iterations / n_success
            if n_success else np.inf
        )

        ert_with_training = (
            (total_time + training_time) / n_success
            if n_success else np.inf
        )

        rows.append({
            "configuration": name,
            "n_runs": len(group),
            "n_success": n_success,
            "success_rate": n_success / len(group),
            "ERT_seconds": ert,
            "EIT": eit,
            "ERT_including_training": ert_with_training,
            "training_time_seconds": training_time,
            "total_runtime_seconds": total_time,
            "mean_runtime_seconds": group["time_seconds"].mean(),
            "median_runtime_seconds": group["time_seconds"].median(),
            "best_energy": group["best_energy"].min(),
            "mean_best_energy": group["best_energy"].mean(),
            "mean_energy_gap": group["energy_gap"].mean(),
            "acceptance_rate": (
                group["accepted"].sum() / total_iterations
                if total_iterations else np.nan
            ),
        })

    summary = pd.DataFrame(rows)

    baseline_ert = summary.loc[
        summary["configuration"] == "standard_BH",
        "ERT_seconds",
    ].iloc[0]

    summary["speedup_vs_standard"] = [
        baseline_ert / ert
        if np.isfinite(baseline_ert)
        and np.isfinite(ert)
        and ert > 0
        else np.nan
        for ert in summary["ERT_seconds"]
    ]

    summary = summary.sort_values("ERT_seconds")

    summary.to_csv(
        output_dir / "optimisation_summary.csv",
        index=False,
    )

    return summary


# ============================================================
# STAGE 7: PAIRED LJ50 OPTIMISATION BENCHMARKS
# ============================================================

def benchmark_models(
    selected_models,
    predictive_results,
    output_dir,
    deadline,
):

    heading("STAGE 5: LJ50 OPTIMISATION BENCHMARKS")

    arms = {
        "standard_BH": None,
        **selected_models,
    }

    records = []
    summary = None

    for round_index in range(MAX_BENCHMARK_ROUNDS):

        if perf_counter() >= deadline:
            break

        seed = TARGET_SIZE * 100000 + round_index

        # Vary execution order to reduce systematic timing bias.
        order_rng = np.random.default_rng(
            BENCHMARK_ORDER_SEED + round_index
        )

        order = order_rng.permutation(
            list(arms)
        ).tolist()

        for name in order:

            if perf_counter() >= deadline:

                print(
                    "Time budget reached. "
                    "Completed trajectories have been saved.",
                    flush=True,
                )

                return summary

            model = arms[name]

            # Identical initial configuration and initial RNG
            # state for every configuration within a round.
            np.random.seed(seed)

            coords = random_cluster(
                problem_config=TARGET_PROBLEM,
                density=0.5,
                min_separation=0.8,
                seed=seed,
            )

            if model is None:

                _, energy, n_iter, accepted, runtime = (
                    bh_rec_std_clusters(
                        input_coords=coords,
                        problem_config=TARGET_PROBLEM,
                        bh_config=BENCHMARK_CONFIG,
                        tolerance=TOLERANCE,
                        target_energy=TARGET_ENERGY,
                    )
                )

            else:

                _, energy, n_iter, accepted, runtime = (
                    ml_bh_rec_std_clusters(
                        input_coords=coords,
                        model=model,
                        problem_config=TARGET_PROBLEM,
                        bh_config=BENCHMARK_CONFIG,
                        ml_config=ML_CONFIG,
                        tolerance=TOLERANCE,
                        target_energy=TARGET_ENERGY,
                    )
                )

            success = bool(
                energy <= TARGET_ENERGY + TOLERANCE
            )

            records.append({
                "configuration": name,
                "round": round_index + 1,
                "seed": seed,
                "best_energy": energy,
                "energy_gap": energy - TARGET_ENERGY,
                "iterations": n_iter,
                "accepted": accepted,
                "time_seconds": runtime,
                "target_reached": success,
            })

            summary = summarise_benchmarks(
                records,
                list(arms),
                predictive_results,
                output_dir,
            )

            status = "SUCCESS" if success else "FAILED"

            remaining = max(
                0,
                deadline - perf_counter(),
            ) / 3600

            print(
                f"Round {round_index + 1}/"
                f"{MAX_BENCHMARK_ROUNDS} | "
                f"{name:14s} | "
                f"{runtime:8.2f}s | "
                f"Iterations={n_iter:5d} | "
                f"Energy={energy:.8f} | "
                f"{status} | "
                f"Remaining={remaining:.2f}h",
                flush=True,
            )

        if summary is not None:

            print(
                summary[
                    [
                        "configuration",
                        "n_runs",
                        "success_rate",
                        "ERT_seconds",
                        "EIT",
                        "speedup_vs_standard",
                    ]
                ].to_string(index=False),
                flush=True,
            )

    return summary


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    if not Path("src/main_code/classes.py").is_file():
        raise RuntimeError(
            "Run this script from the repository root."
        )

    start = perf_counter()

    deadline = start + TIME_BUDGET_HOURS * 3600

    experiment_id = (
        "training_quantity_" + uuid4().hex[:12]
    )

    output_dir = (
        BASE_DIR
        / "parameter_tuning"
        / f"LJ{TARGET_SIZE}"
        / experiment_id
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "experiment_id": experiment_id,
        "potential": "LJ",
        "epsilon": 1,
        "sigma": 1,
        "training_sizes": TRAINING_SIZES,
        "target_size": TARGET_SIZE,
        "target_energy": TARGET_ENERGY,
        "tolerance": TOLERANCE,
        "features": FEATURES,
        "run_grid": RUN_GRID,
        "iteration_grid": ITERATION_GRID,
        "validation_runs": VALIDATION_RUNS,
        "validation_iterations": VALIDATION_ITERATIONS,
        "max_benchmark_rounds": MAX_BENCHMARK_ROUNDS,
        "benchmark_iterations": BENCHMARK_ITERATIONS,
        "max_shortlist_models": MAX_SHORTLIST_MODELS,
        "time_budget_hours": TIME_BUDGET_HOURS,
        "beta": BETA,
        "delta": DELTA,
        "restart_patience": RESTART_PATIENCE,
        "half_life": HALF_LIFE,
        "n_candidates": N_CANDIDATES,
        "selection_strategy": SELECTION_STRATEGY,
        "master_seed": MASTER_SEED,
        "validation_seed": VALIDATION_SEED,
        "benchmark_order_seed": BENCHMARK_ORDER_SEED,
        "model_parameters": MODEL_PARAMS,
        "numpy_version": np.__version__,
        "xgboost_version": xgboost.__version__,
    }

    write_json(
        output_dir / "metadata.json",
        metadata,
    )

    heading("OVERNIGHT TRAINING QUANTITY STUDY")

    print("Output directory:", output_dir)
    print("Training sizes:", TRAINING_SIZES)
    print("Target cluster:", TARGET_SIZE)
    print("Target energy:", TARGET_ENERGY)
    print("Features:", FEATURES)
    print("Time budget:", TIME_BUDGET_HOURS, "hours")

    training_data = generate_training_data()

    validation_data = generate_validation_data(
        output_dir
    )

    models, predictive_results = train_models(
        training_data,
        validation_data,
        output_dir,
    )

    selected_models = shortlist_models(
        models,
        predictive_results,
        output_dir,
    )

    # Release the large training datasets and unselected models.
    del training_data
    del validation_data
    del models

    summary = benchmark_models(
        selected_models,
        predictive_results,
        output_dir,
        deadline,
    )

    heading("OVERNIGHT STUDY COMPLETE")

    print(
        f"Total runtime: "
        f"{(perf_counter() - start) / 3600:.3f} hours"
    )

    print("\nPredictive performance:")
    print(
        predictive_results.sort_values(
            "average_precision",
            ascending=False,
        ).to_string(index=False)
    )

    if summary is not None:

        print("\nOptimisation performance:")
        print(summary.to_string(index=False))

    else:

        print(
            "\nNo complete paired optimisation rounds "
            "were obtained within the time budget."
        )

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
