from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from src.main_code.classes import LennardJones

from .config import ProblemConfig, BHConfig, MLConfig
from .ml_assisted_bh import (
    train_generalised_model,
    benchmark_ml_bh,
)


# ============================================================
# CONFIGURATION
# ============================================================

potential = LennardJones(
    epsilon=1.0,
    sigma=1.0,
)

problem_config = ProblemConfig(
    n_atoms=30,
    potential=potential,
)

bh_config = BHConfig(
    beta=1.0,
    delta=1.8,
    max_iter=100,
)

ml_config = MLConfig(
    n_pert_candidates=30,
    n_training_clusters=10,
    selection_strategy="hybrid",
    record_databank=False,
)

half_life = 3.0
n_runs = 5


# ============================================================
# DATABANK SNAPSHOT
# ============================================================

databank_dir = (
    Path("basin_hopping_data")
    / "LJ"
    / "ml_assisted_bh"
    / "XG_Boost"
    / "Generalised"
    / "5_features"
    / "Databank"
)


def databank_snapshot():
    return {
        file: (
            file.stat().st_size,
            file.stat().st_mtime_ns,
        )
        for file in databank_dir.rglob("*.csv")
    }


databank_before = databank_snapshot()


# ============================================================
# CLASSIFIER CONFIGURATION
# ============================================================

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    importance_type="total_gain",
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)


# ============================================================
# TRAIN GENERALISED MODEL
# ============================================================

model, X_train, y_train = train_generalised_model(
    model=model,
    problem_config=problem_config,
    ml_config=ml_config,
    half_life=half_life,
)


# ============================================================
# BENCHMARK MODEL
# ============================================================

df, summary = benchmark_ml_bh(
    problem_config=problem_config,
    bh_config=bh_config,
    ml_config=ml_config,
    model=model,
    n_runs=n_runs,
    experiment_name="smoke_test",
    half_life=half_life,
)


# ============================================================
# VERIFY BENCHMARK STATISTICS
# ============================================================

assert len(df) == n_runs

assert df["seed"].nunique() == n_runs

assert df["iterations"].between(
    0, bh_config.max_iter
).all()

assert (
    df["accepted_iterations"] <= df["iterations"]
).all()

assert np.isfinite(df["time_seconds"]).all()

assert (df["time_seconds"] >= 0).all()

assert np.isfinite(df["best_energy"]).all()

assert summary["n_success"] == df["target_reached"].sum()

assert summary["n_success"] + summary["n_failed"] == n_runs

assert np.isclose(
    summary["success_rate"],
    df["target_reached"].mean(),
)

assert np.isclose(
    summary["total_runtime"],
    df["time_seconds"].sum(),
)

# Verify estimated runtime per success.
if summary["n_success"] > 0:

    expected_ert = (
        df["time_seconds"].sum()
        / summary["n_success"]
    )

    assert np.isclose(
        summary["estimated_runtime_per_success"],
        expected_ert,
    )

else:

    assert np.isinf(
        summary["estimated_runtime_per_success"]
    )


# ============================================================
# VERIFY DATABANK REMAINS UNCHANGED
# ============================================================

databank_after = databank_snapshot()

assert databank_before == databank_after, (
    "Benchmark modified the training databank"
)

print("\nDatabank unchanged.")


# ============================================================
# VERIFY OUTPUT FILES
# ============================================================

file_name = (
    f"{problem_config.n_atoms}atoms_"
    f"{ml_config.n_pert_candidates}candidates_"
    f"{n_runs}runs_"
    f"{ml_config.selection_strategy}_"
    f"smoke_test_"
    f"{summary['experiment_id']}"
)

data_dir = (
    Path("basin_hopping_data")
    / "LJ"
    / "ml_assisted_bh"
    / "XG_Boost"
    / "run_times_for_global_min"
)

plots_dir = (
    Path("plots")
    / "LJ"
    / "ml_assisted_bh"
    / "XG_Boost"
    / "run_times"
)

output_files = [
    data_dir / f"{file_name}.csv",
    data_dir / f"{file_name}_summary.csv",
    plots_dir / f"{file_name}.png",
]

for file in output_files:

    assert file.is_file()
    assert file.stat().st_size > 0

    print("Verified:", file.name)


# ============================================================
# COMPLETION
# ============================================================

print("\nAll benchmark assertions passed.")