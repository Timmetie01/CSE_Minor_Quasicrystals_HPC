
from pathlib import Path

import numpy as np
import pandas as pd

from src.main_code.classes import LennardJones

from .config import ProblemConfig

from .feature_extraction import FEATURE_NAMES_XGB_LJ

from .basin_hopping import (
    training_iteration_budget,
    _save_standard_bh_databank_run,
)


# ============================================================
# CONFIGURATION
# ============================================================

min_n_atoms = 10
max_n_atoms = 29
n_bh_runs = 10

potential = LennardJones(
    epsilon=1.0,
    sigma=1.0,
)

source_dir = (
    Path("basin_hopping_data")
    / "LJ"
    / "ml_assisted_bh"
    / "training_datasets"
)

databank_dir = (
    Path("basin_hopping_data")
    / "LJ"
    / "ml_assisted_bh"
    / "XG_Boost"
    / "Generalised"
    / "5_features"
    / "Databank"
)

feature_names = FEATURE_NAMES_XGB_LJ

if len(feature_names) != 5:
    raise ValueError(
        "The XGBoost baseline must contain five features"
    )

required_columns = [
    *feature_names,
    "energy_after_optimization",
    "delta_energy",
    "success",
    "best_energy_before",
    "iteration",
    "run_id",
    "accepted",
]

total_observations = 0
total_runs = 0
skipped_runs = 0


# ============================================================
# IMPORT HISTORICAL STANDARD BH DATASETS
# ============================================================

for n_atoms in range(min_n_atoms, max_n_atoms + 1):

    problem_config = ProblemConfig(
        n_atoms=n_atoms,
        potential=potential,
    )

    max_iter = training_iteration_budget(n_atoms)

    source_file = source_dir / (
        f"ml_bh_{n_atoms}atoms_"
        f"{n_bh_runs}runs_{max_iter}_iter.csv"
    )

    df = pd.read_csv(
        source_file,
        usecols=required_columns,
    )

    # ========================================================
    # VALIDATE SOURCE DATA
    # ========================================================

    if len(df) != n_bh_runs * max_iter:
        raise ValueError(
            f"Invalid dataset size for LJ{n_atoms}"
        )

    if not df["success"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid success labels for LJ{n_atoms}"
        )

    if not np.isfinite(
        df[feature_names].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Non-finite features for LJ{n_atoms}"
        )

    if df.duplicated(["run_id", "iteration"]).any():
        raise ValueError(
            f"Duplicate observations for LJ{n_atoms}"
        )

    run_sizes = df.groupby("run_id").size()

    if (
        len(run_sizes) != n_bh_runs
        or not (run_sizes == max_iter).all()
    ):
        raise ValueError(
            f"Incomplete trajectories for LJ{n_atoms}"
        )

    if not df["iteration"].between(1, max_iter).all():
        raise ValueError(
            f"Invalid iteration numbers for LJ{n_atoms}"
        )

    cluster_runs = 0
    cluster_observations = 0

    # ========================================================
    # SAVE EACH INDEPENDENT TRAJECTORY
    # ========================================================

    for original_run_id, run_df in df.groupby("run_id"):

        run_df = run_df.sort_values("iteration")

        # Deterministic identifier for historical observations.
        run_id = (
            f"standard_{source_file.stem}_"
            f"{original_run_id}"
        )

        output_file = (
            databank_dir
            / f"LJ{n_atoms}"
            / f"run_{run_id}.csv"
        )

        # Prevent repeated imports of historical trajectories.
        if output_file.exists():

            skipped_runs += 1
            continue

        observations = run_df.to_dict(
            orient="records"
        )

        _save_standard_bh_databank_run(
            observations=observations,
            problem_config=problem_config,
            run_id=run_id,
        )

        cluster_runs += 1
        cluster_observations += len(observations)

    total_runs += cluster_runs
    total_observations += cluster_observations

    print(
        f"LJ{n_atoms} | "
        f"Imported runs: {cluster_runs} | "
        f"Imported observations: {cluster_observations}"
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("DATABANK BOOTSTRAPPING COMPLETE")
print("=" * 60)

print(f"Imported trajectories: {total_runs}")
print(f"Imported observations: {total_observations}")
print(f"Previously imported trajectories: {skipped_runs}")
print(f"Databank directory: {databank_dir}")
