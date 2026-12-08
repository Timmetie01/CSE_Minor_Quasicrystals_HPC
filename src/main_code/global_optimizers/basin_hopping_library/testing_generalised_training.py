from xgboost import XGBClassifier

from src.main_code.classes import LennardJones

from .config import ProblemConfig, MLConfig
from .ml_assisted_bh import train_generalised_model


potential = LennardJones(epsilon=1.0, sigma=1.0)

problem_config = ProblemConfig(
    n_atoms=30,
    potential=potential,
)

ml_config = MLConfig(
    n_pert_candidates=30,
    n_training_clusters=10,
)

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

model, X_train, y_train = train_generalised_model(
    model=model,
    problem_config=problem_config,
    ml_config=ml_config,
    half_life=3.0,
)

print("\nTrained features:")
print(model.feature_names_in_)

print("\nClassification labels:")
print(model.classes_)

print("\nExample predicted probabilities:")
print(model.predict_proba(X_train.head()))

from .ml_assisted_bh import _load_generalised_training_data

training_data = _load_generalised_training_data(
    problem_config=problem_config,
    ml_config=ml_config,
    half_life=3.0,
)

weight_summary = training_data.groupby("n_atoms").agg(
    observations=("success", "size"),
    successes=("success", "sum"),
    mean_weight=("sample_weight", "mean"),
    aggregate_weight=("sample_weight", "sum"),
)

weight_summary["relative_weight"] = (
    weight_summary["aggregate_weight"]
    / weight_summary["aggregate_weight"].max()
)

print("\nCluster weighting summary:")
print(weight_summary.to_string())

# ============================================================
# TEST DYNAMIC DATASET SELECTION
# ============================================================

for target_n_atoms in [15, 30, 35]:

    test_problem_config = ProblemConfig(
        n_atoms=target_n_atoms,
        potential=potential,
    )

    test_data = _load_generalised_training_data(
        problem_config=test_problem_config,
        ml_config=ml_config,
        half_life=3.0,
    )

    selected_sizes = sorted(
        test_data["n_atoms"].unique().tolist()
    )

    print(f"\nTarget cluster: LJ{target_n_atoms}")
    print("Selected cluster sizes:", selected_sizes)
    print("Number of cluster datasets:", len(selected_sizes))
    print("Total observations:", len(test_data))
    print("Mean sample weight:", test_data["sample_weight"].mean())

    from pathlib import Path
import numpy as np
import pandas as pd

from .config import BHConfig
from .feature_extraction import random_cluster
from .ml_assisted_bh import ml_basin_hopping_opt


# ============================================================
# TEST ML-ASSISTED BASIN HOPPING
# ============================================================

np.random.seed(42)

bh_config = BHConfig(
    beta=1.0,
    delta=1.8,
    max_iter=100,
)

initial_coords = random_cluster(
    problem_config=problem_config,
    density=0.5,
    min_separation=0.8,
    seed=42,
)

databank_dir = (
    Path("basin_hopping_data")
    / "LJ"
    / "ml_assisted_bh"
    / "XG_Boost"
    / "Generalised"
    / "5_features"
    / "Databank"
    / "LJ30"
)

existing_files = set(databank_dir.glob("run_*.csv"))

(
    best_coords,
    best_energy,
    n_iter,
    n_accepted,
    time_to_best,
    total_time,
) = ml_basin_hopping_opt(
    input_coords=initial_coords,
    model=model,
    problem_config=problem_config,
    bh_config=bh_config,
    ml_config=ml_config,
    timed=True,
)

print("\nML-assisted basin hopping complete")
print("Best energy:", best_energy)
print("Iterations:", n_iter)
print("Accepted moves:", n_accepted)
print("Time to best:", time_to_best)
print("Total time:", total_time)


# ============================================================
# VERIFY NEW DATABANK OBSERVATIONS
# ============================================================

new_files = (
    set(databank_dir.glob("run_*.csv"))
    - existing_files
)

assert len(new_files) == 1

new_file = next(iter(new_files))
df = pd.read_csv(new_file)

assert len(df) == n_iter == 100
assert df["n_atoms"].eq(30).all()
assert df["accepted"].sum() == n_accepted
assert df["iteration"].tolist() == list(range(1, 101))
assert df["run_id"].nunique() == 1

assert np.array_equal(
    df["success"].to_numpy(),
    (df["delta_energy"] < -1e-5).astype(int).to_numpy(),
)

print("\nDatabank verification")
print("New trajectory:", new_file.name)
print("Recorded observations:", len(df))
print("Successful perturbations:", df["success"].sum())
print("Accepted perturbations:", df["accepted"].sum())
print("Rejected perturbations:", len(df) - df["accepted"].sum())

print("\nAll trajectory assertions passed.")

# ============================================================
# TEST SEQUENTIAL GENERALISED LEARNING
# ============================================================

next_problem_config = ProblemConfig(
    n_atoms=31,
    potential=potential,
)

next_training_data = _load_generalised_training_data(
    problem_config=next_problem_config,
    ml_config=ml_config,
    half_life=3.0,
)

selected_sizes = sorted(
    next_training_data["n_atoms"].unique().tolist()
)

print("\nSequential learning verification")
print("Target cluster: LJ31")
print("Selected cluster sizes:", selected_sizes)

print("\nObservations per cluster:")
print(next_training_data.groupby("n_atoms").size())

assert selected_sizes == list(range(21, 31))

assert next_training_data["n_atoms"].eq(30).sum() == 100

assert np.isclose(
    next_training_data["sample_weight"].mean(),
    1.0,
)

# Train a fresh classifier.
next_model = XGBClassifier(**model.get_params())

next_model, X_next_train, y_next_train = (
    train_generalised_model(
        model=next_model,
        problem_config=next_problem_config,
        ml_config=ml_config,
        half_life=3.0,
    )
)

print("\nSequential learning test passed.")