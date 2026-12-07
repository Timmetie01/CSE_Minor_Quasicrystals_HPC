import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
)
from xgboost import XGBClassifier

from src.main_code.classes import LennardJones

from .config import ProblemConfig, BHConfig, MLConfig
from .feature_extraction import (
    random_cluster,
    LJ_GLOBAL_MINIMA,
)
from .ml_assisted_bh import (
    _load_generalised_training_data,
    ml_bh_rec_std_clusters,
)


# ============================================================
# CONFIGURATION
# ============================================================

n_atoms = 30
n_runs = 50
tolerance = 1e-5

selected_features = [
    "coordination_before",
    "radial_displacement",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "local_distance_std_before",
]

problem_config = ProblemConfig(
    n_atoms=n_atoms,
    potential=LennardJones(
        epsilon=1.0,
        sigma=1.0,
    ),
)

bh_config = BHConfig(
    beta=5.0,
    delta=3.5,
    max_iter=20000,
)

ml_config = MLConfig(
    n_pert_candidates=40,
)

target_energy = LJ_GLOBAL_MINIMA[n_atoms]

output_dir = Path(
    "basin_hopping_data/LJ/ml_assisted_bh/"
    "XG_Boost/Generalised/5 feature"
)

output_dir.mkdir(parents=True, exist_ok=True)

file_name = (
    f"{n_atoms}atoms_"
    f"{ml_config.n_pert_candidates}candidates_"
    f"{n_runs}runs_5features_hybrid"
)


# ============================================================
# LOAD GENERALISED TRAINING DATA
# ============================================================

training_data, validation_data = (
    _load_generalised_training_data(
        problem_config=problem_config,
        n_bh_runs=10,
        window_size=10,
        half_life=3.0,
        test_size=0.2,
        random_state=42,
    )
)

X_train = training_data[selected_features]
y_train = training_data["success"].astype(int)

X_test = validation_data[selected_features]
y_test = validation_data["success"].astype(int)

sample_weights = training_data["sample_weight"]


# ============================================================
# TRAIN FIVE-FEATURE XGBOOST CLASSIFIER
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

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights,
)

# Single-threaded prediction during basin hopping.
model.set_params(n_jobs=1)


# ============================================================
# VALIDATE CLASSIFIER
# ============================================================

probabilities = model.predict_proba(X_test)[:, 1]

ap = average_precision_score(
    y_test,
    probabilities,
)

auc = roc_auc_score(
    y_test,
    probabilities,
)

loss = log_loss(
    y_test,
    probabilities,
)

print("\nFIVE-FEATURE GENERALISED XGBOOST MODEL")
print("=" * 70)

print(f"Training observations: {len(X_train)}")
print(f"Validation observations: {len(X_test)}")
print(f"Number of features: {len(selected_features)}")
print(f"Average precision: {ap:.6f}")
print(f"ROC AUC: {auc:.6f}")
print(f"Log loss: {loss:.6f}")

print("\nSelected features:")

for feature in selected_features:
    print(f"  - {feature}")

# Save feature names and their fitted importance scores.
pd.DataFrame({
    "feature": selected_features,
    "importance": model.feature_importances_,
}).to_csv(
    output_dir / f"{file_name}_features.csv",
    index=False,
)


# ============================================================
# BENCHMARK ML-ASSISTED BASIN HOPPING
# ============================================================

records = []

print("\n" + "=" * 70)
print("LJ30 — FIVE-FEATURE GENERALISED XGBOOST")
print("=" * 70)

for i in range(n_runs):

    # Identical seeds to previous benchmarks.
    seed = n_atoms * 1000 * n_runs + i

    np.random.seed(seed)

    initial_coords = random_cluster(
        problem_config=problem_config,
        density=0.5,
        min_separation=0.8,
        seed=seed,
    )

    _, best_energy, n_iter, n_accepted, total_time = (
        ml_bh_rec_std_clusters(
            input_coords=initial_coords,
            model=model,
            problem_config=problem_config,
            bh_config=bh_config,
            ml_config=ml_config,
            tolerance=tolerance,
            target_energy=target_energy,
        )
    )

    target_reached = (
        best_energy <= target_energy + tolerance
    )

    records.append({
        "run_id": i,
        "seed": seed,
        "best_energy": best_energy,
        "iterations": n_iter,
        "accepted_iterations": n_accepted,
        "time_seconds": total_time,
        "target_reached": target_reached,
        "target_energy": target_energy,
        "max_iter": bh_config.max_iter,
        "beta": bh_config.beta,
        "delta": bh_config.delta,
        "tolerance": tolerance,
        "n_pert_candidates": ml_config.n_pert_candidates,
        "n_features": len(selected_features),
    })

    # Checkpoint after every completed run.
    df = pd.DataFrame(records)

    df.to_csv(
        output_dir / f"{file_name}.csv",
        index=False,
    )

    status = (
        "Success" if target_reached else "Failed"
    )

    print(
        f"LJ{n_atoms} | "
        f"Run {i + 1}/{n_runs} | "
        f"Time: {total_time:.4f}s | "
        f"Iterations: {n_iter} | "
        f"Best energy: {best_energy:.8f} | "
        f"{status}",
        flush=True,
    )


# ============================================================
# BENCHMARK STATISTICS
# ============================================================

successful_runs = df[df["target_reached"]]
unsuccessful_runs = df[~df["target_reached"]]

n_success = len(successful_runs)
success_rate = n_success / n_runs

mean_runtime = df["time_seconds"].mean()
median_runtime = df["time_seconds"].median()
std_runtime = df["time_seconds"].std()

mean_iterations = df["iterations"].mean()
median_iterations = df["iterations"].median()

total_iterations = df["iterations"].sum()
total_runtime = df["time_seconds"].sum()

if total_iterations > 0:

    time_per_iteration_ms = (
        1000 * total_runtime / total_iterations
    )

    acceptance_rate = (
        df["accepted_iterations"].sum()
        / total_iterations
    )

else:

    time_per_iteration_ms = np.nan
    acceptance_rate = np.nan

if n_success > 0:

    estimated_runtime_per_success = (
        total_runtime / n_success
    )

else:

    estimated_runtime_per_success = np.inf


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = pd.DataFrame([{
    "n_atoms": n_atoms,
    "n_runs": n_runs,
    "n_candidates": ml_config.n_pert_candidates,
    "n_features": len(selected_features),
    "successful_runs": n_success,
    "success_rate": success_rate,
    "mean_runtime": mean_runtime,
    "median_runtime": median_runtime,
    "std_runtime": std_runtime,
    "mean_iterations": mean_iterations,
    "median_iterations": median_iterations,
    "time_per_iteration_ms": time_per_iteration_ms,
    "acceptance_rate": acceptance_rate,
    "estimated_runtime_per_success":
        estimated_runtime_per_success,
    "average_precision": ap,
    "roc_auc": auc,
    "log_loss": loss,
}])

summary.to_csv(
    output_dir / f"{file_name}_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("BENCHMARK SUMMARY")
print("=" * 70)

print(f"Successful runs: {n_success}/{n_runs}")
print(f"Success rate: {success_rate:.2%}")
print(f"Mean runtime: {mean_runtime:.4f}s")
print(f"Median runtime: {median_runtime:.4f}s")
print(f"Runtime standard deviation: {std_runtime:.4f}s")
print(f"Mean iterations: {mean_iterations:.2f}")
print(f"Median iterations: {median_iterations:.2f}")
print(f"Time per iteration: {time_per_iteration_ms:.4f}ms")
print(f"Acceptance rate: {acceptance_rate:.2%}")

print(
    f"Estimated runtime per success: "
    f"{estimated_runtime_per_success:.4f}s"
)


# ============================================================
# RUNTIME HISTOGRAM
# ============================================================

bins = np.histogram_bin_edges(
    df["time_seconds"],
    bins="auto",
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.hist(
    [
        successful_runs["time_seconds"].to_numpy(),
        unsuccessful_runs["time_seconds"].to_numpy(),
    ],
    bins=bins,
    stacked=True,
    color=["steelblue", "salmon"],
    edgecolor="white",
    label=["Successful runs", "Unsuccessful runs"],
)

ax.axvline(
    mean_runtime,
    color="darkred",
    linestyle="--",
    linewidth=1.5,
    label=f"Mean runtime: {mean_runtime:.2f}s",
)

ax.axvline(
    median_runtime,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label=f"Median runtime: {median_runtime:.2f}s",
)

ax.set_title(
    f"LJ{n_atoms} — Generalised XGBoost-Assisted BH\n"
    f"5 features | k={ml_config.n_pert_candidates} | "
    f"Success rate: {success_rate:.1%}"
)

ax.set_xlabel("Total runtime (seconds)")
ax.set_ylabel("Number of runs")

ax.legend(
    frameon=False,
    fontsize=8,
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# ============================================================
# COMPACT FEATURE LIST BESIDE HISTOGRAM
# ============================================================

feature_text = "Selected features\n\n"

feature_text += "\n".join(
    f"{i + 1}. {feature}"
    for i, feature in enumerate(selected_features)
)

fig.text(
    0.72,
    0.82,
    feature_text,
    fontsize=7,
    verticalalignment="top",
    horizontalalignment="left",
    linespacing=1.6,
)

# Reserve space on the right for the feature list.
fig.tight_layout(
    rect=[0, 0, 0.70, 1],
)

fig.savefig(
    output_dir / f"{file_name}.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print(f"\nResults saved to: {output_dir}")