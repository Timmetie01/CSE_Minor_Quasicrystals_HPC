"""Analyse recorded cyclic layered basin-hopping experiments.

Save beside layered_basin_hopping.py and run from the repository root:

    python -m src.main_code.global_optimizers.basin_hopping_library.analyse_layered_lj98

By default, analyse the newest run under basin_hopping_data/layered_basin_hopping/LJ98.
To analyse a different run, supply its directory or perturbations.csv path.
Dependencies: numpy, pandas, matplotlib. No optimiser or ML model is loaded.
Outputs are descriptive CSV tables, PNG figures and a text report in a new
analysis directory. Original experiment data is never modified.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAYERS = ("surface", "intermediate", "core")
COLORS = dict(zip(LAYERS, ("#16836b", "#386cb0", "#c47720")))
MAG_EDGES = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
COS_EDGES = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.7071067811865476, 1]
EPS = 1e-5
REQUIRED = ["iteration", "layer", "patience", "atom_indices", "n_perturbed_atoms",
            "displacement_magnitudes", "radial_cosines", "energy_before",
            "energy_after_optimization", "delta_energy", "success", "accepted",
            "new_global_best", "phase_best_energy", "best_energy", "stagnation",
            "switch_layer", "relaxation_time"]


def load_records(path):
    """Read and validate the actual runner's CSV schema; derive proposal features.

    One row remains one attempted perturbation, never one atom. Mean/max
    magnitude, mean radial cosine, inward fraction and RMS displacement are
    proposal-level summaries of the original JSON lists. Undefined radial
    cosines (atom exactly at centre) are excluded from directional summaries.
    Also reconstruct current energy, global-record improvement and phase IDs.
    The function raises a clear error for corrupt or inconsistent input.
    """
    df = pd.read_csv(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No completed perturbations to analyse.")
    for col in ("success", "accepted", "new_global_best", "switch_layer"):
        parsed = df[col].astype(str).str.lower().map({"true": True, "false": False,
                                                    "1": True, "0": False})
        if parsed.isna().any():
            raise ValueError(f"Invalid boolean in {col}")
        df[col] = parsed.astype(bool)
    numeric = ["iteration", "patience", "n_perturbed_atoms", "energy_before",
               "energy_after_optimization", "delta_energy", "phase_best_energy",
               "best_energy", "stagnation", "relaxation_time"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric records; inspect the original CSV.")
    if not np.array_equal(df.iteration, np.arange(1, len(df) + 1)):
        raise ValueError("Iterations must be consecutive and start at 1.")
    if not df.layer.isin(LAYERS).all() or not df.n_perturbed_atoms.isin(range(1, 6)).all():
        raise ValueError("Invalid layer or number of perturbed atoms.")
    if (df.relaxation_time < 0).any():
        raise ValueError("Negative relaxation time.")
    if not np.allclose(df.delta_energy, df.energy_after_optimization - df.energy_before,
                       rtol=1e-9, atol=1e-8):
        raise ValueError("Recorded energy changes are inconsistent.")
    if not np.array_equal(df.success, df.delta_energy < -EPS):
        raise ValueError("Success labels do not match delta_energy < -1e-5.")
    if (df.success & ~df.accepted).any():
        raise ValueError("A downhill successful move was rejected.")
    if (df.layer.eq("surface") & (df.accepted != (df.delta_energy < 0))).any():
        raise ValueError("Surface acceptance does not match the greedy rule.")
    df["current_energy"] = np.where(df.accepted, df.energy_after_optimization, df.energy_before)
    if not np.allclose(df.current_energy.iloc[:-1], df.energy_before.iloc[1:],
                       rtol=1e-10, atol=1e-7):
        raise ValueError("Energy continuity broken: check for missing records or restarts.")
    # The initial relaxed energy is available even without a summary file.
    initial = float(df.energy_before.iloc[0])
    previous_best = np.r_[initial, df.best_energy.to_numpy()[:-1]]
    expected_best = np.minimum(previous_best, df.current_energy)
    if not np.allclose(df.best_energy, expected_best, rtol=1e-10, atol=1e-7):
        raise ValueError("Global-best energies are inconsistent.")
    df["record_gain"] = np.maximum(0, previous_best - df.best_energy)
    df["downhill_gain"] = np.maximum(0, -df.delta_energy)
    df["uphill_accepted"] = df.accepted & (df.delta_energy > 0)
    df["phase"] = df.switch_layer.shift(fill_value=False).cumsum() + 1
    df["phase_iteration"] = df.groupby("phase").cumcount() + 1
    df["cumulative_relaxation_time"] = df.relaxation_time.cumsum()

    summaries = []
    for row in df.itertuples(index=False):
        indices = json.loads(row.atom_indices)
        magnitudes = np.asarray(json.loads(row.displacement_magnitudes), dtype=float)
        cosines = np.asarray(json.loads(row.radial_cosines), dtype=float)  # null -> nan
        k = int(row.n_perturbed_atoms)
        if not (len(indices) == len(magnitudes) == len(cosines) == k and len(set(indices)) == k):
            raise ValueError(f"Invalid proposal lists at iteration {row.iteration}")
        if not np.isfinite(magnitudes).all() or np.any((magnitudes < 0.5 - 1e-9) | (magnitudes > 4 + 1e-9)):
            raise ValueError(f"Magnitude outside [0.5,4] at iteration {row.iteration}")
        valid = np.isfinite(cosines)
        u = cosines[valid]
        if np.any(np.abs(u) > 1 + 1e-9) or (row.layer == "surface" and np.any(u > 1/np.sqrt(2) + 1e-9)):
            raise ValueError(f"Invalid radial cosine at iteration {row.iteration}")
        summaries.append({"mean_magnitude": magnitudes.mean(), "max_magnitude": magnitudes.max(),
                          "rms_magnitude": np.sqrt(np.mean(magnitudes**2)),
                          "total_squared_displacement": np.sum(magnitudes**2),
                          "mean_cosine": u.mean() if len(u) else np.nan,
                          "inward_fraction": (u < 0).mean() if len(u) else np.nan,
                          "mean_radial_displacement": np.mean(magnitudes[valid] * u) if len(u) else np.nan})
    df = pd.concat([df, pd.DataFrame(summaries, index=df.index)], axis=1)
    df["magnitude_bin"] = pd.cut(df.mean_magnitude, MAG_EDGES, include_lowest=True)
    df["cosine_bin"] = pd.cut(df.mean_cosine, COS_EDGES, include_lowest=True)
    # Relative progress within the patience window, not the age of the phase.
    # Use the preceding counter, since the current outcome may reset it.
    df["stagnation_before"] = df.groupby("phase").stagnation.shift(fill_value=0)
    df["patience_fraction"] = df.stagnation_before / df.patience
    df["patience_bin"] = pd.cut(df.patience_fraction, [0, .25, .5, .75, 1], include_lowest=True)
    # Stratify by pre-move energy within each layer to reduce, not eliminate,
    # confounding from comparing proposals in very different basins.
    df["energy_stratum"] = df.groupby("layer").energy_before.transform(
        lambda x: pd.qcut(x, 4, labels=False, duplicates="drop"))
    return df


def summarise(df, keys):
    """Aggregate outcomes by proposal/phase attributes without duplicating rows.

    Success = delta_energy < -1e-5. A global record is a separate outcome.
    Energy gain is reported only for successful proposals as well as cumulative
    global-record gain per measured relaxation second. Medians and quantiles
    are preferred over the mean delta energy, which can be dominated by overlap
    outliers. Rates describe these records, not independent Bernoulli trials.
    """
    grouped = df.groupby(keys, observed=True, dropna=True, sort=True)
    result = grouped.agg(
        attempts=("iteration", "size"), successes=("success", "sum"),
        accepted=("accepted", "sum"), uphill_accepted=("uphill_accepted", "sum"),
        global_records=("new_global_best", "sum"),
        record_gain=("record_gain", "sum"),
        median_delta_energy=("delta_energy", "median"),
        delta_energy_q10=("delta_energy", lambda x: x.quantile(.1)),
        delta_energy_q90=("delta_energy", lambda x: x.quantile(.9)),
        relaxation_seconds=("relaxation_time", "sum"),
        median_relaxation_ms=("relaxation_time", lambda x: 1000*x.median()),
        p90_relaxation_ms=("relaxation_time", lambda x: 1000*x.quantile(.9)),
    )
    result["median_success_gain"] = df[df.success].groupby(keys, observed=True, dropna=True).downhill_gain.median()
    result["total_success_gain"] = df[df.success].groupby(keys, observed=True, dropna=True).downhill_gain.sum()
    result["total_success_gain"] = result.total_success_gain.fillna(0)
    for name, count in [("success_rate", "successes"), ("acceptance_rate", "accepted"),
                        ("global_record_rate", "global_records"), ("uphill_accept_rate", "uphill_accepted")]:
        result[name] = result[count] / result.attempts
    seconds = result.relaxation_seconds.replace(0, np.nan)
    result["successes_per_relaxation_second"] = result.successes / seconds
    result["record_gain_per_relaxation_second"] = result.record_gain / seconds
    result["downhill_gain_per_relaxation_second"] = result.total_success_gain / seconds
    return result.reset_index()


def plot_lines(table, x, metrics, filename, xlabel, min_count, *, categorical=False):
    """Plot layer-specific conditional statistics, masking small sample cells.

    Counts are always shown in the bottom panel, including sparse cells.
    Rates are proportions (0..1); times are milliseconds. Missing cells are
    left blank instead of interpreted as zero success.
    """
    fig, axes = plt.subplots(len(metrics)+1, 1, figsize=(10, 3.0*(len(metrics)+1)), sharex=True)
    xs = sorted(table[x].dropna().unique())
    labels = [str(v) for v in xs]
    for layer in LAYERS:
        sub = table[table.layer.eq(layer)].set_index(x).reindex(xs)
        xx = np.arange(len(xs)) if categorical else np.asarray(xs, dtype=float)
        for ax, (metric, ylabel) in zip(axes, metrics):
            values = sub[metric].where(sub.attempts >= min_count)
            if metric.endswith("_rate"):
                values = 100*values
            ax.plot(xx, values, "o-", label=layer, color=COLORS[layer])
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.22)
        axes[-1].plot(xx, sub.attempts.fillna(0), "o-", color=COLORS[layer])
    axes[0].legend(loc="best")
    axes[-1].set_ylabel("Attempts")
    axes[-1].set_xlabel(xlabel)
    if categorical:
        axes[-1].set_xticks(np.arange(len(xs)), labels, rotation=35, ha="right")
    else:
        axes[-1].set_xticks(xs)
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(df, output, min_count, *, direction=False):
    """Draw conditional success rates and counts for each layer.

    The K x mean magnitude plot uses every attempt once. The angle x magnitude
    plot uses only K=1 moves, so an energy outcome belongs to one displacement.
    Low-count cells are masked but their counts remain visible. Common colour
    scales make layers directly comparable.
    """
    x = "magnitude_bin"
    y = "cosine_bin" if direction else "n_perturbed_atoms"
    work = df[df.n_perturbed_atoms.eq(1)] if direction else df
    xlevels = list(df[x].cat.categories)
    ylevels = list(df[y].cat.categories) if direction else list(range(1, 6))
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    tables = []
    for i, layer in enumerate(LAYERS):
        sub = work[work.layer.eq(layer)]
        tab = summarise(sub, [y, x])
        tab.insert(0, "layer", layer)
        tables.append(tab)
        rate = tab.pivot(index=y, columns=x, values="success_rate").reindex(index=ylevels, columns=xlevels)
        count = tab.pivot(index=y, columns=x, values="attempts").reindex(index=ylevels, columns=xlevels).fillna(0)
        a = axes[i, 0].imshow(np.ma.masked_invalid(rate.where(count >= min_count).to_numpy()*100),
                              aspect="auto", vmin=0, vmax=100, cmap="viridis")
        b = axes[i, 1].imshow(count.to_numpy(), aspect="auto", cmap="Blues")
        for r in range(len(ylevels)):
            for c in range(len(xlevels)):
                n = count.iloc[r, c]
                value = rate.iloc[r, c]
                if n >= min_count:
                    axes[i, 0].text(c, r, f"{100*value:.0f}", ha="center", va="center", fontsize=8,
                                    color="black" if value > .55 else "white")
                if n:
                    axes[i, 1].text(c, r, str(int(n)), ha="center", va="center", fontsize=8,
                                    color="white" if n > .55*max(1, count.to_numpy().max()) else "black")
        for ax in axes[i]:
            ax.set_xticks(range(len(xlevels)), [str(v) for v in xlevels], rotation=40, ha="right", fontsize=8)
            ax.set_yticks(range(len(ylevels)), [str(v) for v in ylevels], fontsize=8)
            ax.set_ylabel("Radial cosine" if direction else "Atoms perturbed")
            ax.set_xlabel("Displacement magnitude" if direction else "Mean displacement magnitude")
        axes[i, 0].set_title(f"{layer.capitalize()} — success % (n ≥ {min_count})")
        axes[i, 1].set_title(f"{layer.capitalize()} — number of attempts")
        fig.colorbar(a, ax=axes[i, 0], shrink=.7)
        fig.colorbar(b, ax=axes[i, 1], shrink=.7)
    name = "single_atom_direction_magnitude" if direction else "count_magnitude"
    fig.savefig(output / f"{name}.png", dpi=160)
    plt.close(fig)
    pd.concat(tables, ignore_index=True).to_csv(output / f"{name}.csv", index=False)


def main():
    """Locate a run, generate all analysis tables/figures and print key results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Run directory or perturbations.csv (default: newest LJ98 run)")
    parser.add_argument("--min-count", type=int, default=30, help="Minimum attempts per plotted group (default: 30)")
    args = parser.parse_args()
    if args.min_count < 1:
        parser.error("--min-count must be positive")
    if args.run is None:
        root = Path(__file__).resolve().parents[4]
        runs = sorted((root / "basin_hopping_data/layered_basin_hopping/LJ98").glob("*/perturbations.csv"))
        if not runs:
            parser.error("No LJ98 records found. Supply the run directory or CSV path explicitly.")
        path = runs[-1]
    else:
        path = args.run / "perturbations.csv" if args.run.is_dir() else args.run
    path = path.resolve()
    df = load_records(path)
    settings_path = path.parent / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    target = float(settings.get("target_energy", -543.665361))
    tolerance = float(settings.get("tolerance", EPS))
    output = path.parent / ("analysis_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir()
    print(f"Analysing {len(df):,} attempts from {path}\nOutput: {output}", flush=True)

    # 1. Save conditional summary tables. Single-atom directional and magnitude
    # statistics are deliberately kept separate from multi-atom proposal averages.
    single = df[df.n_perturbed_atoms.eq(1)]
    tables = {
        "by_layer": (df, ["layer"]),
        "by_atom_count": (df, ["layer", "n_perturbed_atoms"]),
        "by_mean_magnitude": (df, ["layer", "magnitude_bin"]),
        "by_count_and_magnitude": (df, ["layer", "n_perturbed_atoms", "magnitude_bin"]),
        "single_atom_magnitude": (single, ["layer", "magnitude_bin"]),
        "single_atom_direction": (single, ["layer", "cosine_bin"]),
        "multi_atom_inward_fraction": (df[df.n_perturbed_atoms.gt(1)], ["layer", "inward_fraction"]),
        "by_patience_progress": (df, ["layer", "patience_bin"]),
        "by_energy_stratum_and_count": (df, ["layer", "energy_stratum", "n_perturbed_atoms"]),
    }
    results = {}
    for name, (subset, keys) in tables.items():
        results[name] = summarise(subset, keys)
        results[name].to_csv(output / f"{name}.csv", index=False)
    # Keep one phase per row; the last phase may be censored by early termination.
    phases = df.groupby("phase").agg(layer=("layer", "first"), start_iteration=("iteration", "first"),
                                    end_iteration=("iteration", "last"), attempts=("iteration", "size"),
                                    patience=("patience", "first"), start_energy=("energy_before", "first"),
                                    end_energy=("current_energy", "last"), phase_best=("phase_best_energy", "last"),
                                    successes=("success", "sum"), global_records=("new_global_best", "sum"),
                                    record_gain=("record_gain", "sum"), seconds=("relaxation_time", "sum"),
                                    patience_reached=("switch_layer", "last"))
    phases["phase_gain"] = phases.start_energy - phases.phase_best
    phases["success_rate"] = phases.successes / phases.attempts
    phases.to_csv(output / "phases.csv")

    # 2. Search trajectory, including current accepted energy vs global best.
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2, 1.5, .5]})
    axes[0].plot(df.iteration, df.current_energy, alpha=.55, lw=.7, label="Current accepted energy")
    axes[0].plot(df.iteration, df.best_energy, lw=1.5, label="Global best")
    axes[0].axhline(target, ls="--", color="black", label="LJ98 target")
    axes[0].set_ylabel("Energy")
    axes[0].legend()
    gap = df.best_energy - target
    axes[1].plot(df.iteration, gap.clip(lower=tolerance/10), lw=1.2)
    axes[1].set_yscale("log")
    axes[1].axhline(tolerance, ls="--", color="black", label="Target tolerance")
    axes[1].set_ylabel("Global energy gap (log)")
    axes[1].legend()
    for i, layer in enumerate(LAYERS):
        sub = df[df.layer.eq(layer)]
        axes[2].scatter(sub.iteration, np.full(len(sub), i), s=2, color=COLORS[layer])
    axes[2].set_yticks(range(3), LAYERS)
    axes[2].set_xlabel("Attempted BH iteration")
    for ax in axes[:2]: ax.grid(alpha=.2)
    fig.savefig(output / "01_convergence.png", dpi=160)
    plt.close(fig)

    # 3. Overall rates, count and time by layer.
    layer_table = results["by_layer"].set_index("layer").reindex(LAYERS).fillna(0)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    xx = np.arange(3)
    axes[0,0].bar(xx-.18, 100*layer_table.success_rate, .36, label="Success")
    axes[0,0].bar(xx+.18, 100*layer_table.acceptance_rate, .36, label="Acceptance")
    axes[0,0].set_ylabel("Rate (%)"); axes[0,0].legend()
    axes[0,1].bar(xx, layer_table.attempts, color=list(COLORS.values())); axes[0,1].set_ylabel("Attempts")
    axes[1,0].bar(xx, layer_table.global_records, color=list(COLORS.values())); axes[1,0].set_ylabel("Global-record moves")
    axes[1,1].bar(xx, layer_table.record_gain_per_relaxation_second, color=list(COLORS.values())); axes[1,1].set_ylabel("Record energy gain / relaxation s")
    for ax in axes.flat: ax.set_xticks(xx, LAYERS); ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "02_layer_performance.png", dpi=160); plt.close(fig)

    # 4. Conditional plots: success, size of successful gain, relaxation time.
    metrics = [("success_rate", "Success (%)"), ("median_success_gain", "Median successful gain"),
               ("median_relaxation_ms", "Median relaxation (ms)")]
    plot_lines(results["by_atom_count"], "n_perturbed_atoms", metrics, output / "03_atom_count.png", "Number of perturbed atoms", args.min_count)
    plot_lines(results["by_mean_magnitude"], "magnitude_bin", metrics, output / "04_mean_magnitude.png", "Mean proposal magnitude", args.min_count, categorical=True)
    if len(single):
        plot_lines(results["single_atom_magnitude"], "magnitude_bin", metrics, output / "05_single_atom_magnitude.png", "Single-atom displacement magnitude", args.min_count, categorical=True)
        plot_lines(results["single_atom_direction"], "cosine_bin", metrics, output / "06_single_atom_direction.png", "Radial cosine (−1 inward, +1 outward)", args.min_count, categorical=True)
    plot_heatmaps(df, output, args.min_count)
    if len(single): plot_heatmaps(df, output, args.min_count, direction=True)

    # 5. Phase behaviour and whether stagnation predicts useful perturbations.
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for layer in LAYERS:
        sub = phases[phases.layer.eq(layer)]
        axes[0].scatter(sub.index, sub.attempts, color=COLORS[layer], label=layer, s=15)
        axes[1].scatter(sub.index, sub.phase_gain, color=COLORS[layer], s=15)
    axes[0].set_ylabel("Attempts in phase"); axes[0].legend()
    axes[1].set_ylabel("Phase-best energy gain"); axes[1].set_xlabel("Phase index")
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(output / "07_phases.png", dpi=160); plt.close(fig)
    plot_lines(results["by_patience_progress"], "patience_bin", [("success_rate", "Success (%)"), ("global_record_rate", "Global record (%)")],
               output / "08_patience.png", "Pre-move fraction of patience exhausted", args.min_count, categorical=True)

    # 6. Outlier diagnostics. Do not delete extreme energy changes: they may
    # represent failed local relaxation or very disruptive proposals.
    df.nlargest(min(50, len(df)), "delta_energy")[REQUIRED].to_csv(output / "largest_uphill_changes.csv", index=False)
    df.nsmallest(min(50, len(df)), "delta_energy")[REQUIRED].to_csv(output / "largest_downhill_changes.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for layer in LAYERS:
        sub = df[df.layer.eq(layer)].delta_energy.to_numpy()
        if len(sub):
            # Signed log1p exposes both large uphill outliers and small gains.
            ax.hist(np.sign(sub)*np.log1p(np.abs(sub)), bins=70, histtype="step", density=True, label=layer, color=COLORS[layer])
    ax.set_xlabel("sign(ΔE) × log(1 + |ΔE|)"); ax.set_ylabel("Density"); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(output / "09_energy_change_distribution.png", dpi=160); plt.close(fig)

    # 7. A readable report and ranked descriptive combinations (with sample filter).
    ranked = results["by_count_and_magnitude"]
    ranked[ranked.attempts.ge(args.min_count)].sort_values(["layer", "success_rate"], ascending=[True, False]).to_csv(output / "ranked_proposals.csv", index=False)
    cols = ["attempts", "success_rate", "acceptance_rate", "global_records", "record_gain", "median_relaxation_ms"]
    report = [f"Input: {path}", f"Attempts: {len(df):,}",
              f"Initial relaxed energy: {df.energy_before.iloc[0]:.9f}",
              f"Best energy: {df.best_energy.iloc[-1]:.9f}", f"Target: {target:.9f}",
              f"Energy gap: {gap.iloc[-1]:.9g}", f"Target reached: {gap.iloc[-1] <= tolerance}",
              f"Measured relaxation + energy evaluation seconds: {df.relaxation_time.sum():.3f}",
              f"Final summary.json present: {(path.parent / 'summary.json').exists()}",
              f"Phases visited: {len(phases)}; patience reached: {int(phases.patience_reached.sum())}",
              "\nLAYER PERFORMANCE", layer_table[cols].to_string(float_format=lambda x: f"{x:.4f}"),
              "\nBEST COUNT/MAGNITUDE COMBINATIONS BY OBSERVED SUCCESS RATE",
              ranked[ranked.attempts.ge(args.min_count)].sort_values("success_rate", ascending=False).groupby("layer", sort=False).head(3)[["layer", "n_perturbed_atoms", "magnitude_bin", "attempts", "success_rate", "median_success_gain", "global_records", "median_relaxation_ms"]].to_string(index=False),
              "\nINTERPRETATION LIMITS",
              "- One trajectory is serially dependent; comparisons are descriptive, not causal or independent statistical tests.",
              "- A successful perturbation improves the current accepted state, not necessarily the global best.",
              "- Layer effects are confounded by their acceptance rules and position in the cycle; global-record counts are path-dependent.",
              "- Multi-atom outcomes belong to the joint proposal. Mean magnitude/cosine are not individual-atom effects. Use K=1 tables to isolate geometry.",
              "- Mean radial cosine measures direction; it is not the final change in radius. No atom trajectories, local coordination or minimum post-move distance were recorded.",
              "- Relaxation seconds omit proposal generation, bookkeeping and initial relaxation; use summary.json for total wall time.",
              "- Extreme energy changes are retained. The local optimiser's convergence flag was not recorded, so failures cannot be identified conclusively.",
              f"- Plots mask cells with fewer than {args.min_count} attempts. Tables retain them. Ranking many bins can produce chance winners.",
              "- Validate any proposed narrower distribution on multiple independent matched-seed runs, including target-hit rate and runtime."]
    text = "\n".join(report) + "\n"
    (output / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved analysis: {output}")


if __name__ == "__main__":
    main()
