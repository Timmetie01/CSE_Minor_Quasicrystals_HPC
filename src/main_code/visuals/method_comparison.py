import json
from pathlib import Path
from typing import Literal
import numpy as np
import matplotlib.pyplot as plt
from src.benchmarking.benchmark_utilities import BENCHMARKS_DIR

# Format: (potential, n_atoms, budget_s, target_energy)
CONFIGS: list[tuple[str, int, float, float | None]] = [
    ("OP", 25,  60.0,  None),
    ("OP", 50,  120.0, None),
    ("OP", 100, 300.0, None),
    ("OP", 150, 600.0, None),
    ("LJ", 98,  300.0, -543.665361),
    ("LJ", 100, 300.0, -557.039820),
    ("LJ", 147, 600.0, -876.461207),
]

ALLOWED_METHODS = {
    "gen_alg_parallelized",
    "lbh_parallel",
    "parallel_tempering",
}

MAX_RUNS = 40
TARGET_TOL = 1e-6
RUNTIME_TOL_FRAC = 0.15  # Accept runs within ±15% of expected budget_s
OUTPUT_DIR = Path("plots/comparison")


def load_runs(
    benchmark_dir: Path,
    n_atoms: int,
    potential: str,
    max_runs: int,
    expected_budget_s: float | None = None,
    target_energy: float | None = None,
    allowed_methods: set[str] | None = ALLOWED_METHODS,
) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}

    for path in sorted(benchmark_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if data.get("n_atoms") != n_atoms:
            continue
        if str(data.get("potential", "")).upper() != potential.upper():
            continue

        method = data.get("method", "unknown")
        if allowed_methods is not None and method not in allowed_methods:
            continue

        if expected_budget_s is not None:
            # Prefer explicit budget_s field if saved in the JSON
            run_budget = data.get("budget_s")
            if run_budget is not None:
                if abs(float(run_budget) - expected_budget_s) > 1e-6:
                    continue
            # Fallback for non-early-stopping runs (e.g. OP): match runtime_s
            elif target_energy is None:
                rt = float(data.get("runtime_s", -1.0))
                if abs(rt - expected_budget_s) > RUNTIME_TOL_FRAC * expected_budget_s:
                    continue

        grouped.setdefault(method, []).append(data)

    for method, runs in grouped.items():
        # Sort newest-first when slicing to max_runs so old runs are dropped
        runs.sort(key=lambda d: (d.get("timestamp", ""), d.get("seed") is None, d.get("seed", 0)), reverse=True)
        grouped[method] = runs[:max_runs]

    return grouped


def _extract_step_series(run: dict) -> tuple[np.ndarray, np.ndarray] | None:
    hist = run.get("history", [])
    if not hist:
        return None

    times = np.array([pt["elapsed_s"] for pt in hist], dtype=float)
    vals = np.array([pt["energy"] for pt in hist], dtype=float)

    end_t = float(run.get("runtime_s", times[-1]))
    if end_t > times[-1]:
        times = np.append(times, end_t)
        vals = np.append(vals, vals[-1])

    return times, vals


def _eval_step_on_grid(times: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Right-continuous step-function evaluation (where='post') on a common time grid."""
    idx = np.searchsorted(times, grid, side="right") - 1
    out = np.full(grid.shape, np.nan, dtype=float)
    valid = idx >= 0
    out[valid] = vals[idx[valid]]
    return out


def summarize_and_plot(
    grouped: dict[str, list[dict]],
    potential: str,
    n_atoms: int,
    target_energy: float | None = None,
    output_dir: Path = OUTPUT_DIR,
    plot_mode: Literal["tracks", "iqr"] = "iqr",
    show_plot: bool = False,
    save_img: bool = True,
) -> None:
    if plot_mode not in ("tracks", "iqr"):
        raise ValueError(f"plot_mode must be 'tracks' or 'iqr', got {plot_mode!r}")

    print(f"\n{'=' * 115}")
    target_str = f"{target_energy:.6f}" if target_energy is not None else "None"
    print(f"CONFIG: {potential} N={n_atoms} | Target Energy: {target_str} | Max Runs: {MAX_RUNS}")
    print(f"{'=' * 115}")

    if not grouped:
        print(f"No matching runs found in '{BENCHMARKS_DIR.resolve()}' for N={n_atoms}, potential='{potential}'.")
        return

    header = (
        f"{'Method':<22} | {'Runs':>4} | {'Best E':>12} | {'Median E':>12} | "
        f"{'Mean ± Std E':>21} | {'Med Time (s)':>12} | {'Med t_best (s)':>14} | {'Med Evals':>10}"
    )
    if target_energy is not None:
        header += f" | {'Hit Rate':>9}"
    print(header)
    print("-" * len(header))

    all_final_energies = []
    for method, runs in sorted(grouped.items()):
        energies = np.array([r["final_energy"] for r in runs], dtype=float)
        runtimes = np.array([r["runtime_s"] for r in runs], dtype=float)
        t_bests = np.array([r.get("time_to_best_s", r["runtime_s"]) for r in runs], dtype=float)
        evals = np.array([r.get("total_evaluations", 0) for r in runs], dtype=float)
        all_final_energies.extend(energies)

        row = (
            f"{method:<22} | {len(runs):>4d} | {np.min(energies):>12.6f} | "
            f"{np.median(energies):>12.6f} | {np.mean(energies):>10.4f} ± {np.std(energies):<8.4f} | "
            f"{np.median(runtimes):>12.2f} | {np.median(t_bests):>14.2f} | {np.median(evals):>10.0f}"
        )
        if target_energy is not None:
            hits = int(np.sum(energies <= target_energy + TARGET_TOL))
            row += f" | {hits:>3d}/{len(runs):<5d}"
        print(row)

    global_best = float(np.min(all_final_energies))
    ref_line = target_energy if target_energy is not None else global_best
    ref_label = f"Target ({target_energy:.4f})" if target_energy is not None else f"Best ({global_best:.4f})"
    print(f"\nBest energy found across all runs: {global_best:.8f}")

    if not show_plot and not save_img:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    cmap = plt.get_cmap("tab10")

    # Left: Convergence plot (either all individual tracks or median + IQR band)
    ax_conv = axes[0]
    if plot_mode == "tracks":
        for m_idx, (method, runs) in enumerate(sorted(grouped.items())):
            color = cmap(m_idx % 10)
            labeled_method = False

            for r in runs:
                series = _extract_step_series(r)
                if series is None:
                    continue
                times, vals = series

                ax_conv.step(
                    times,
                    vals,
                    where="post",
                    color=color,
                    alpha=0.45,
                    linewidth=1.2,
                    label=f"{method} (n={len(runs)})" if not labeled_method else None,
                )
                ax_conv.scatter(times[-1], vals[-1], color=color, s=16, alpha=0.8)
                labeled_method = True

        ax_conv.set_title(f"Convergence Tracks (N={n_atoms} {potential})", fontsize=25)
    else:
        for m_idx, (method, runs) in enumerate(sorted(grouped.items())):
            color = cmap(m_idx % 10)
            all_series = [s for r in runs if (s := _extract_step_series(r)) is not None]
            if not all_series:
                continue

            t_min = min(float(s[0][0]) for s in all_series)
            t_max = max(float(s[0][-1]) for s in all_series)
            grid = np.linspace(t_min, t_max, 500)

            mat = np.vstack([_eval_step_on_grid(t, v, grid) for t, v in all_series])
            q25 = np.nanpercentile(mat, 25, axis=0)
            q50 = np.nanpercentile(mat, 50, axis=0)
            q75 = np.nanpercentile(mat, 75, axis=0)

            ax_conv.plot(grid, q50, color=color, linewidth=2.2, label=f"{method} (n={len(all_series)})")
            ax_conv.fill_between(grid, q25, q75, color=color, alpha=0.22)

        ax_conv.set_title(f"Median & IQR Convergence (N={n_atoms} {potential})", fontsize=25)

    ax_conv.axhline(ref_line, color="k", linestyle="--", linewidth=1.2, label=ref_label)
    ax_conv.set_xlabel("Elapsed Wall Time (s)", fontsize=20)
    ax_conv.set_ylabel("Best Potential Energy", fontsize=20)
    ax_conv.grid(True, alpha=0.3)
    ax_conv.tick_params(axis="both", labelsize=16)
    ax_conv.legend(fontsize=14)

    # Right: Final energy distribution + individual seed points
    ax_box = axes[1]
    methods = sorted(grouped.keys())
    box_data = [[r["final_energy"] for r in grouped[m]] for m in methods]
    ax_box.boxplot(box_data, tick_labels=methods, showmeans=True)
    for idx, vals in enumerate(box_data, start=1):
        ax_box.scatter(np.full(len(vals), idx), vals, color=cmap((idx - 1) % 10), alpha=0.75, s=22, zorder=3)

    ax_box.axhline(ref_line, color="k", linestyle="--", linewidth=1.2)
    ax_box.set_ylabel("Final Best Energy", fontsize=20)
    ax_box.set_title(f"Final Energy Dist. (n≤{MAX_RUNS})", fontsize=25)
    ax_box.tick_params(axis="x", rotation=20)
    ax_box.tick_params(axis="both", labelsize=16)
    ax_box.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_img:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / f"comparison_{potential}_{n_atoms}_{plot_mode}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot -> {save_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    for pot, n_atoms, budget_s, target_e in CONFIGS:
        runs_by_method = load_runs(
            BENCHMARKS_DIR,
            n_atoms,
            pot,
            MAX_RUNS,
            expected_budget_s=budget_s,
            target_energy=target_e,
        )
        summarize_and_plot(
            runs_by_method,
            pot,
            n_atoms,
            target_energy=target_e,
            plot_mode="iqr",    # "tracks" or "iqr"
            show_plot=True,
            save_img=True,
        )