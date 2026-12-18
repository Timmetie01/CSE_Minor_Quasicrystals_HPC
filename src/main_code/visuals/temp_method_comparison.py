import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.benchmarking.benchmark_utilities import BENCHMARKS_DIR

N_ATOMS = 50
POTENTIAL = "OP"
MAX_RUNS = 15


def load_runs(benchmark_dir: Path, n_atoms: int, potential: str, max_runs: int) -> dict[str, list[dict]]:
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
        grouped.setdefault(method, []).append(data)

    for method, runs in grouped.items():
        runs.sort(key=lambda d: (d.get("timestamp", ""), d.get("seed") is None, d.get("seed", 0)))
        grouped[method] = runs[:max_runs]

    return grouped


def summarize_and_plot(grouped: dict[str, list[dict]]) -> None:
    if not grouped:
        print(f"No matching runs found in '{BENCHMARKS_DIR.resolve()}' for N={N_ATOMS}, potential='{POTENTIAL}'.")
        return

    header = (
        f"{'Method':<22} | {'Runs':>4} | {'Best E':>12} | {'Median E':>12} | "
        f"{'Mean ± Std E':>21} | {'Med Time (s)':>12} | {'Med t_best (s)':>14} | {'Med Evals':>10}"
    )
    print(header)
    print("-" * len(header))

    all_final_energies = []
    for method, runs in sorted(grouped.items()):
        energies = np.array([r["final_energy"] for r in runs], dtype=float)
        runtimes = np.array([r["runtime_s"] for r in runs], dtype=float)
        t_bests = np.array([r.get("time_to_best_s", r["runtime_s"]) for r in runs], dtype=float)
        evals = np.array([r.get("total_evaluations", 0) for r in runs], dtype=float)
        all_final_energies.extend(energies)

        print(
            f"{method:<22} | {len(runs):>4d} | {np.min(energies):>12.6f} | "
            f"{np.median(energies):>12.6f} | {np.mean(energies):>10.4f} ± {np.std(energies):<8.4f} | "
            f"{np.median(runtimes):>12.2f} | {np.median(t_bests):>14.2f} | {np.median(evals):>10.0f}"
        )

    global_best = float(np.min(all_final_energies))
    print(f"\nBest energy found across all runs: {global_best:.8f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    cmap = plt.get_cmap("tab10")

    # Left: All individual anytime convergence tracks E(t)
    ax_conv = axes[0]
    for m_idx, (method, runs) in enumerate(sorted(grouped.items())):
        color = cmap(m_idx % 10)
        labeled_method = False

        for r in runs:
            hist = r.get("history", [])
            if not hist:
                continue

            times = np.array([pt["elapsed_s"] for pt in hist], dtype=float)
            vals = np.array([pt["energy"] for pt in hist], dtype=float)

            # Extend the final flat plateau out to the run's end time
            end_t = float(r.get("runtime_s", times[-1]))
            if end_t > times[-1]:
                times = np.append(times, end_t)
                vals = np.append(vals, vals[-1])

            ax_conv.step(
                times,
                vals,
                where="post",
                color=color,
                alpha=0.55,
                linewidth=1.3,
                label=f"{method} (n={len(runs)})" if not labeled_method else None,
            )
            ax_conv.scatter(times[-1], vals[-1], color=color, s=18, alpha=0.8)
            labeled_method = True

    ax_conv.axhline(global_best, color="k", linestyle="--", linewidth=1, label=f"Best ({global_best:.4f})")
    ax_conv.set_xlabel("Elapsed Wall Time (s)", fontsize=30)
    ax_conv.set_ylabel("Best Potential Energy", fontsize=30)
    ax_conv.set_title(f"Individual Convergence Tracks (N={N_ATOMS} {POTENTIAL})", fontsize=30)
    ax_conv.grid(True, alpha=0.3)
    ax_conv.tick_params(axis="both", labelsize=15)
    ax_conv.legend(fontsize=20)

    # Right: Final energy distribution + individual seed points
    ax_box = axes[1]
    methods = sorted(grouped.keys())
    box_data = [[r["final_energy"] for r in grouped[m]] for m in methods]
    ax_box.boxplot(box_data, tick_labels=methods, showmeans=True)
    for idx, vals in enumerate(box_data, start=1):
        ax_box.scatter(np.full(len(vals), idx), vals, color=cmap((idx - 1) % 10), alpha=0.75, s=24, zorder=3)

    ax_box.axhline(global_best, color="k", linestyle="--", linewidth=1)
    ax_box.set_ylabel("Final Best Energy", fontsize=30)
    ax_box.set_title(f"Final Energy Distribution (First {MAX_RUNS} Runs)", fontsize=30)
    ax_box.tick_params(axis="x", rotation=20)
    ax_box.tick_params(axis="both", labelsize=15)
    ax_box.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    runs_by_method = load_runs(BENCHMARKS_DIR, N_ATOMS, POTENTIAL, MAX_RUNS)
    summarize_and_plot(runs_by_method)