import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.benchmarking.benchmark_utilities import BENCHMARKS_DIR

# ---------------------------------------------------------------------------
# Choose which method to plot: "ga", "pt", or "lbh"
# ---------------------------------------------------------------------------
ACTIVE_METHOD = "ga" # "ga", "pt", or "lbh"

N_ATOMS = 50
POTENTIAL = "OP"
PARTITION = "compute-p2"
RUNS_PER_CORE = 5

METHOD_CONFIGS = {
    "ga": {
        "methods": {"gen_alg_parallelized"},
        "strong_evals": 6000,
        "weak_evals_per_worker": 2000,
        "unit_label": "Evals",
        "throughput_label": "Relaxations / Second",
        "worker_label": "Active Worker Processes (MPI Ranks - 1)",
        "show_ranks": True,
        "title_prefix": "GA (MPI)",
    },
    "pt": {
        "methods": {"parallel_tempering"},
        "strong_evals": 30000,
        "weak_evals_per_worker": 2000,
        "unit_label": "Sweeps",
        "throughput_label": "Sweeps / Second",
        "worker_label": "Numba Threads",
        "show_ranks": False,
        "title_prefix": "Parallel Tempering (Numba)",
    },
    "lbh": {
        # Stitches 1-core lbh_sequential together with >=2-core lbh_parallel
        "methods": {"lbh_sequential", "lbh_parallel"},
        "strong_evals": 10000,
        "weak_evals_per_worker": 2000,
        "unit_label": "Evals",
        "throughput_label": "Relaxations / Second",
        "worker_label": "Worker Processes",
        "show_ranks": False,
        "title_prefix": "Layered Basin Hopping",
    },
}


def load_scaling_runs(
    benchmark_dir: Path,
    cfg: dict,
) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    strong_by_workers: dict[int, list[dict]] = {}
    weak_by_workers: dict[int, list[dict]] = {}

    allowed_methods = cfg["methods"]
    strong_evals = cfg["strong_evals"]
    weak_per_worker = cfg["weak_evals_per_worker"]

    for path in sorted(benchmark_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if data.get("method") not in allowed_methods:
            continue
        if data.get("n_atoms") != N_ATOMS or str(data.get("potential", "")).upper() != POTENTIAL:
            continue
        if data.get("budget_type") != "evals":
            continue

        partition = str(data.get("slurm_partition") or data.get("partition") or "").lower()
        if partition != PARTITION:
            continue

        n_workers = int(data.get("n_workers", 0))
        budget_evals = int(round(float(data.get("budget_limit", 0))))
        if n_workers < 1:
            continue

        seed = int(data.get("seed", -1))

        if budget_evals == strong_evals and seed < 200:
            strong_by_workers.setdefault(n_workers, []).append(data)
        elif budget_evals == n_workers * weak_per_worker and seed >= 200:
            weak_by_workers.setdefault(n_workers, []).append(data)

    for bucket in (strong_by_workers, weak_by_workers):
        for w, runs in bucket.items():
            runs.sort(key=lambda d: d.get("timestamp", ""), reverse=True)
            bucket[w] = runs[:RUNS_PER_CORE]

    return strong_by_workers, weak_by_workers


def plot_scaling(
    strong: dict[int, list[dict]],
    weak: dict[int, list[dict]],
    cfg: dict,
) -> None:
    if not strong and not weak:
        print(
            f"No matching scaling runs found for '{cfg['title_prefix']}' "
            f"in '{BENCHMARKS_DIR.resolve()}'."
        )
        return

    strong_evals = cfg["strong_evals"]
    weak_per_worker = cfg["weak_evals_per_worker"]
    unit = cfg["unit_label"]
    worker_label = cfg["worker_label"]
    prefix = cfg["title_prefix"]
    show_ranks = cfg["show_ranks"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # --- Top Row: Strong Scaling ---
    if strong:
        workers_s = np.array(sorted(strong.keys()), dtype=float)
        mean_t_s = np.array([np.mean([r["runtime_s"] for r in strong[int(w)]]) for w in workers_s])
        std_t_s = np.array([np.std([r["runtime_s"] for r in strong[int(w)]]) for w in workers_s])

        t_base = mean_t_s[0]
        w_base = workers_s[0]
        speedup = t_base / mean_t_s
        ideal_speedup = workers_s / w_base
        efficiency = (speedup / ideal_speedup) * 100.0

        print(f"=== {prefix} STRONG SCALING (Fixed {unit} = {strong_evals:,}) ===")
        for w_cnt, t_m, t_sd, sp, eff in zip(workers_s, mean_t_s, std_t_s, speedup, efficiency):
            rank_str = f"Ranks={int(w_cnt) + 1:2d} | " if show_ranks else ""
            n_runs = len(strong[int(w_cnt)])
            print(
                f"{rank_str}Workers={int(w_cnt):2d} (n={n_runs}) | "
                f"Time={t_m:6.2f} ± {t_sd:4.2f}s | Speedup={sp:5.2f}x | Eff={eff:5.1f}%"
            )

        # Panel (0, 0): Speedup
        ax0 = axes[0, 0]
        ax0.plot(workers_s, speedup, "o-", linewidth=2, markersize=7, label="Measured Speedup")
        ax0.plot(workers_s, ideal_speedup, "--", color="gray", label="Ideal Linear Scaling")
        for w_cnt, sp, eff in zip(workers_s, speedup, efficiency):
            ax0.annotate(f"{eff:.0f}%", (w_cnt, sp), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=12)
        ax0.set_xlabel(worker_label, fontsize=20)
        ax0.set_ylabel(f"Speedup Relative to {int(w_base)} Worker", fontsize=20)
        ax0.set_title(f"{prefix} Strong: Speedup ({strong_evals:,} {unit})", fontsize=25)
        ax0.set_xticks(workers_s)
        ax0.grid(True, alpha=0.3)
        ax0.tick_params("both", labelsize=20)
        ax0.legend(fontsize=15)

        # Panel (0, 1): Wall-clock runtime (log-log)
        ax1 = axes[0, 1]
        ax1.errorbar(workers_s, mean_t_s, yerr=std_t_s, fmt="o-", linewidth=2, markersize=7, capsize=4, label="Measured Time")
        ax1.plot(workers_s, t_base * (w_base / workers_s), "--", color="gray", label="Ideal 1/P Scaling")
        ax1.set_xscale("log", base=2)
        ax1.set_yscale("log", base=2)
        ax1.set_xticks(workers_s)
        ax1.set_xticklabels([str(int(w)) for w in workers_s])
        ax1.set_xlabel(f"{worker_label} (log2 scale)", fontsize=20)
        ax1.set_ylabel("Wall-Clock Runtime (s, log2 scale)", fontsize=20)
        ax1.set_title(f"{prefix} Strong: Wall-Clock Time", fontsize=25)
        ax1.grid(True, which="both", alpha=0.3)
        ax1.tick_params("both", labelsize=20)
        ax1.legend(fontsize=15)

    # --- Bottom Row: Weak Scaling ---
    if weak:
        workers_w = np.array(sorted(weak.keys()), dtype=float)
        mean_t_w = np.array([np.mean([r["runtime_s"] for r in weak[int(w)]]) for w in workers_w])
        std_t_w = np.array([np.std([r["runtime_s"] for r in weak[int(w)]]) for w in workers_w])
        throughput = np.array([
            np.mean([r["total_evaluations"] / r["runtime_s"] for r in weak[int(w)]])
            for w in workers_w
        ])
        weak_eff = (mean_t_w[0] / mean_t_w) * 100.0

        print(f"\n=== {prefix} WEAK SCALING ({weak_per_worker:,} {unit} / Worker) ===")
        for w_cnt, t_m, t_sd, thr, eff in zip(workers_w, mean_t_w, std_t_w, throughput, weak_eff):
            rank_str = f"Ranks={int(w_cnt) + 1:2d} | " if show_ranks else ""
            n_runs = len(weak[int(w_cnt)])
            print(
                f"{rank_str}Workers={int(w_cnt):2d} (n={n_runs}) | "
                f"Time={t_m:6.2f} ± {t_sd:4.2f}s | {thr:7.1f} {unit.lower()}/s | Weak Eff={eff:5.1f}%"
            )

        # Panel (1, 0): Weak Scaling Time
        ax2 = axes[1, 0]
        ax2.errorbar(workers_w, mean_t_w, yerr=std_t_w, fmt="s-", color="tab:orange", linewidth=2, markersize=7, capsize=4, label="Measured Runtime")
        ax2.axhline(mean_t_w[0], color="gray", linestyle="--", label="Ideal Constant Time")
        for w_cnt, t_m, eff in zip(workers_w, mean_t_w, weak_eff):
            ax2.annotate(f"{eff:.0f}%", (w_cnt, t_m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=12)
        ax2.set_xlabel(worker_label, fontsize=20)
        ax2.set_ylabel("Wall-Clock Runtime (s)", fontsize=20)
        ax2.set_title(f"{prefix} Weak: Time ({weak_per_worker:,} {unit}/Worker)", fontsize=25)
        ax2.set_xticks(workers_w)
        ax2.set_ylim(bottom=0, top=max(mean_t_w) * 1.25)
        ax2.grid(True, alpha=0.3)
        ax2.tick_params("both", labelsize=20)
        ax2.legend(fontsize=15)

        # Panel (1, 1): Aggregate Throughput
        ax3 = axes[1, 1]
        ax3.plot(workers_w, throughput, "^-", color="tab:green", linewidth=2, markersize=7, label="Measured Throughput")
        ax3.plot(workers_w, throughput[0] * (workers_w / workers_w[0]), "--", color="gray", label="Ideal Linear Throughput")
        ax3.set_xlabel(worker_label, fontsize=20)
        ax3.set_ylabel(cfg["throughput_label"], fontsize=20)
        ax3.set_title(f"{prefix} Weak: Aggregate Throughput", fontsize=25)
        ax3.set_xticks(workers_w)
        ax3.grid(True, alpha=0.3)
        ax3.tick_params("both", labelsize=20)
        ax3.legend(fontsize=15)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = METHOD_CONFIGS[ACTIVE_METHOD]
    strong_runs, weak_runs = load_scaling_runs(BENCHMARKS_DIR, cfg)
    plot_scaling(strong_runs, weak_runs, cfg)