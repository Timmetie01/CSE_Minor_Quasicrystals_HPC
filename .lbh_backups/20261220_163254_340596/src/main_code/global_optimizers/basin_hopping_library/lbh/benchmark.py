"""Run one configurable campaign: one independent LBH walker per process."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

# Limit nested thread pools before importing numerical modules.
for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS"
):
    os.environ[var] = "1"

from .settings import load_config, validate
from . import engine


def execute(config, output_root, *, dry_run=False, full_bundle=False,
            problem_factory=None):
    """Run a validated preset. Injectable factory is for integration tests only."""

    validate(config)

    workers = min(config["workers"], config["runs"])
    seeds = [config["seed_start"] + i for i in range(config["runs"])]

    optimizer = (
        engine.resolve_optimizer(config["optimizer"])
        if problem_factory is None
        else {"mode": "mock"}
    )

    n = config["n_atoms"]
    budget = config["budget_per_run"]

    raw_bytes = len(seeds) * budget * (3 * n * 3 * 8 + n + 8)

    # Neutral move acceptance policy
    accept_neutral = config.get("accept_neutral", True)

    neutral_acceptance = (
        engine.NEUTRAL_ACCEPTANCE
        if accept_neutral
        else "reject_neutral"
    )

    metropolis_rule = (
        engine.METROPOLIS_RULE
        if accept_neutral
        else "reject_neutral_else_standard_metropolis"
    )

    # Campaign configuration snapshot
    snapshot = dict(
        config,
        algorithm=config["experiment"],
        workers=workers,
        requested_workers=config["workers"],
        seeds=seeds,
        total_budget=len(seeds) * budget,
        optimizer_mode=config["optimizer"],
        optimizer=optimizer,
        accept_neutral=accept_neutral,
        neutral_acceptance=neutral_acceptance,
        neutral_tolerance=config["min_improvement"],
        metropolis_rule=metropolis_rule,
        perturbation_implementation=engine.PERTURBATION_IMPLEMENTATION,
        stagnation_reference="episode_best",
        communication="independent",
        source_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
    )

    # Print experiment settings
    print(
        f"{config['experiment']} | LJ{n} | "
        f"{len(seeds)} independent runs | "
        f"{workers} concurrent workers | "
        f"{budget:,} proposals per run",
        flush=True
    )

    print(
        f"Patience: {config['layer_multipliers']}; "
        f"global: {config['global_patience']}; "
        f"beta: {config['layer_betas']}",
        flush=True
    )

    print(
        f"Magnitudes: {config['magnitude_distributions']}",
        flush=True
    )

    print(
        f"Accept neutral moves: {accept_neutral} | "
        f"Neutral tolerance: {config['min_improvement']}",
        flush=True
    )

    print(
        f"Optimizer: {optimizer}",
        flush=True
    )

    print(
        f"Seeds: {seeds} | "
        f"target: {config['target']} | "
        f"stop at target: {config['stop_at_target']}",
        flush=True
    )

    if config["coordinates"]:
        print(
            f"Raw coordinate traces: up to {raw_bytes / 1e9:.2f} GB, "
            f"plus CSV and summaries.",
            flush=True
        )

    if dry_run:
        return None

    from .analysis import review

    # Create campaign directory
    campaign = Path(output_root) / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + f"_{config['experiment']}_LJ{n}"
    )

    campaign.mkdir(parents=True, exist_ok=False)

    engine.write_json(campaign / "preset.json", config)
    engine.write_json(campaign / "campaign_config.json", snapshot)

    print(f"Results: {campaign}", flush=True)

    started = perf_counter()
    completed = []

    factory_kw = (
        {}
        if problem_factory is None
        else {"problem_factory": problem_factory}
    )

    # Independent parallel workers
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn")
    ) as pool:

        futures = {
            pool.submit(
                engine.run_sequential,
                n,
                seed,
                budget,
                campaign / f"run_{i + 1:02d}_seed_{seed}",
                optimizer,
                config=config,
                **factory_kw
            ): i + 1
            for i, seed in enumerate(seeds)
        }

        for future in as_completed(futures):

            i = futures[future]
            s = future.result()
            completed.append(s)

            first = s["first_target"]

            print(
                f"[{len(completed)}/{len(seeds)}] "
                f"run {i:02d} | "
                f"E={s['best_energy']:.9f} | "
                f"{s['attempts']:,} attempts | "
                f"{s['elapsed_seconds']:.2f}s | "
                f"restarts={s['random_restarts']} | "
                f"first target={first['iteration'] if first else None}",
                flush=True
            )

            engine.write_json(
                campaign / "progress.json",
                dict(
                    completed=completed,
                    parallel_wall_seconds=perf_counter() - started
                )
            )

    wall = perf_counter() - started

    engine.write_json(
        campaign / "campaign_runtime.json",
        dict(
            search_wall_seconds=wall,
            total_attempts=sum(s["attempts"] for s in completed)
        )
    )

    # Generate analysis bundle
    report = review(campaign, full_bundle=full_bundle)

    # Generate Excel-compatible CSV
    from .excel_export import export_campaign

    export_campaign(campaign)

    print(
        f"Finished: {report['successes']}/{len(seeds)} targets | "
        f"best={report['best_energy']:.9f} | "
        f"{wall:.2f}s search wall time.",
        flush=True
    )

    print(
        f"Upload {campaign / 'analysis_bundle.zip'} "
        f"(raw traces remain local).",
        flush=True
    )

    return campaign


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--config",
        default="v38",
        help="Preset name, or path to a complete JSON preset"
    )

    parser.add_argument(
        "--output-root",
        type=Path
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Override to two runs, two workers, 200 proposals each"
    )

    parser.add_argument(
        "--full-bundle",
        action="store_true",
        help="Also create full_analysis_bundle.zip containing raw proposal CSVs (not NPZs)"
    )

    args = parser.parse_args()

    c = load_config(args.config)

    if args.smoke:
        c.update(
            experiment=c["experiment"] + "_smoke",
            workers=2,
            runs=2,
            budget_per_run=200
        )

    root = (
        args.output_root
        or Path(__file__).resolve().parents[5]
        / "basin_hopping_data"
        / "layered_basin_hopping"
        / "benchmarks"
    )

    execute(
        c,
        root,
        dry_run=args.dry_run,
        full_bundle=args.full_bundle
    )


if __name__ == "__main__":
    main()