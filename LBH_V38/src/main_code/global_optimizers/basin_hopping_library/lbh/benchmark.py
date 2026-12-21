"""Edit experiment() here, or pass --config to load a complete flat JSON preset."""

import argparse
from dataclasses import replace
from pathlib import Path

# Import the process runner first to set the thread limits before numerical imports.
from ..parallel_LBH import default_output_root, execute, parallel_layered_basin_hopping
from ..config import ProblemConfig, LBHConfig, BenchmarkConfig
from .settings import load_config


def experiment():
    """Edit only this function for normal experiments. Defaults reproduce V38."""
    from src.main_code.classes import LennardJones

    problem = ProblemConfig(n_atoms=75, potential=LennardJones())
    base = LBHConfig()
    config = replace(
        base,
        max_iter=50_000,
        global_patience=2_000,
        neighbor_cutoff=1.4,
        surface_cn_less_than=9,
        core_radius=1.3,
        accept_neutral=True,
        surface=replace(base.surface, patience_multiplier=1, beta=2.0),
        intermediate=replace(base.intermediate, patience_multiplier=2, beta=1.2),
        core=replace(base.core, patience_multiplier=1, beta=1.0),
    )
    benchmark = BenchmarkConfig(
        experiment="v38",
        workers=6,
        runs=6,
        seed_start=7_530_001,
        target=-397.492331,
        reference_energy=-396.282248825569,
        stop_at_target=False,
        coordinates=True,
        progress_every=5_000,
    )
    return problem, config, benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", help="Optional legacy JSON name or path. Overrides experiment()."
    )
    parser.add_argument("--output-root", type=Path, default=default_output_root())
    parser.add_argument(
        "--dry-run", action="store_true", help="Print settings without starting a search"
    )
    parser.add_argument("--smoke", action="store_true", help="Two walkers and 200 proposals each")
    parser.add_argument(
        "--full-bundle", action="store_true", help="Include raw proposal CSVs in a second ZIP"
    )
    args = parser.parse_args()
    options = dict(output_root=args.output_root, dry_run=args.dry_run, full_bundle=args.full_bundle)
    if args.config is not None:
        preset = load_config(args.config)
        if args.smoke:
            preset.update(
                experiment=preset["experiment"] + "_smoke", workers=2, runs=2, budget_per_run=200
            )
        return execute(preset, **options)
    problem, config, benchmark = experiment()
    if args.smoke:
        config = replace(config, max_iter=200)
        benchmark = replace(
            benchmark, experiment=benchmark.experiment + "_smoke", workers=2, runs=2
        )
    return parallel_layered_basin_hopping(problem, config, benchmark, **options)


if __name__ == "__main__":
    main()
