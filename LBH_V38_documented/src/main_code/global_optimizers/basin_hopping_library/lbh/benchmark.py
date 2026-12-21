"""Configure a recorded experiment and expose its command-line entry point.

Edit experiment() for a Python-based run. Passing --config loads a complete
JSON preset instead. Use --dry-run to inspect either route without searching.
"""

import argparse
from dataclasses import replace
from pathlib import Path

# Import the process runner first to set the thread limits before numerical imports.
from ..parallel_LBH import default_output_root, execute, parallel_layered_basin_hopping
from ..config import ProblemConfig, LBHConfig, BenchmarkConfig
from .settings import load_config


def experiment():
    """Build the physical problem, walker settings and campaign settings.

    :return: A tuple of ProblemConfig, LBHConfig and BenchmarkConfig objects.

    Change layer fields with replace(base.surface, ...) and its equivalents.
    Unspecified fields inherit the baseline. For example, to change just the
    intermediate mean displacement, edit its magnitude bounds or shape parameters.
    When changing the cluster, supply the matching target and reference energies
    or disable both with None. Set stop_at_target=False when target is None.
    """
    from src.main_code.classes import LennardJones

    problem = ProblemConfig(n_atoms=75, potential=LennardJones())
    # Global patience counts attempts since the last meaningful episode record.
    # The layer multipliers below scale the atom count at each phase entry.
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
    # Keep the same seeds for paired comparisons. Advance seed_start by runs
    # to avoid overlapping the immediately preceding consecutive seed block.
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
    """Parse CLI arguments and run the selected campaign or dry run.

    :return: Campaign directory if executed, otherwise None.

    The --smoke option limits the plan to two workers, two runs and 200 proposals
    per run. Used alone it starts a real search. --full-bundle adds raw proposal
    CSVs to a separate archive. --output-root changes the result location.
    """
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
