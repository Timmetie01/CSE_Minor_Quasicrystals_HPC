"""Edit the settings below, then run python sandbox_parallel.py from the repo root.

Use --dry-run to inspect the plan without starting processes. No campaign
directory is created. The returned TeamResult lives in memory until exit.
"""

import argparse
from dataclasses import replace

# Import the runner first to set the numerical thread limits before NumPy loads.
from src.main_code.global_optimizers.basin_hopping_library.parallel_cooperative_LBH import (
    parallel_cooperative_lbh,
)
from src.main_code.global_optimizers.basin_hopping_library.config import (
    CooperationConfig,
    LBHConfig,
    ProblemConfig,
)
from src.main_code.classes import LennardJones

# Each worker gets its own consecutive seed and its own full proposal budget.
N_ATOMS = 75
TARGET = -397.492331  # Set a matching target or None when changing atom count.
SEED_START = 7_530_001
PROGRESS_EVERY = 5_000  # Per worker. Set to 0 to hide iteration updates.
SHOW_ADOPTIONS = True

# Team policy. Set adoption_fraction=0 for an independent comparison.
TEAM = CooperationConfig(
    workers=6,
    warmup_episodes=2,  # Every worker must exhaust global patience twice.
    adoption_fraction=0.5,  # First three distinct eligible arrivals for six workers.
    min_global_improvement=1e-5,  # Energy decrease required to renew the quota.
    allow_self_adoption=False,
)

# Preserve V38 displacement distributions unless explicitly overridden here.
base = LBHConfig()
SEARCH = replace(
    base,
    max_iter=50_000,  # Per worker. Use 10_000 for a shorter first trial.
    global_patience=2_000,  # Attempts without a meaningful episode-best improvement.
    neighbor_cutoff=1.4,  # Neighbour distances must be strictly below this.
    surface_cn_less_than=9,  # Surface if coordination is 0 through 8.
    core_radius=1.3,  # Measured from the centre for non-surface atoms.
    accept_neutral=True,
    surface=replace(base.surface, patience_multiplier=1, beta=2.0),
    intermediate=replace(base.intermediate, patience_multiplier=2, beta=1.2),
    core=replace(base.core, patience_multiplier=1, beta=1.0),
)


def main():
    """Run one team, print separate adoption and random restart counts, return the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check settings only")
    args = parser.parse_args()
    result = parallel_cooperative_lbh(
        ProblemConfig(n_atoms=N_ATOMS, potential=LennardJones()),
        SEARCH,
        TEAM,
        seed_start=SEED_START,
        target=TARGET,
        progress_every=PROGRESS_EVERY,
        verbose=SHOW_ADOPTIONS,
        dry_run=args.dry_run,
    )
    if result is None:
        return
    print(
        "\nWalker   Seed      Attempts     Best seen       Random   Adopted   Expirations"
    )
    for i, walker in enumerate(result.walkers):
        s = walker.summary
        print(
            f"W{i + 1:<7} {s['seed']:<9} {s['attempts']:>8,}   {walker.best_energy:>14.9f}"
            f"    {s['random_restarts']:>5}     {len(s['adoptions']):>5}"
            f"      {result.record['expirations'][i]:>5}"
        )
    record = result.record
    print(
        f"Team best {result.best_energy:.9f} | W{record['worker'] + 1} "
        f"at iteration {record['iteration']:,} | wall {result.wall_seconds:.2f} s"
    )
    if TEAM.quota and not record["warmup_complete"]:
        print("Warmup incomplete. All restarts were random.")
    if TARGET is not None:
        hit = result.first_target
        if hit is None:
            print("Team missed the target.")
        else:
            print(
                f"First target discovery by W{hit['worker'] + 1} at iteration "
                f"{hit['iteration']:,} after {hit['elapsed_seconds']:.2f} s."
            )
    return result  # Inspect result.best_coords or result.walkers in a debugger.


if __name__ == "__main__":
    main()
