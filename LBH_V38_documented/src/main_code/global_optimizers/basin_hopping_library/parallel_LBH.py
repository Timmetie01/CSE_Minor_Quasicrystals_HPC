"""Launch independent LBH walkers and assemble a recorded campaign.

Each task owns its seed, restart history and directory. No coordinates,
energies or stopping signals pass between walkers. The parent records results
as workers finish, then builds the analysis bundle and spreadsheet input.

Importing this module sets the listed numerical thread limits to one before
loading numerical dependencies. Launch the pool inside a main guard so spawned
processes can import the calling script safely.
"""

from dataclasses import dataclass
import pickle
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
    "NUMBA_NUM_THREADS",
):
    os.environ[var] = "1"

from .lbh.settings import validate
from .config import BenchmarkConfig, LBHConfig, ProblemConfig
from . import LBH as engine


def execute(
    config, output_root, *, dry_run=False, full_bundle=False, problem_factory=None, problem=None
):
    """Validate a flat preset and coordinate the complete campaign.

    :param config: Mapping accepted by lbh.settings.validate. Each run receives
        the same search settings and a distinct consecutive seed.
    :param output_root: Parent path for a new timestamped campaign directory.
    :param dry_run: Print the plan and return before creating files or processes.
    :param full_bundle: Also produce an archive with raw proposal CSVs.
    :param problem_factory: Optional picklable factory for integration tests.
    :param problem: Configured physical problem for the dataclass interface.
        Supply either problem or problem_factory. With neither, resolve the
        repository or legacy optimiser specified by the flat preset.
    :return: Campaign Path after analysis and export, or None for a dry run.
    :raises ValueError: For invalid settings, incompatible inputs or atom counts.
    :raises FileExistsError: If the generated campaign directory already exists.

    Worker failures propagate through future.result(). Already completed run
    directories and progress.json can help identify which tasks finished.
    Search wall time includes pool startup and shutdown. Analysis and Excel
    export run after the timer stops.
    """

    validate(config)

    # Seed assignment follows run index, so scheduling cannot change the assigned seed.
    workers = min(config["workers"], config["runs"])
    seeds = [config["seed_start"] + i for i in range(config["runs"])]

    if problem is not None:
        if problem_factory is not None or problem.n_atoms != config["n_atoms"]:
            raise ValueError("Provide one matching problem")
        optimizer = engine.problem_metadata(problem)
        if not dry_run:
            problem_factory = _serialise_problem(problem)
    else:
        optimizer = (
            engine.resolve_optimizer(config["optimizer"])
            if problem_factory is None
            else {"mode": "mock"}
        )

    n = config["n_atoms"]
    budget = config["budget_per_run"]

    # Approximate array storage for three coordinate frames, labels and iteration IDs.
    # The printed estimate omits the second membership array and file headers.
    raw_bytes = len(seeds) * budget * (3 * n * 3 * 8 + n + 8)

    # Neutral move acceptance policy
    accept_neutral = config.get("accept_neutral", True)

    neutral_acceptance = engine.NEUTRAL_ACCEPTANCE if accept_neutral else "reject_neutral"

    metropolis_rule = (
        engine.METROPOLIS_RULE if accept_neutral else "reject_neutral_else_standard_metropolis"
    )

    # Campaign configuration snapshot
    package = Path(__file__).resolve().parent
    sources = [
        package / name
        for name in ("config.py", "LBH.py", "parallel_LBH.py", "feature_extraction.py")
    ]
    sources.extend(sorted((package / "lbh").glob("*.py")))
    sources += [
        package.parents[1] / "local_optimizers" / "bfgs.py",
        package.parents[1] / "potentials_calculations.py",
    ]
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
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()
        },
    )

    # Print experiment settings
    print(
        f"{config['experiment']} | {optimizer.get('potential', 'LJ')}{n} | "
        f"{len(seeds)} independent runs | "
        f"{workers} concurrent workers | "
        f"{budget:,} proposals per run",
        flush=True,
    )

    print(
        f"Patience: {config['layer_multipliers']}; "
        f"global: {config['global_patience']}; "
        f"beta: {config['layer_betas']}",
        flush=True,
    )

    print(f"Magnitudes: {config['magnitude_distributions']}", flush=True)

    print(
        f"Accept neutral moves: {accept_neutral} | Neutral tolerance: {config['min_improvement']}",
        flush=True,
    )

    print(
        f"Optimizer: {optimizer.get('name', optimizer['mode'])} | core radius: {config['core_radius']} | surface CN < {config['surface_cn_less_than']} | cutoff: {config['neighbor_cutoff']}",
        flush=True,
    )

    print(
        f"Seeds: {seeds} | target: {config['target']} | stop at target: {config['stop_at_target']}",
        flush=True,
    )

    if config["coordinates"]:
        print(
            f"Raw coordinate traces: up to {raw_bytes / 1e9:.2f} GB, plus CSV and summaries.",
            flush=True,
        )

    if dry_run:
        return None

    from .lbh.analysis import review

    # Create campaign directory
    campaign = Path(output_root) / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + f"_{config['experiment']}_{optimizer.get('potential', 'LJ')}{n}"
    )

    campaign.mkdir(parents=True, exist_ok=False)

    engine.write_json(campaign / "preset.json", config)
    engine.write_json(campaign / "campaign_config.json", snapshot)

    print(f"Results: {campaign}", flush=True)

    started = perf_counter()
    completed = []

    factory_kw = {} if problem_factory is None else {"problem_factory": problem_factory}

    # Independent parallel workers
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {
            pool.submit(
                engine.run_sequential,
                n,
                seed,
                budget,
                campaign / f"run_{i + 1:02d}_seed_{seed}",
                optimizer,
                config=config,
                **factory_kw,
            ): i + 1
            for i, seed in enumerate(seeds)
        }

        # A completed walker can exhaust its budget without hitting the target.
        # Report the two counts independently, in completion order.
        for future in as_completed(futures):
            i = futures[future]
            s = future.result()
            completed.append(s)

            first = s["first_target"]

            print(
                f"[finished {len(completed)}/{len(seeds)} | targets {sum(x['success'] for x in completed)}] "
                f"run {i:02d} | seed {s['seed']} | "
                f"E={s['best_energy']:.9f} | "
                f"{s['attempts']:,} attempts | "
                f"{s['elapsed_seconds']:.2f}s | "
                f"restarts={s['random_restarts']} | "
                f"first target={first['iteration'] if first else None}",
                flush=True,
            )

            engine.write_json(
                campaign / "progress.json",
                dict(completed=completed, parallel_wall_seconds=perf_counter() - started),
            )

    # Stop timing before reading the raw traces for campaign-wide reports.
    wall = perf_counter() - started

    engine.write_json(
        campaign / "campaign_runtime.json",
        dict(search_wall_seconds=wall, total_attempts=sum(s["attempts"] for s in completed)),
    )

    # Generate analysis bundle
    report = review(campaign, full_bundle=full_bundle)

    # Generate Excel-compatible CSV
    from .lbh.excel_export import export_campaign

    export_campaign(campaign)

    print(
        f"Finished: {report['successes']}/{len(seeds)} targets | "
        f"best={report['best_energy']:.9f} | "
        f"{wall:.2f}s search wall time.",
        flush=True,
    )

    print(f"Upload {campaign / 'analysis_bundle.zip'} (raw traces remain local).", flush=True)

    return campaign


@dataclass(frozen=True)
class _ProblemFactory:
    """Carry a serialised ProblemConfig through a spawned process pool.

    :ivar payload: Trusted bytes produced locally by _serialise_problem. Each
        invocation reconstructs a private copy for the next walker.
    """

    payload: bytes

    def __call__(self, n_atoms, optimizer):
        """Restore the configured problem using the worker factory calling convention.

        The factory interface supplies n_atoms and optimizer. The payload already
        contains both, and run_sequential checks the restored atom count.
        """
        # Bytes come from the parent process, never from a user preset.
        return pickle.loads(self.payload)


def _serialise_problem(problem):
    """Encode a problem for a spawned worker, including locally defined potentials.

    :param problem: ProblemConfig with its configured local optimiser.
    :return: Callable factory holding the serialised object. Repository potential
        closures may require the cloudpickle implementation bundled with joblib.
    """
    try:
        payload = pickle.dumps(problem)
    except (TypeError, AttributeError, pickle.PicklingError):
        from joblib.externals import cloudpickle

        payload = cloudpickle.dumps(problem)
    return _ProblemFactory(payload)


def default_output_root():
    """Return the repository's layered-basin-hopping benchmark directory as a Path."""
    return (
        Path(__file__).resolve().parents[4]
        / "basin_hopping_data"
        / "layered_basin_hopping"
        / "benchmarks"
    )


def parallel_layered_basin_hopping(
    problem: ProblemConfig,
    config: LBHConfig = LBHConfig(),
    benchmark: BenchmarkConfig = BenchmarkConfig(),
    *,
    output_root=None,
    dry_run=False,
    full_bundle=False,
) -> Path | None:
    """Run a recorded campaign using the dataclass interface.

    :param problem: Physical model to copy into each independent walker.
    :param config: Search rules and per-walker proposal budget.
    :param benchmark: Seeds, concurrency, thresholds, trace and reporting options.
    :param output_root: Parent directory for results. Defaults to the project's
        basin_hopping_data/layered_basin_hopping/benchmarks directory.
    :param dry_run: Validate and print the plan without launching a search.
    :param full_bundle: Include a second archive containing proposal CSVs.
    :return: Path to the campaign directory, or None when dry_run is true.
    :raises ValueError: For invalid settings or incompatible problem thresholds.

    Call under an if __name__ == "__main__" guard. A campaign always records
    proposal CSVs. For a single in-memory search, call layered_basin_hopping
    with directory=None.
    """
    return execute(
        benchmark.preset(problem, config),
        output_root or default_output_root(),
        problem=problem,
        dry_run=dry_run,
        full_bundle=full_bundle,
    )
