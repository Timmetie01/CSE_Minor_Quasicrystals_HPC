"""Run N persistent V38 walkers on one machine with asynchronous restarts.

Import this module before numerical packages in a script. The existing
parallel_LBH module sets one numerical thread per process and supplies the
serializer for potential functions. Protect the entry point with a main guard.
"""

import multiprocessing as mp
from multiprocessing.connection import wait
from dataclasses import dataclass
from time import perf_counter
from traceback import format_exc

from .parallel_LBH import _serialise_problem
from . import LBH
from .base_camp import BaseCamp, WorkerLink
from .config import BenchmarkConfig, CooperationConfig, LBHConfig, ProblemConfig
from .lbh.settings import validate


@dataclass(frozen=True)
class TeamResult:
    """One team's result. Numeric worker and donor IDs start at zero.

    :ivar record: BaseCamp snapshot with the supplier, iteration, generation,
        unused slots, warmup status and per-worker expiration counts.
    :ivar walkers: Tuple of LBHResult objects in worker order. Their best
        values may include copied minima, so they are statistically dependent.
    :ivar first_target: Earliest original hit with its worker, iteration, energy
        and elapsed team seconds. None when no target was set or reached.
    :ivar wall_seconds: Elapsed wall time including startup and shutdown.
    """

    record: dict
    walkers: tuple[LBH.LBHResult, ...]
    first_target: dict | None
    wall_seconds: float

    @property
    def best_energy(self):
        """Return the lowest exact energy across the team."""
        return self.record["best_energy"]

    @property
    def best_coords(self):
        """Return the corresponding private (n_atoms, 3) coordinate array."""
        return self.record["best_coords"]


def _worker(out, camp, index, preset, factory, metadata, verbose):
    """Run one continuous walk and return one result or traceback over its pipe."""
    with out:
        try:
            link = WorkerLink(camp, index, verbose)
            config = dict(preset, experiment=f"cooperative_W{index + 1}")
            result = LBH.run_sequential(
                config["n_atoms"],
                config["seed_start"] + index,
                config["budget_per_run"],
                None,
                metadata,
                config=config,
                problem_factory=factory,
                worker_link=link,
            )
        except Exception:
            out.send((False, format_exc()))
        else:
            out.send((True, result))


def _launch(ctx, camp, preset, factory, metadata, verbose):
    """Start one process per seed and collect in completion order.

    Each child writes to its own pipe. Closing the parent's send end ensures
    EOF is visible even on an abrupt child exit. A failure cancels siblings
    so an unfinished worker cannot strand the rest at a shared lock.
    """
    processes = []
    pending = {}
    results = [None] * camp.policy.workers
    try:
        for index in range(camp.policy.workers):
            incoming, outgoing = ctx.Pipe(duplex=False)
            pending[incoming] = index
            child = ctx.Process(
                name=f"LBH-W{index + 1}",
                target=_worker,
                args=(outgoing, camp, index, preset, factory, metadata, verbose),
            )
            with outgoing:
                child.start()
                processes.append(child)
        while pending:
            for pipe in wait(list(pending)):
                i = pending.pop(pipe)
                with pipe:
                    try:
                        ok, value = pipe.recv()
                    except EOFError as error:
                        raise RuntimeError(
                            f"W{i + 1} exited without a result"
                        ) from error
                if not ok:
                    raise RuntimeError(f"W{i + 1} failed\n{value}")
                results[i] = value
        for child in processes:
            child.join()
            if child.exitcode != 0:
                raise RuntimeError(f"{child.name} exited with code {child.exitcode}")
        return tuple(results)
    finally:
        for pipe in pending:
            pipe.close()
        for child in processes:
            if child.is_alive():
                child.terminate()
        for child in processes:
            child.join()
            child.close()


def parallel_cooperative_lbh(
    problem: ProblemConfig,
    config: LBHConfig = LBHConfig(),
    cooperation: CooperationConfig = CooperationConfig(),
    *,
    seed_start: int = 7_530_001,
    target: float | None = None,
    progress_every: int = 0,
    verbose: bool = True,
    dry_run: bool = False,
) -> TeamResult | None:
    """Run one in-memory team. Each walker gets the full config.max_iter budget.

    :param problem: Shared physical model, copied separately into each process.
    :param config: V38 search parameters used by all walkers.
    :param cooperation: Number of walkers and sharing policy.
    :param seed_start: Worker i uses seed_start + i, starting at i = 0.
    :param target: Optional threshold for team reporting. Hitting it does
        not stop any worker or change the search.
    :param progress_every: Per-worker proposal print interval, zero for none.
    :param verbose: Print the plan, warmup opening and successful adoptions.
    :param dry_run: Validate and show the plan without launching workers.
    :return: TeamResult, or None for a dry run. No experiment files are written.
    :raises RuntimeError: If a child process fails. The other workers are stopped.
    """
    n = cooperation.workers
    options = BenchmarkConfig(
        experiment="cooperative",
        workers=n,
        runs=n,
        seed_start=seed_start,
        target=target,
        reference_energy=None,
        coordinates=False,
        stop_at_target=False,
        progress_every=progress_every,
    )
    preset = validate(options.preset(problem, config))
    if verbose or dry_run:
        print(
            f"{problem.potential_function_type}{problem.n_atoms} | {n} processes | "
            f"seeds {seed_start}–{seed_start + n - 1} | {config.max_iter:,} proposals each | "
            f"{config.max_iter * n:,} total",
            flush=True,
        )
        print(
            f"Global patience {config.global_patience:,} | warmup {cooperation.warmup_episodes} "
            f"expirations each | quota {cooperation.quota} per generation | target {target}",
            flush=True,
        )
        if cooperation.quota and config.max_iter <= config.global_patience * max(
            1, cooperation.warmup_episodes
        ):
            print(
                "Budget too short for any adoption. Increase max_iter to enable sharing."
            )
    if dry_run:
        return None

    started = perf_counter()
    ctx = mp.get_context("spawn")
    camp = BaseCamp(ctx, cooperation, problem.n_atoms)
    walkers = _launch(
        ctx,
        camp,
        preset,
        _serialise_problem(problem),
        LBH.problem_metadata(problem),
        verbose,
    )
    elapsed = perf_counter() - started
    record = camp.snapshot()
    # perf_counter uses the same monotonic clock across processes on Python 3.12.
    hits = [
        w.summary["first_discovery"] for w in walkers if w.summary["first_discovery"]
    ]
    first = None
    if hits:
        first = min(hits, key=lambda hit: hit["timestamp"]).copy()
        first["elapsed_seconds"] = first.pop("timestamp") - started
    return TeamResult(record, walkers, first, elapsed)
