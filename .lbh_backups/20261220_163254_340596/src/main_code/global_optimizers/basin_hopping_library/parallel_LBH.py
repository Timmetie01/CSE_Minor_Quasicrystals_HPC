"""Asynchronous cooperative V13 layered basin hopping (home-base strategy).

Place next to the unchanged V13 LBH.py. Each process runs the V13 normal
search with independent RNG and initial cluster. Only at its own global
patience boundary does a walker visit the shared, versioned historical best.
New versions are adopted once per walker; otherwise it makes a V13 random
restart. There is no population barrier or broadcast on ordinary improvements.

The global proposal budget is divided among workers. Initial/random restart
relaxations cost extra; adopting relaxed coordinates requires no relaxation.
A known target is the sole early-stop exception to stagnation-only communication.
All worker results are reduced at termination, including unpublished minima.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from time import perf_counter

import numpy as np

from . import LBH
from .config import BHConfig, ProblemConfig

ALGORITHM = "asynchronous_cooperative_lbh_v13"
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
_HOME = None
_STOP = None


def _default_problem_factory(n_atoms):
    """Construct the default LJ problem inside a worker (no closure pickling)."""
    from src.main_code.classes import LennardJones
    return ProblemConfig(n_atoms=n_atoms, potential=LennardJones())


class _HomeBase:
    """Fixed-size process-shared record; all accesses are protected by one lock.

    Store the exact lowest submitted energy, with a separate cumulative
    meaningful-improvement anchor for version changes. Coordinates, source and
    discovery time are copied atomically. No relaxation runs under this lock.
    """

    def __init__(self, ctx, n_atoms):
        self.lock = ctx.Lock()
        self.coords = ctx.RawArray("d", 3 * n_atoms)
        self.energy = ctx.RawValue("d", float("inf"))
        self.anchor = ctx.RawValue("d", float("inf"))
        self.version = ctx.RawValue("q", 0)
        self.source = ctx.RawValue("q", -1)
        self.discovery_time = ctx.RawValue("d", 0.0)
        self.n_atoms = n_atoms

    def visit(self, best_coords, best_energy, source, discovery_time, explored_version):
        """Publish if lower; take an unseen meaningful version, else diversify.

        explored_version refers to a version actually used as the current
        configuration, not merely observed. An equal-energy independently
        found structure does not prove geometric identity; the first visit
        to an unseen version still adopts it. Tiny improvements are retained
        exactly but only change the version cumulatively by MIN_IMPROVEMENT.
        """
        start = perf_counter()
        with self.lock:
            previous_energy = self.energy.value
            published = best_energy < previous_energy
            if published:
                np.frombuffer(self.coords, dtype=np.float64)[:] = best_coords.ravel()
                self.energy.value = best_energy
                self.source.value = source
                self.discovery_time.value = discovery_time
                if self.anchor.value - best_energy >= LBH.MIN_IMPROVEMENT:
                    self.anchor.value = best_energy
                    self.version.value += 1
            version = int(self.version.value)
            adopt = version != explored_version
            result = {
                "home_energy_before": previous_energy if np.isfinite(previous_energy) else None,
                "home_energy": float(self.energy.value),
                "home_version": version,
                "home_source": int(self.source.value),
                "home_discovery_time": float(self.discovery_time.value),
                "published": bool(published),
                "adopt": adopt,
                "coords": (np.frombuffer(self.coords, dtype=np.float64)
                           .reshape(self.n_atoms, 3).copy() if adopt else None),
            }
        result["exchange_time"] = perf_counter() - start
        return result


def _init_worker(home, stop):
    """Install the shared handles once per spawned process."""
    global _HOME, _STOP
    _HOME, _STOP = home, stop


def _target_hit(energy, target, tolerance):
    return target is not None and energy <= target + tolerance


def _walk(worker_id, child_seed, n_atoms, budget, problem_factory, target, tolerance,
          global_patience, multipliers, betas, start_time):
    """Execute one independent V13 search with asynchronous home-base visits.

    Only the global restart branch differs from serial V13. Maintain phase
    and historical-best anchors exactly as in V13. Copy shared coordinates
    before releasing the home-base lock. No worker waits for a peer to reach
    patience. Return compact counters and exchange events, not full traces.
    """
    worker_start = perf_counter()
    rng = np.random.default_rng(child_seed)
    problem = problem_factory(n_atoms)
    if problem.n_atoms != n_atoms:
        raise ValueError("problem_factory returned the wrong atom count")
    pair_indices = np.triu_indices(n_atoms, k=1)
    initial, initial_seed = LBH._generate_restart(problem, rng)
    coords, energy = LBH._relax_and_evaluate(initial, problem, pair_indices)
    initial_energy = energy
    centre, layers = LBH.classify_layers(coords)
    patience_by_layer = {layer: max(1, int(multipliers[layer] * len(layers[layer])))
                         for layer in LBH.LAYERS}
    best_coords, best_energy = coords.copy(), energy
    best_source, best_time = worker_id, perf_counter() - start_time
    phase_best = phase_anchor = global_anchor = energy
    layer_index = stagnation = global_stagnation = n_iter = n_accepted = 0
    explored_version = 0  # home-base versions start at 1
    adoptions = random_restarts = 0
    restart_relaxation_time = restart_generation_time = 0.0
    events = []
    layer_stats = {layer: dict(attempts=0, accepted=0, neutral=0, downhill=0,
                               accepted_uphill=0, relaxation_time=0.0)
                   for layer in LBH.LAYERS}
    if _target_hit(best_energy, target, tolerance):
        _STOP.set()

    while n_iter < budget and not _STOP.is_set():
        layer = LBH.LAYERS[layer_index]
        n_iter += 1
        candidate, _ = LBH.perturb_all_atoms(coords, centre, layer, layers[layer], rng)
        t = perf_counter()
        candidate, new_energy = LBH._relax_and_evaluate(candidate, problem, pair_indices)
        elapsed = perf_counter() - t
        delta = new_energy - energy
        accepted = delta <= 0.0 or rng.random() < np.exp(-betas[layer] * delta)
        stats = layer_stats[layer]
        stats["attempts"] += 1
        stats["relaxation_time"] += elapsed
        stats["neutral"] += int(abs(delta) <= LBH.MIN_IMPROVEMENT)
        stats["downhill"] += int(delta < -LBH.MIN_IMPROVEMENT)
        stats["accepted_uphill"] += int(accepted and delta > LBH.MIN_IMPROVEMENT)
        if accepted:
            n_accepted += 1
            stats["accepted"] += 1
            coords, energy = candidate, new_energy
            centre, layers = LBH.classify_layers(coords)
            phase_best = min(phase_best, energy)
            if energy < best_energy:
                best_coords, best_energy = coords.copy(), energy
                best_source, best_time = worker_id, perf_counter() - start_time

        if phase_anchor - phase_best >= LBH.MIN_IMPROVEMENT:
            phase_anchor, stagnation = phase_best, 0
        else:
            stagnation += 1
        if global_anchor - best_energy >= LBH.MIN_IMPROVEMENT:
            global_anchor, global_stagnation = best_energy, 0
        else:
            global_stagnation += 1

        if _target_hit(best_energy, target, tolerance):
            _STOP.set()
            break
        # No unnecessary home-base visit or restart on budget exhaustion or
        # after another walker has already signalled success.
        if n_iter >= budget or _STOP.is_set():
            break

        if global_patience is not None and global_stagnation >= global_patience:
            personal_before = best_energy
            current_before = energy
            info = _HOME.visit(best_coords, best_energy, best_source, best_time,
                               explored_version)
            shared_coords = info.pop("coords")
            adopt = info.pop("adopt")
            event = dict(worker_id=worker_id, iteration=n_iter,
                         elapsed=perf_counter() - start_time,
                         personal_best_before=personal_before,
                         current_energy_before=current_before,
                         previously_explored_version=explored_version,
                         **info)
            if _STOP.is_set():
                event.update(action="stopped", restart_seed=None, start_layer=None,
                             energy_after=energy, restart_generation_time=0.0,
                             restart_relaxation_time=0.0)
                events.append(event)
                break

            generation_time = relaxation_time = 0.0
            restart_seed = None
            if adopt:
                coords, energy = shared_coords, info["home_energy"]
                if energy < best_energy:
                    best_coords, best_energy = coords.copy(), energy
                    best_source = info["home_source"]
                    best_time = info["home_discovery_time"]
                # Zero-based worker ID offsets initial adoption layers; rotate
                # independently for each subsequent adoption, not each visit.
                layer_index = (worker_id + adoptions) % len(LBH.LAYERS)
                adoptions += 1
                explored_version = info["home_version"]
                action = "publish_adopt" if info["published"] else "adopt"
            else:
                t = perf_counter()
                fresh, restart_seed = LBH._generate_restart(problem, rng)
                generation_time = perf_counter() - t
                t = perf_counter()
                coords, energy = LBH._relax_and_evaluate(fresh, problem, pair_indices)
                relaxation_time = perf_counter() - t
                restart_generation_time += generation_time
                restart_relaxation_time += relaxation_time
                random_restarts += 1
                if energy < best_energy:
                    best_coords, best_energy = coords.copy(), energy
                    best_source, best_time = worker_id, perf_counter() - start_time
                layer_index = 0  # V13 random restart begins on surface
                action = "random_restart"

            centre, layers = LBH.classify_layers(coords)
            phase_best = phase_anchor = energy
            global_anchor = best_energy
            stagnation = global_stagnation = 0
            event.update(action=action, restart_seed=restart_seed,
                         start_layer=LBH.LAYERS[layer_index], energy_after=energy,
                         personal_best_after=best_energy,
                         restart_generation_time=generation_time,
                         restart_relaxation_time=relaxation_time)
            events.append(event)
            if _target_hit(best_energy, target, tolerance):
                _STOP.set()
                break
        elif stagnation >= patience_by_layer[layer]:
            layer_index = (layer_index + 1) % len(LBH.LAYERS)
            phase_best = phase_anchor = energy
            stagnation = 0

    return {
        "worker_id": worker_id, "seed_spawn_key": list(child_seed.spawn_key),
        "initial_seed": initial_seed, "initial_energy": initial_energy,
        "budget": budget, "attempts": n_iter, "accepted": n_accepted,
        "best_coords": best_coords, "best_energy": best_energy,
        "best_source": best_source, "time_to_best": best_time,
        "elapsed": perf_counter() - worker_start,
        "adoptions": adoptions, "random_restarts": random_restarts,
        "local_relaxations": 1 + n_iter + random_restarts,
        "restart_generation_time": restart_generation_time,
        "restart_relaxation_time": restart_relaxation_time,
        "layer_stats": layer_stats, "home_visits": events,
        "target_reached": _target_hit(best_energy, target, tolerance),
    }


def _positive_int(value, name, minimum=1):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _layer_values(values, defaults, name, allow_zero):
    values = dict(defaults if values is None else values)
    if set(values) != set(LBH.LAYERS):
        raise ValueError(f"{name} must contain exactly {LBH.LAYERS}")
    for layer, value in values.items():
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, float, np.integer, np.floating)) or
                not np.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
            raise ValueError(f"Invalid {name} for {layer}")
    return {k: float(v) for k, v in values.items()}


def parallel_layered_basin_hopping(
    n_atoms: int,
    bh_config: BHConfig,
    timed: bool = False,
    *,
    workers: int = 4,
    seed: int | None = None,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
    global_patience: int | None = LBH.DEFAULT_GLOBAL_PATIENCE,
    problem_factory=None,
    patience_multipliers=None,
    layer_betas=None,
    diagnostics: dict | None = None,
) -> tuple[np.ndarray, float, int, int, float | None, float | None]:
    """Solve one cluster problem with independent, cooperating V13 walkers.

    Parameters
    ----------
    n_atoms : int
        Cluster size, at least five. Each walker generates its own initial
        cluster using V13's density and separation constraints.
    bh_config : BHConfig
        max_iter is the TOTAL proposal budget across workers (not per worker).
        It is divided as evenly as possible. Other BHConfig fields are unused.
    timed : bool
        Return wall-clock time to best and total elapsed wall time if True,
        including spawning, initialisations, exchanges and shutdown.
    workers : int
        Number of spawned processes/walkers, from 1 to max_iter; default 4.
    seed : int or None
        Master seed for independent SeedSequence child streams. None generates
        entropy. Exchange order depends on scheduling, so a seed does not
        guarantee bit-for-bit reproducibility for multiple cooperating workers.
    target_energy, tolerance : float or None, float
        Optional reference target and nonnegative tolerance. Any target hit
        signals all walkers, which finish in-flight work before returning.
    global_patience : int or None
        Attempts without cumulative meaningful improvement of each walker's
        historical best. None disables home visits/random restarts.
    problem_factory : callable or None
        Spawn-pickleable top-level function taking n_atoms and returning a
        fresh ProblemConfig. Default uses LennardJones() and its standard
        local optimiser. Build potential/optimiser closures inside the worker,
        not in the parent. Custom factories must be importable under spawn.
    patience_multipliers, layer_betas : mapping or None
        Optional V13 per-layer overrides. None preserves V13 defaults.
    diagnostics : dict or None
        If supplied, populated with compact per-worker summaries, home visits,
        total relaxations, master seed entropy and final shared-best metadata.
        Does not store every proposal or write files.

    Returns
    -------
    (best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time)
        Best across ALL workers including unsubmitted discoveries. Iteration
        and acceptance counts sum across walkers. Times are None unless timed.

    Notes
    -----
    Call from an importable script guarded by if __name__ == '__main__' on
    macOS/Windows/Linux. Uses spawn and limits numerical threads per process
    through inherited environment variables. Do not nest in an existing pool
    without allocating CPUs accordingly. Static budgets avoid per-attempt
    shared-counter contention; unused budget is not redistributed. A single
    worker still follows home-base rules and is NOT an exact serial V13 control.
    """
    start = perf_counter()
    n_atoms = _positive_int(n_atoms, "n_atoms", 5)
    budget = _positive_int(bh_config.max_iter, "max_iter")
    workers = _positive_int(workers, "workers")
    if workers > budget:
        raise ValueError("workers cannot exceed total proposal budget")
    if global_patience is not None:
        global_patience = _positive_int(global_patience, "global_patience")
    if not isinstance(timed, (bool, np.bool_)):
        raise TypeError("timed must be boolean")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if target_energy is not None and not np.isfinite(target_energy):
        raise ValueError("target_energy must be finite")
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise TypeError("diagnostics must be a dict or None")
    if problem_factory is None:
        problem_factory = _default_problem_factory
    if not callable(problem_factory):
        raise TypeError("problem_factory must be callable")
    multipliers = _layer_values(patience_multipliers, LBH.DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS,
                                "patience_multipliers", False)
    betas = _layer_values(layer_betas, LBH.DEFAULT_LAYER_BETAS, "layer_betas", True)
    master = np.random.SeedSequence(seed)
    child_seeds = master.spawn(workers)
    quotient, remainder = divmod(budget, workers)
    ctx = mp.get_context("spawn")
    home, stop = _HomeBase(ctx, n_atoms), ctx.Event()
    results = []
    # Spawned children inherit the thread limits before importing NumPy/Numba.
    # Restore the calling process's environment when the pool has shut down.
    old_env = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = "1"
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_init_worker, initargs=(home, stop)) as pool:
            try:
                futures = [pool.submit(_walk, i, child_seeds[i], n_atoms,
                                       quotient + int(i < remainder), problem_factory,
                                       target_energy, tolerance, global_patience,
                                       multipliers, betas, start)
                           for i in range(workers)]
                for future in as_completed(futures):
                    results.append(future.result())
            except BaseException:
                stop.set()
                raise
    finally:
        for name, old in old_env.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old

    results.sort(key=lambda result: result["worker_id"])
    best = min(results, key=lambda result: (result["best_energy"], result["time_to_best"]))
    attempts = sum(result["attempts"] for result in results)
    accepted = sum(result["accepted"] for result in results)
    if diagnostics is not None:
        diagnostics.update(
            algorithm=ALGORITHM, workers=workers, master_seed_entropy=master.entropy,
            total_budget=budget, total_attempts=attempts, total_accepted=accepted,
            total_local_relaxations=sum(r["local_relaxations"] for r in results),
            total_random_restarts=sum(r["random_restarts"] for r in results),
            total_adoptions=sum(r["adoptions"] for r in results),
            total_home_visits=sum(len(r["home_visits"]) for r in results),
            home_energy=float(home.energy.value) if home.version.value else None,
            home_version=int(home.version.value),
            home_source=int(home.source.value) if home.version.value else None,
            best_energy=best["best_energy"], best_source=best["best_source"],
            target_reached=_target_hit(best["best_energy"], target_energy, tolerance),
            time_to_best=best["time_to_best"],
            worker_summaries=[{k: v for k, v in r.items() if k != "best_coords"} for r in results],
        )
    total_time = perf_counter() - start
    if diagnostics is not None:
        diagnostics["total_time"] = total_time
    return (best["best_coords"], best["best_energy"], attempts, accepted,
            best["time_to_best"] if timed else None, total_time if timed else None)
