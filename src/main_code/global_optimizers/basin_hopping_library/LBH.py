"""Three-layer basin hopping with optional asynchronous record sharing.

Use layered_basin_hopping(problem) for one independent walker or
parallel_layered_basin_hopping(problem, workers=4) for a potential-specific team.
Both return relaxed minima and compact summaries. An optional
recorder observes decisions without taking part in them. This module never
imports the experiment code or writes search data.
"""

import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

from .config import LBHConfig, ParallelConfig, ProblemConfig, default_lbh_target, lbh_defaults

LAYERS = ("surface", "intermediate", "core")
_AUTO_TARGET = object()  # Explicit None still disables target tracking.


@njit(cache=True)
def coordination_numbers(coords, neighbor_cutoff):
    """Count the neighbours of every atom using a strict distance cutoff.

    :param coords: Cartesian coordinates with shape (N, 3).
    :param neighbor_cutoff: Positive radius of the neighbourhood.
    :return: Length-N integer array. Each unordered pair increments both
        endpoints when its squared separation is below the squared cutoff.

    The loop uses O(N²) time and O(N) extra storage. Self-pairs are excluded.
    """
    n = len(coords)
    counts = np.zeros(n, dtype=np.int64)
    cutoff2 = neighbor_cutoff * neighbor_cutoff
    for i in range(n):
        for j in range(i + 1, n):
            dx = coords[i, 0] - coords[j, 0]
            dy = coords[i, 1] - coords[j, 1]
            dz = coords[i, 2] - coords[j, 2]
            if dx * dx + dy * dy + dz * dz < cutoff2:
                counts[i] += 1
                counts[j] += 1
    return counts


def classify_layers(coords, neighbor_cutoff, core_radius, coordination_limit):
    """Use strict neighbour counts, then radius. Surface takes precedence.

    Atom indices remain in ascending order for reproducible random draws.
    Every accepted relaxation can move atoms between any two layers.
    """
    centre = coords.mean(axis=0)
    surface = coordination_numbers(coords, neighbor_cutoff) < coordination_limit
    core = ~surface & (np.sum((coords - centre) ** 2, axis=1) <= core_radius**2)
    return centre, dict(
        surface=np.flatnonzero(surface),
        intermediate=np.flatnonzero(~(surface | core)),
        core=np.flatnonzero(core),
    )


def perturb_vectorized(coords, centre, layer, indices, rng, magnitudes_config, surface_max_radial_cosine):
    """Displace the selected atoms together before whole-cluster relaxation.

    :param coords: Current accepted Cartesian coordinates of shape (N, 3).
    :param centre: Geometric centre of that configuration.
    :param layer: Name of the active layer and key into magnitudes_config.
    :param indices: Nonempty array of unique atom indices in this layer.
    :param rng: Walker-local NumPy Generator, advanced by this proposal.
    :param magnitudes_config: Per-layer lower and upper bounds, Beta shape
        parameters and any optional non-surface radial cosine limit.
    :param surface_max_radial_cosine: Outward cosine cap used on the surface.
    :return: A new (N, 3) array with inactive atoms unchanged before relaxation.
    :raises ValueError: If there are no active atoms.

    Uniform lengths use the configured bounds. Beta lengths follow lower + (upper - lower)*Beta(alpha, beta). Uniform azimuth
    and uniform cosine give uniform solid angle within the allowed directions.
    An atom at the centre has no outward axis and uses the full sphere.
    """
    # Preserve batch draw order for reproducible seeded trajectories.
    n = len(indices)
    if n == 0:
        raise ValueError("The active layer must contain at least one atom.")
    spec = magnitudes_config[layer]
    low, high = spec["lower"], spec["upper"]
    a, b = spec["alpha"], spec["beta"]
    magnitudes = (
        rng.uniform(low, high, size=n)
        if spec["kind"] == "uniform"
        else low + (high - low) * rng.beta(a, b, size=n)
    )
    phi = rng.uniform(0, 2 * np.pi, size=n)
    raw = coords[indices] - centre
    radii = np.linalg.norm(raw, axis=1)
    upper = np.ones(n)
    limit = surface_max_radial_cosine if layer == "surface" else spec.get("max_radial_cosine", 1.0)
    radial_mask = (radii > 0) if layer == "surface" or limit != 1.0 else np.zeros(n, dtype=bool)
    upper[radial_mask] = limit
    # For restricted atoms, z is measured along their own outward radius.
    # For isotropic atoms, using the fixed Cartesian z-axis gives the same law.
    z = rng.uniform(-1, upper, size=n)
    xy = np.sqrt(1 - z * z)
    cosphi, sinphi = np.cos(phi), np.sin(phi)
    dirs = np.column_stack([xy * cosphi, xy * sinphi, z])
    if radial_mask.any():
        r = raw[radial_mask] / radii[radial_mask, None]
        # Cross the radial direction with its least-aligned Cartesian axis to
        # obtain a stable tangent basis, even close to a coordinate axis.
        ref = np.zeros_like(r)
        ref[np.arange(len(r)), np.argmin(np.abs(r), axis=1)] = 1
        t1 = np.cross(r, ref)
        t1 /= np.linalg.norm(t1, axis=1)[:, None]
        t2 = np.cross(r, t1)
        dirs[radial_mask] = z[radial_mask, None] * r + xy[radial_mask, None] * (
            cosphi[radial_mask, None] * t1 + sinphi[radial_mask, None] * t2
        )
    result = coords.copy()
    result[indices] += magnitudes[:, None] * dirs
    return result


def _op_interaction_range(problem):
    """Use the exact end of the tapered OP interaction, independent of layer geometry.

    Return None for LJ and other non-OP problems. For OP the end of the spline
    is computed from the same frequency and phase as the potential itself.
    """
    if getattr(problem, "potential_function_type", None) != "OP":
        return None
    from src.main_code.potentials_calculations import (
        get_oscillating_pair_spline_coefficients,
    )

    start, width, *_ = get_oscillating_pair_spline_coefficients(*problem.potential.potential_parameters)
    return float(start + width)


@njit(cache=True)
def _op_connected(x, limit):
    """Return whether every atom is reachable through links shorter than limit.

    Traverse from atom zero using a queue. Groups of two or more detached atoms
    also fail this test, even when every atom has a nearby neighbour. Working
    storage is O(N), with O(N²) worst-case time. No random draws are involved.
    """
    n = len(x)
    if n == 0:
        return False
    seen = np.zeros(n, dtype=np.bool_)
    queue = np.empty(n, dtype=np.int64)
    queue[0] = 0
    seen[0] = True
    head, tail = 0, 1
    while head < tail and tail < n:
        i = queue[head]
        head += 1
        for j in range(n):
            if seen[j]:
                continue
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            dz = x[i, 2] - x[j, 2]
            if np.sqrt(dx * dx + dy * dy + dz * dz) < limit:
                seen[j] = True
                queue[tail] = j
                tail += 1
    return tail == n


@dataclass(frozen=True)
class Adoption:
    """A private copy of the exact team minimum when the claim succeeded."""

    generation: int
    donor: int
    energy: float
    coords: np.ndarray
    remaining: int
    rank: int = 0  # One-based claim order within a generation.
    beta_multiplier: float = 1.0


class BaseCamp:
    """One shared record, one counter per walker and a limited adoption quota.

    Construct once in the parent and pass to children at process creation.
    The minimum and the generation anchor are separate. Every lower energy
    updates the former, even if it is only a numerical refinement.
    """

    def __init__(self, context, policy: ParallelConfig, n_atoms: int):
        """Allocate shared storage with the same spawn context as the workers."""
        self.origin = perf_counter()  # One clock for team first passages across processes.
        self.policy = policy
        self.n_atoms = n_atoms
        self._lock = context.Lock()
        self._xyz = context.RawArray("d", 3 * n_atoms)
        self._best = context.RawValue("d", float("inf"))
        self._anchor = context.RawValue("d", float("inf"))
        self._donor = context.RawValue("i", -1)
        self._iteration = context.RawValue("q", -1)
        self._generation = context.RawValue("q", 0)
        self._remaining = context.RawValue("i", 0)
        self._expirations = context.RawArray("q", policy.workers)
        # A generation tag avoids clearing a worker list on every improvement.
        self._last_claim = context.RawArray("q", policy.workers)
        self._waiting = context.RawValue("i", policy.workers if policy.warmup_episodes else 0)
        self._stop = context.Event()

    def request_stop(self):
        self._stop.set()

    def should_stop(self):
        return self._stop.is_set()

    def _view(self):
        """View the shared buffer while holding the lock. Never hand this view to LBH."""
        return np.frombuffer(self._xyz, dtype=np.float64).reshape(self.n_atoms, 3)

    def publish(self, worker, iteration, energy, coords):
        """Submit a local record and return its new generation number, or None.

        Small refinements update the exact structure and its supplier without
        granting extra claims. A qualifying record discards all unused slots.
        """
        if not 0 <= worker < self.policy.workers:
            raise ValueError("Invalid worker ID")
        if not np.isfinite(energy) or coords.shape != (self.n_atoms, 3):
            raise ValueError("Invalid record")
        with self._lock:
            if energy >= self._best.value:
                return None
            self._view()[:] = coords
            self._best.value = energy
            self._donor.value = worker
            self._iteration.value = iteration
            if self._anchor.value - energy < self.policy.min_global_improvement:
                return None
            self._anchor.value = energy
            self._generation.value += 1
            self._remaining.value = self.policy.quota
            return self._generation.value

    def expire(self, worker, *, restarting=True):
        """Register one patience expiration and atomically decide the next start.

        Return (adoption or None, opened_now). The last worker to finish warmup
        can claim immediately. A terminal expiration counts toward warmup but
        never spends a slot. Ineligible arrivals leave the quota untouched.
        """
        if not 0 <= worker < self.policy.workers:
            raise ValueError("Invalid worker ID")
        with self._lock:
            self._expirations[worker] += 1
            opened = False
            if self._expirations[worker] == self.policy.warmup_episodes:
                self._waiting.value -= 1
                opened = self._waiting.value == 0
            gen = self._generation.value
            if (
                not restarting
                or self._waiting.value
                or not self._remaining.value
                or self._last_claim[worker] == gen
                or (not self.policy.allow_self_adoption and worker == self._donor.value)
            ):
                return None, opened
            coords = self._view().copy()
            self._last_claim[worker] = gen
            self._remaining.value -= 1
            # Assign the role under the claim lock, without using the walker's RNG.
            rank = self.policy.quota - self._remaining.value
            scale = self.policy.alternate_adoption_beta_multiplier if (gen + rank) % 2 else 1.0
            return Adoption(
                gen, self._donor.value, self._best.value, coords, self._remaining.value,
                rank=rank, beta_multiplier=scale,
            ), opened

    def snapshot(self):
        """Copy the team record and restart counts for end-of-run reporting."""
        with self._lock:
            return dict(
                best_energy=self._best.value,
                best_coords=self._view().copy(),
                worker=self._donor.value,
                iteration=self._iteration.value,
                generation=self._generation.value,
                remaining=self._remaining.value,
                warmup_complete=self._waiting.value == 0,
                expirations=tuple(self._expirations),
            )


@dataclass(frozen=True)
class LBHResult:
    """Best relaxed structure and diagnostics returned by a single walker.

    :ivar best_coords: Floating-point array of shape (N, 3) at the lowest energy.
    :ivar best_energy: Lowest total energy observed, including initialisations.
    :ivar best_iteration: Proposal count when that exact energy was first saved.
        This can differ from the first target hit within tolerance.
    :ivar summary: Walker statistics, timing and first_target metadata.
        With no target, first_target is None and success is False.

    The dataclass freezes attribute assignment. Its array and dictionary remain
    mutable. Copy them before editing if the original result must be retained.
    """

    best_coords: np.ndarray
    best_energy: float
    best_iteration: int
    summary: dict


def relax_and_evaluate(coords, problem, pairs, timed):
    """Relax all atoms and sum the potential over each unordered pair once.

    :param coords: Trial coordinates of shape (N, 3). The wrapper may mutate them.
    :param problem: ProblemConfig providing the optimiser and pair potential.
    :param pairs: Upper-triangle index arrays (i, j), with i < j.
    :param timed: Collect per-operation durations only for recorded runs.
    :return: Relaxed coordinates, total energy, relaxation seconds and evaluation
        seconds. Evaluation includes coordinate and distance validation.
    :raises ValueError: For invalid shape, nonfinite output or coincident atoms.

    The coordination cutoff applies only to layer classification. Every pair
    contributes to the energy according to the supplied potential.
    """
    t = perf_counter() if timed else 0.0
    x = np.asarray(problem.local_optimizer_wrapper(coords), dtype=float)
    relax_time = perf_counter() - t if timed else 0.0
    t = perf_counter() if timed else 0.0
    if x.shape != (problem.n_atoms, 3) or not np.isfinite(x).all():
        raise ValueError("Local optimizer returned invalid coordinates")
    i, j = pairs
    distances = np.linalg.norm(x[i] - x[j], axis=1)
    if np.any(distances == 0):
        raise ValueError("Local relaxation returned coincident atoms")
    energy = float(np.sum(problem.potential_function(distances)))
    if not np.isfinite(energy):
        raise ValueError("Local relaxation returned nonfinite energy")
    return x, energy, relax_time, perf_counter() - t if timed else 0.0


def random_cluster(
    problem_config: ProblemConfig,
    density: float = 0.5,
    min_separation: float = 0.8,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate a random initial cluster inside a sphere.

    The sphere radius is r0 * (3*N/(4*pi*density))**(1/3), where r0
    is the characteristic distance. Candidate positions are sampled uniformly
    in a cube and rejected if outside the sphere or too close to an existing
    atom. At most 10,000 attempts are made per atom. This does not produce
    a thermodynamic equilibrium configuration.

    :param problem_config: ProblemConfig
        Physical configuration defining cluster size, pair potential, its
        derivative, characteristic distance and coordination shell cutoffs.
    :param density: float
        Positive dimensionless number density (default 0.5).
    :param min_separation: float
        Non-negative minimum separation as a fraction of the
        characteristic distance (default 0.8).
    :param seed: int or None
        Seed for a local NumPy random generator. None uses fresh entropy.
    :returns: ndarray, shape (n_atoms, 3)
        Initial coordinates satisfying the radius and separation constraints.
    :raises ValueError: If density or minimum separation is invalid.
    :raises RuntimeError: If placement fails within the allowed attempts.
    """

    n_atoms = problem_config.n_atoms
    characteristic_distance = problem_config.characteristic_distance

    if not np.isfinite(density) or density <= 0:
        raise ValueError("density must be finite and positive")

    if not np.isfinite(min_separation) or min_separation < 0:
        raise ValueError("min_separation must be finite and non-negative")

    rng = np.random.default_rng(seed)

    # Sphere radius based on dimensionless density
    radius = characteristic_distance * (3 * n_atoms / (4 * np.pi * density)) ** (1 / 3)

    minimum_distance = min_separation * characteristic_distance

    coords = []

    for i in range(n_atoms):
        for attempt in range(10000):
            # Generate a random point inside the surrounding cube
            point = rng.uniform(-radius, radius, 3)

            # Reject points outside the sphere
            if np.linalg.norm(point) > radius:
                continue

            # Reject points too close to existing atoms
            if all(np.linalg.norm(point - atom) >= minimum_distance for atom in coords):
                coords.append(point)
                break

        else:
            raise RuntimeError("Could not place all atoms; try a lower density")

    return np.array(coords)


@dataclass
class _Patience:
    """Track a true minimum and a separate anchor for cumulative improvement."""

    best: float
    anchor: float
    stale: int = 0

    def update(self, energy, tolerance):
        """Count every attempt. Reset only after a large enough cumulative drop."""
        self.best = min(self.best, energy)
        if self.anchor - self.best >= tolerance:
            self.anchor, self.stale = self.best, 0
            return True
        self.stale += 1
        return False


def _initial_state(problem, config, rng, pairs, limit, timed, budget=None):
    """Sample and relax a fresh start. Retry disconnected OP starts only."""
    generation = relax_s = eval_s = 0.0
    for attempt in range(config.op_max_start_draws):
        if budget is not None and budget.exhausted():
            return None
        t = perf_counter() if timed else 0
        seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        raw = random_cluster(problem, config.restart_density, config.restart_min_separation, seed)
        connected = limit is None or _op_connected(raw, limit)
        if timed:
            generation += perf_counter() - t
        if not connected:
            continue
        if budget is not None and budget.exhausted():
            return None
        coords, energy, tr, te = relax_and_evaluate(raw, problem, pairs, timed)
        relax_s += tr
        eval_s += te
        valid = limit is None or _op_connected(coords, limit)
        if budget is not None and not budget.finish(energy, coords, valid):
            return None
        if valid:
            return coords, energy, seed, attempt, generation, relax_s, eval_s
    if budget is not None and budget.exhausted():
        return None
    raise RuntimeError("No connected OP start found. Check restart density and separation.")


def _metropolis(delta, beta, rng, forbidden):
    """Return decision, probability and optional random draw for this proposal."""
    if forbidden:
        return False, 0.0, None
    if delta <= 0:
        return True, 1.0, None
    p = float(np.exp(-beta * delta))
    draw = float(rng.random())
    return draw < p, p, draw


def _resolve_target(problem, target, stop_at_target):
    """Resolve the default once before starting workers, preserving explicit None."""
    if target is _AUTO_TARGET:
        target = default_lbh_target(problem)
    if stop_at_target and target is None:
        raise ValueError("stop_at_target requires target")
    if target is not None and not np.isfinite(target):
        raise ValueError("target must be finite")
    return target


class _SearchBudget:
    """Count complete relaxations. Never score work completed after the deadline."""

    def __init__(self, seconds, evaluations, recorder):
        if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
            raise ValueError("max_runtime_s must be positive and finite")
        if evaluations is not None and (type(evaluations) is not int or evaluations < 1):
            raise ValueError("max_evaluations must be a positive integer")
        self.deadline = float("inf") if seconds is None else getattr(recorder, "t0", perf_counter()) + seconds
        self.limit = evaluations
        self.recorder = recorder
        self.count = 0

    def exhausted(self):
        return ((self.limit is not None and self.count >= self.limit)
                or perf_counter() >= self.deadline)

    def finish(self, energy, coords, valid):
        # A disconnected OP trial consumes an evaluation but cannot set a record.
        if perf_counter() >= self.deadline:
            return False
        self.count += 1
        if self.recorder is not None:
            self.recorder.track_record(
                evals=self.count, energy=energy if valid else float("inf"),
                coords=coords if valid else None,
            )
        return True


def layered_basin_hopping(
    problem: ProblemConfig,
    config: LBHConfig | None = None,
    seed: int | None = None,
    *,
    target=_AUTO_TARGET,
    stop_at_target=False,
    progress_every=0,
    worker=0,
    camp=None,
    recorder=None,
    bench_rec=None,
    max_runtime_s: float | None = None,
    max_evaluations: int | None = None,
) -> LBHResult | None:
    """Run one walker. A proposal moves the entire active layer and relaxes all atoms.

    A benchmark may also limit elapsed seconds and/or relaxed structures.
    A deadline stops admission of new work. A running local solve may finish
    late and is then discarded. Return None if no valid start fit the budget.
    An adoption reuses a known structure and consumes no evaluation.
    bench_rec receives valid energies via track_record, independently of the
    optional, more expensive per-proposal experiment recorder.

    Pass only a ProblemConfig for the sequential LJ or OP baseline. No pool
    or shared record is created. The default seed matches the first walker
    on the corresponding team. Pass target=None to disable target tracking.
    An explicit config replaces the entire search profile.
    max_iter counts proposals including rejected moves. Initialisations and
    adoptions do not spend this budget. A hit means energy <= target plus
    min_improvement, including the initial state. The lowest energy survives
    every restart. The batch launcher supplies worker, camp and recorder.
    For a team, elapsed times share a common clock starting before worker spawn.
    """
    budget = None
    if bench_rec is not None or max_runtime_s is not None or max_evaluations is not None:
        budget = _SearchBudget(max_runtime_s, max_evaluations, bench_rec)
    if config is None or seed is None:
        defaults = lbh_defaults(problem, sequential=True)
        if config is None:
            config = defaults.search
        if seed is None:
            seed = defaults.parallel.seed_start
    target = _resolve_target(problem, target, stop_at_target)
    started = camp.origin if camp is not None else perf_counter()
    timed = recorder is not None
    rng = np.random.default_rng(seed)
    pairs = np.triu_indices(problem.n_atoms, 1)
    limit = _op_interaction_range(problem)
    geometry = (*config.resolved_geometry(problem), config.surface_cn_less_than)
    magnitudes = config.search_parameters(problem)["magnitude_distributions"]
    tol = config.min_improvement
    best = historical_anchor = float("inf")
    best_coords, best_iteration = None, 0
    first = claim = None
    exchange_s = 0.0
    iteration = episode_id = phase_id = accepted_count = adoptions = disconnected = 0
    retries = 0

    def consider(kind):
        """Update the local record. Only original discoveries are published."""
        nonlocal best, best_coords, best_iteration, first
        if energy >= best:
            return
        best, best_coords, best_iteration = energy, coords.copy(), iteration
        if camp is not None and kind != "adoption":
            camp.publish(worker, iteration, best, best_coords)
        if first is None and target is not None and best <= target + tol:
            first = dict(iteration=iteration, elapsed=perf_counter() - started, kind=kind, energy=best)
            if stop_at_target and camp is not None:
                camp.request_stop()

    while iteration < config.max_iter:
        if (budget is not None and budget.exhausted()) or (
            stop_at_target and camp is not None and camp.should_stop()
        ):
            break
        # A new episode has its own best and patience. The RNG stays local.
        episode_id += 1
        if claim is None:
            kind = "initial" if episode_id == 1 else "random_restart"
            initial = _initial_state(problem, config, rng, pairs, limit, timed, budget)
            if initial is None:
                episode_id -= 1
                break
            coords, energy, start_seed, discarded, gen_s, tr, te = initial
            retries += discarded
        else:
            kind = "adoption"
            coords, energy = claim.coords, claim.energy
            adoptions += 1
            start_seed = None
            gen_s = tr = te = 0.0
        # Fix the role for this episode. A random restart clears the previous role.
        beta_multiplier = 1.0 if claim is None else claim.beta_multiplier
        consider(kind)
        if historical_anchor - best >= tol:
            historical_anchor = best
        centre, layers = classify_layers(coords, *geometry)
        episode = _Patience(energy, energy)
        if timed:
            recorder.start(
                iteration=iteration,
                kind=kind,
                coords=coords,
                energy=energy,
                best=best,
                seed=start_seed,
                claim=claim,
                generation=gen_s,
                tr=tr,
                te=te,
                exchange=exchange_s,
                elapsed=perf_counter() - started,
            )
        if stop_at_target and first is not None:
            break

        idx = 0
        phase = None
        while iteration < config.max_iter:
            if budget is not None and budget.exhausted():
                done = True
                break
            if phase is None:
                # Fix the allowance at phase entry. Membership remains dynamic.
                while not len(layers[LAYERS[idx]]):
                    idx = (idx + 1) % len(LAYERS)
                layer = LAYERS[idx]
                policy = getattr(config, layer)
                effective_beta = policy.beta * beta_multiplier
                patience = max(1, int(policy.patience_multiplier * len(layers[layer])))
                phase = _Patience(energy, energy)
                phase_id += 1
            iteration += 1
            moved = layers[layer]
            if timed:
                recorder.before(coords, centre, layers, energy, best, phase, episode)
                t = perf_counter()
            trial = perturb_vectorized(
                coords, centre, layer, moved, rng, magnitudes, config.surface.max_radial_cosine
            )
            if timed:
                proposal_s = perf_counter() - t
                perturbed = trial.copy()  # A local optimiser may modify its input.
            if budget is not None and budget.exhausted():
                iteration -= 1
                done = True
                break
            relaxed, candidate, tr, te = relax_and_evaluate(trial, problem, pairs, timed)
            delta = candidate - energy
            fragmented = limit is not None and not _op_connected(relaxed, limit)
            if budget is not None and not budget.finish(candidate, relaxed, not fragmented):
                iteration -= 1
                done = True
                break
            disconnected += int(fragmented)
            blocked = fragmented or (not config.accept_neutral and abs(delta) <= tol)
            accepted, probability, draw = _metropolis(delta, effective_beta, rng, blocked)
            classify_s = 0.0
            if accepted:
                coords, energy = relaxed, candidate
                accepted_count += 1
                if timed:
                    t = perf_counter()
                centre, layers = classify_layers(coords, *geometry)
                if timed:
                    classify_s = perf_counter() - t
                consider("proposal")

            phase_record = phase.update(energy, tol)
            episode_record = episode.update(energy, tol)
            run_record = historical_anchor - best >= tol
            if run_record:
                historical_anchor = best

            # Never spend an adoption or sample a restart at the budget boundary.
            expired = episode.stale >= config.global_patience
            hit = stop_at_target and (
                first is not None or (camp is not None and camp.should_stop())
            )
            done = hit or iteration == config.max_iter or (budget is not None and budget.exhausted())
            if done:
                action = "target" if hit else "budget"
            elif expired:
                action = "random_restart"
            elif not len(layers[layer]):
                action = "empty_layer"
            elif phase.stale >= patience:
                action = "layer_stagnation"
            else:
                action = "continue"
            if timed:
                decision_elapsed = perf_counter() - started
            if expired:
                claim = None
                if camp is not None:
                    if timed:
                        t = perf_counter()
                    claim, _ = camp.expire(worker, restarting=not done)
                    if timed:
                        exchange_s = perf_counter() - t
                    if claim is not None:
                        action = "adoption"
            if timed:
                recorder.proposal(
                    n_iter=iteration,
                    episode_id=episode_id,
                    phase_id=phase_id,
                    layer=layer,
                    beta=effective_beta,
                    patience=patience,
                    perturbed=perturbed,
                    relaxed=relaxed,
                    layers=layers,
                    trial_energy=candidate,
                    energy=energy,
                    best=best,
                    accepted=accepted,
                    probability=probability,
                    uniform=draw,
                    phase=phase,
                    episode=episode,
                    phase_improved=phase_record,
                    episode_improved=episode_record,
                    historical_improved=run_record,
                    fragmented=fragmented,
                    proposal_time=proposal_s,
                    relax_time=tr,
                    energy_time=te,
                    classification_time=classify_s,
                    elapsed=decision_elapsed,
                    action=action,
                )
            if progress_every and iteration % progress_every == 0:
                print(
                    f"W{worker + 1} | {iteration:,}/{config.max_iter:,} | best {best:.9f} | episode {episode_id}",
                    flush=True,
                )
            if done or expired:
                break
            if action != "continue":
                phase = None
                idx = (idx + 1) % len(LAYERS)
        if done:
            break
    if best_coords is None:
        return None
    summary = dict(
        worker_id=worker,
        seed=seed,
        budget=config.max_iter,
        attempts=iteration,
        accepted=accepted_count,
        episodes=episode_id,
        phases=phase_id,
        random_restarts=episode_id - 1 - adoptions,
        adoptions=adoptions,
        op_disconnected_trials=disconnected,
        op_start_retries=retries,
        best_energy=best,
        best_iteration=best_iteration,
        first_target=first,
        success=first is not None,
        elapsed_seconds=perf_counter() - started,
        stop_reason="target" if stop_at_target and first is not None else "budget",
    )
    if budget is not None:
        summary["evaluations"] = budget.count
        if summary["stop_reason"] != "target":
            if budget.limit is not None and budget.count >= budget.limit:
                summary["stop_reason"] = "evaluations"
            elif perf_counter() >= budget.deadline:
                summary["stop_reason"] = "time"
    return LBHResult(best_coords, best, best_iteration, summary)


# A spawn initializer transfers synchronization objects only at process creation.
# No mutable search state is shared between independent jobs.
_worker_camp = None


def _init_worker(camp):
    """Bind the shared record and limit nested CPU parallelism in this child.

    Apply limits here so direct library calls do not need a separate launcher.
    The calling process and inline sequential solves keep their own settings.
    """
    from numba import set_num_threads

    global _worker_camp
    _worker_camp = camp
    set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        # Minimal installations can still use the solver without scikit-learn.
        return
    threadpool_limits(limits=1)  # Keep the limit until this worker exits.


def _run_job(worker, problem, config, parallel, options, recorder_factory, camp):
    """Create the recorder inside its owner process, closing it even on failure."""
    recorder = recorder_factory(worker) if recorder_factory else None
    try:
        result = layered_basin_hopping(
            problem,
            config,
            parallel.seed_start + worker,
            worker=worker,
            camp=camp,
            recorder=recorder,
            **options,
        )
        if recorder is not None:
            recorder.finish(result)
        return result
    finally:
        if recorder is not None:
            recorder.close()


def _pack_problem(problem):
    """Send built-in potential parameters, never their local Python closures.

    Rebuilding ProblemConfig also binds the default Numba optimiser to the
    worker's own compiled functions. Keep explicit local optimisers intact.
    """
    from functools import partial
    from src.main_code import potentials_calculations
    from src.main_code.classes import Potential
    from .config import _default_local_optimizer

    potential = problem.potential
    data = problem
    if (type(problem) is ProblemConfig and type(potential) is Potential
            and problem.potential_function_type in ("LJ", "OP")
            and all(getattr(fn, "__module__", None) == potentials_calculations.__name__
                    for fn in (potential.potential_func, potential.potential_derivative))):
        opt = problem.local_optimizer_wrapper
        if (isinstance(opt, partial) and opt.func is _default_local_optimizer
                and not opt.args and opt.keywords == {
                    "potential_derivative_njit": potential.potential_derivative_njit,
                    "potential_func_njit": potential.potential_func_njit,
                }):
            opt = None
        data = (problem.n_atoms, problem.potential_function_type,
                potential.potential_parameters, opt)
    try:
        return pickle.dumps(data)
    except (TypeError, AttributeError, pickle.PicklingError):
        # Only non-importable user callables need an optional serializer.
        try:
            import cloudpickle
        except ImportError:
            try:
                from joblib.externals import cloudpickle
            except ImportError as exc:
                raise TypeError(
                    "Custom parallel callables must be importable module-level "
                    "functions or require the optional cloudpickle package."
                ) from exc
        return cloudpickle.dumps(data)


def _unpack_problem(payload):
    """Reconstruct LJ or tapered OP with the original physical parameters."""
    data = pickle.loads(payload)
    if not isinstance(data, tuple):
        return data
    from src.main_code.classes import LennardJones, OscillatingPair

    atoms, family, parameters, opt = data
    factory = {"LJ": LennardJones, "OP": OscillatingPair}[family]
    return ProblemConfig(atoms, factory(*parameters), opt)


def _spawn_job(worker, payload, *args):
    """Construct the problem in the spawned process, then run one walker."""
    return _run_job(worker, _unpack_problem(payload), *args, _worker_camp)


def parallel_layered_basin_hopping(
    problem: ProblemConfig,
    config: LBHConfig | None = None,
    parallel: ParallelConfig | None = None,
    *,
    workers: int | None = None,
    target=_AUTO_TARGET,
    stop_at_target=False,
    progress_every=0,
    recorder_factory=None,
) -> list[LBHResult]:
    """Return results in seed order for independent runs or a cooperative team.

    Supply workers for a cooperative team or a ParallelConfig with its own count.
    LJ uses V38 and OP uses V2.
    The team and search can be overridden independently. To queue a batch
    without sharing, supply ParallelConfig(workers=4, cooperative=False).
    Pass target=None to disable target tracking.

    With one process, execute in the caller. Larger batches use spawn, also
    on macOS. Call from inside a main guard. Cooperation is asynchronous and
    has no barrier. A slow worker delays sharing but cannot block the others.
    A team that never completes warmup simply keeps restarting at random.
    """
    if parallel is None:
        defaults = lbh_defaults(problem, workers=workers)
        parallel = defaults.parallel
        if config is None:
            config = defaults.search
    elif workers is not None:
        raise ValueError("Specify workers or a ParallelConfig, never both")
    elif config is None:
        # A custom schedule may be independent, including a single inline walker.
        config = lbh_defaults(problem, sequential=True).search
    target = _resolve_target(problem, target, stop_at_target)
    options = dict(target=target, stop_at_target=stop_at_target, progress_every=progress_every)
    args = (config, parallel, options, recorder_factory)
    count = min(parallel.runs, parallel.workers)
    if count == 1:
        return [_run_job(i, problem, *args, None) for i in range(parallel.runs)]
    payload = _pack_problem(problem)
    context = mp.get_context("spawn")
    camp = BaseCamp(context, parallel, problem.n_atoms) if parallel.cooperative else None
    with ProcessPoolExecutor(
        max_workers=count, mp_context=context, initializer=_init_worker, initargs=(camp,)
    ) as pool:
        jobs = [pool.submit(_spawn_job, i, payload, *args) for i in range(parallel.runs)]
        return [job.result() for job in jobs]
