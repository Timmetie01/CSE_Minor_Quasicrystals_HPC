"""Run one independent or cooperating layered basin-hopping (LBH) walker.

Use layered_basin_hopping for a single search. The parallel runner calls
run_sequential once per seed and collects a summary from each walker.

A proposal displaces every atom in one active layer, relaxes the whole
cluster and compares its energy with the current accepted minimum. A phase
is one visit to a layer. An episode spans the initialisation or a random
or adopted restart through the next restart or termination. Only the walker's best
solution and cumulative run statistics survive across all episodes.

Example
-------
Run in memory, using the repository potential and local optimiser::

    from src.main_code.classes import LennardJones
    from src.main_code.global_optimizers.basin_hopping_library.config import (
        LBHConfig, ProblemConfig,
    )
    from src.main_code.global_optimizers.basin_hopping_library.LBH import (
        layered_basin_hopping,
    )

    problem = ProblemConfig(n_atoms=75, potential=LennardJones())
    result = layered_basin_hopping(problem, LBHConfig(max_iter=500), seed=42)
    print(result.best_energy, result.best_coords.shape)

Coordinates have shape (number of atoms, 3). Energies are total pair
energies. Timing fields measure elapsed seconds on this worker.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import LBHConfig, BenchmarkConfig, ProblemConfig
from .lbh.initialization import generate_restart
from .lbh.perturbations import perturb_vectorized
from .lbh.layers import (
    classify_layers,
    layer_sizes,
    next_nonempty,
    layer_order,
    logged_sizes,
)

from .lbh.patience import entry_patiences

NEUTRAL_ACCEPTANCE = "standard_metropolis"
METROPOLIS_RULE = "accept_nonpositive_else_exp_minus_beta_delta"
PERTURBATION_IMPLEMENTATION = "vectorized_numpy_full_layer"


def write_json(path, data):
    """Write indented JSON through a temporary file in the same directory.

    :param path: Destination Path with an existing parent directory.
    :param data: JSON-compatible object. All floating-point values must be finite.
    :raises ValueError: If serialisation encounters NaN or infinity.

    A reader sees the previous file until replacement succeeds. Each writer
    must own its destination because temporary filenames are deterministic.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def source_info(obj):
    """Describe the Python source behind a callable for the campaign record.

    :param obj: Class, function or wrapper to inspect.
    :return: Source path, SHA-256 digest of the containing file and signature,
        or a textual description when inspection is unavailable.
    """
    try:
        p = Path(inspect.getsourcefile(obj))
        return {
            "source_file": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "signature": str(inspect.signature(obj)),
        }
    except (OSError, TypeError, ValueError):
        return {"description": repr(obj)}


def resolve_optimizer(mode="auto"):
    """Resolve the local optimiser requested by a flat JSON preset.

    :param mode: "repo" selects the repository default. "v26-all" reads explicit
        L-BFGS settings from the optional legacy module. "auto" uses that module
        if discoverable and otherwise selects "repo".
    :return: Dictionary of resolved settings and available source metadata.
    :raises ValueError: For an unknown mode or incomplete legacy settings.
    :raises ModuleNotFoundError: If an explicitly requested module is missing.
    """
    module = __package__ + ".parallel_LBH_v26_all"
    if mode == "auto":
        mode = "v26-all" if importlib.util.find_spec(module) is not None else "repo"
    if mode == "repo":
        return {
            "mode": "repo",
            "name": "ProblemConfig.local_optimizer_wrapper",
            "config_source": source_info(ProblemConfig),
            "wrapper_source": source_info(
                getattr(ProblemConfig, "local_optimizer_wrapper", ProblemConfig)
            ),
        }
    if mode == "v26-all":
        prior = importlib.import_module(module)
        settings = dict(prior.LOCAL_OPTIMIZER_SETTINGS)
        if (
            settings.get("name") != "lbfgs_njit"
            or not {"tol", "max_iter", "max_step"} <= settings.keys()
        ):
            raise ValueError(
                "V26_ALL settings must identify lbfgs_njit and contain tol, max_iter, max_step; alternatively choose --optimizer repo"
            )
        from src.main_code.local_optimizers.bfgs import lbfgs_njit

        return dict(
            mode="v26-all",
            **settings,
            optimizer_source=source_info(lbfgs_njit),
            config_source=source_info(prior._default_problem_factory),
        )
    raise ValueError(f"Unknown optimizer mode: {mode}")


def make_problem(n_atoms, optimizer):
    """Construct the Lennard-Jones problem used by the flat preset interface.

    :param n_atoms: Number of particles in the cluster.
    :param optimizer: Settings returned by resolve_optimizer.
    :return: ProblemConfig with the repository or explicit legacy L-BFGS wrapper.

    The public single-walker interface supplies its own ProblemConfig instead.
    """
    from src.main_code.classes import LennardJones

    potential = LennardJones()
    if optimizer["mode"] == "repo":
        return ProblemConfig(n_atoms=n_atoms, potential=potential)
    from src.main_code.local_optimizers.bfgs import lbfgs_njit

    def relax(coords):
        """Relax an (N, 3) array using the legacy L-BFGS limits and return coordinates."""
        return lbfgs_njit(
            np.ascontiguousarray(coords, dtype=np.float64),
            potential_derivative_njit=potential.potential_derivative_njit,
            potential_func_njit=potential.potential_func_njit,
            tol=optimizer["tol"],
            max_iter=optimizer["max_iter"],
            max_step=optimizer["max_step"],
        )[0]

    return ProblemConfig(n_atoms=n_atoms, potential=potential, local_optimizer_wrapper=relax)


def relax_and_evaluate(coords, problem, pairs):
    """Relax all atoms and sum the potential over each unordered pair once.

    :param coords: Trial coordinates of shape (N, 3). The wrapper may mutate them.
    :param problem: ProblemConfig providing the optimiser and pair potential.
    :param pairs: Upper-triangle index arrays (i, j), with i < j.
    :return: Relaxed coordinates, total energy, relaxation seconds and evaluation
        seconds. Evaluation includes coordinate and distance validation.
    :raises ValueError: For invalid shape, nonfinite output or coincident atoms.

    The coordination cutoff applies only to layer classification. Every pair
    contributes to the energy according to the supplied potential.
    """
    t = perf_counter()
    x = np.asarray(problem.local_optimizer_wrapper(coords), dtype=float)
    relax_time = perf_counter() - t
    t = perf_counter()
    if x.shape != (problem.n_atoms, 3) or not np.isfinite(x).all():
        raise ValueError("Local optimizer returned invalid coordinates")
    i, j = pairs
    distances = np.linalg.norm(x[i] - x[j], axis=1)
    if np.any(distances == 0):
        raise ValueError("Local relaxation returned coincident atoms")
    energy = float(np.sum(problem.potential_function(distances)))
    if not np.isfinite(energy):
        raise ValueError("Local relaxation returned nonfinite energy")
    return x, energy, relax_time, perf_counter() - t


class Trace:
    """Buffer one walker's proposal rows and optional coordinate snapshots.

    Each proposal, including a rejected one, contributes one CSV row. The three
    coordinate arrays have shape (rows, atoms, 3). Layer labels have shape
    (rows, atoms) and use the zero-based layer order stored in the run summary.
    Initialisation and restart snapshots are written separately by the walker.

    The chunk size controls peak buffer size and flush frequency. A normal
    close writes the final partial chunk. An interrupted process can lose
    buffered rows. Each walker requires its own output directory.
    """

    def __init__(self, directory, n_atoms, chunk_size, coordinates=True):
        """Open perturbations.csv and optionally allocate reusable NumPy buffers.

        :param directory: Existing Path for this walker.
        :param n_atoms: Number of atoms in each snapshot.
        :param chunk_size: Positive number of proposal rows per flush.
        :param coordinates: Allocate and write the coordinate and membership arrays.
        """
        self.directory, self.n_atoms, self.chunk_size = directory, n_atoms, chunk_size
        self.coordinates = coordinates
        self.file = (directory / "perturbations.csv").open("w", newline="")
        self.writer = None
        self.rows = []
        self.chunk = 0
        self.logging_seconds = 0.0
        self.count = 0
        if coordinates:
            self.before = np.empty((chunk_size, n_atoms, 3), dtype=np.float64)
            self.perturbed = np.empty_like(self.before)
            self.relaxed = np.empty_like(self.before)
            self.membership = np.empty((chunk_size, n_atoms), dtype=np.uint8)
            self.membership_after = np.empty_like(self.membership)
            self.iteration = np.empty(chunk_size, dtype=np.int64)

    def append(self, row, before, perturbed, relaxed, layers, after_layers=None):
        """Record one completed Metropolis decision and flush a full chunk.

        :param row: Proposal fields including the one-based iteration number.
        :param before: Accepted coordinates before proposing the move.
        :param perturbed: Trial coordinates before local relaxation.
        :param relaxed: Relaxed candidate, including candidates that were rejected.
        :param layers: Mapping from layer names to pre-move atom indices.
        :param after_layers: Membership of the accepted state after the decision.
            Omit when membership is unchanged.

        Coordinates are copied into buffers immediately. The row dictionary is
        held by reference until flush, so callers should leave it unchanged.
        """
        t = perf_counter()
        i = len(self.rows)
        if self.coordinates:
            self.before[i] = before
            self.perturbed[i] = perturbed
            self.relaxed[i] = relaxed
            for k, name in enumerate(layers):
                self.membership[i, layers[name]] = k
            for k, name in enumerate(after_layers if after_layers is not None else layers):
                self.membership_after[
                    i, (after_layers if after_layers is not None else layers)[name]
                ] = k
            self.iteration[i] = row["iteration"]
        self.rows.append(row)
        self.count += 1
        self.logging_seconds += perf_counter() - t
        if len(self.rows) >= self.chunk_size:
            self.flush()

    def flush(self):
        """Write buffered rows and the matching numbered NPZ, if enabled.

        Only the populated slice of each array is saved. The first row fixes CSV
        column order for this run. An empty buffer leaves the chunk index unchanged.
        """
        if not self.rows:
            return
        t = perf_counter()
        n = len(self.rows)
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(self.rows[0]))
            self.writer.writeheader()
        if self.coordinates:
            path = self.directory / f"trace_{self.chunk:04d}.npz"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(
                    stream,
                    iteration=self.iteration[:n],
                    before=self.before[:n],
                    perturbed=self.perturbed[:n],
                    relaxed=self.relaxed[:n],
                    membership=self.membership[:n],
                    membership_after=self.membership_after[:n],
                )
            tmp.replace(path)
        self.writer.writerows(self.rows)
        self.file.flush()
        self.rows.clear()
        self.chunk += 1
        self.logging_seconds += perf_counter() - t

    def close(self):
        """Flush the final partial chunk and close the proposal CSV stream."""
        self.flush()
        self.file.close()


def geometry_stats(before, candidate, centre, moved):
    """Summarise the applied perturbation before local relaxation.

    :param before: Current (N, 3) coordinates.
    :param candidate: Perturbed (N, 3) coordinates.
    :param centre: Geometric centre of the current cluster.
    :param moved: Nonempty index array for the active layer.
    :return: Magnitude statistics and direction statistics for the moved atoms.

    Negative radial cosine indicates an inward displacement. Atoms at the centre
    and zero-length moves contribute to magnitude statistics only. Directional
    means are None when no valid direction exists.
    """
    vectors = candidate[moved] - before[moved]
    lengths = np.linalg.norm(vectors, axis=1)
    radial = before[moved] - centre
    denominator = lengths * np.linalg.norm(radial, axis=1)
    valid = denominator > 0
    cosines = np.clip(np.sum(vectors[valid] * radial[valid], axis=1) / denominator[valid], -1, 1)
    return dict(
        magnitude_mean=float(lengths.mean()),
        magnitude_std=float(lengths.std()),
        magnitude_min=float(lengths.min()),
        magnitude_max=float(lengths.max()),
        magnitude_rms=float(np.sqrt(np.mean(lengths**2))),
        radial_cosine_mean=float(cosines.mean()) if len(cosines) else None,
        inward_fraction=float(np.mean(cosines < 0)) if len(cosines) else None,
        radial_cosine_count=len(cosines),
    )


def run_sequential(
    n_atoms, seed, budget, directory, optimizer, *, config, problem_factory=make_problem,
    worker_link=None,
):
    """Execute one walker with the flat parameter mapping used by the runners.

    :param n_atoms: Required atom count of the constructed problem.
    :param seed: Seed for the walker's NumPy generator.
    :param budget: Maximum number of proposals, counting accepted and rejected
        trials. Initial and restart relaxations have separate accounting.
    :param directory: New run directory, or None to suppress file output.
    :param optimizer: Optimiser metadata passed to the factory and run summary.
    :param config: Validated flat preset containing layer rules, acceptance,
        restart policy, target, progress and trace controls.
    :param problem_factory: Callable taking (n_atoms, optimizer) and returning
        the configured problem. Used to pass an existing problem to a worker.
    :param worker_link: Optional WorkerLink for in-memory cooperative runs.
        Reports local records and supplies an optional already relaxed start
        each time global patience expires. Independent callers omit this.
    :return: LBHResult in memory, or the serialisable summary dictionary when
        the coordinates and traces are saved in a run directory.
    :raises FileExistsError: If the requested output directory already exists.
    :raises ValueError: If the atom count or relaxed configuration is invalid.

    The phase and episode have separate improvement counters. Both use a
    cumulative energy decrease of at least min_improvement from their last
    reset. The exact best energy is tracked independently at full precision.
    A restart resets the episode and starts a fresh layer cycle. The historical
    best survives even if the new initial state is worse.
    """
    if worker_link is not None and directory is not None:
        raise ValueError("Cooperation requires an in-memory run")
    split = config.get("split_intermediate", False)
    order = layer_order(split)
    multipliers = config["layer_multipliers"]
    betas = config["layer_betas"]
    global_patience = config["global_patience"]
    cutoff = config["neighbor_cutoff"]
    core_radius = config["core_radius"]
    coordination_limit = config["surface_cn_less_than"]
    target = config["target"]
    stop_at_target = config["stop_at_target"]
    chunk_size = config["chunk_size"]
    coordinates = config["coordinates"]
    progress_every = config["progress_every"]
    min_improvement = config["min_improvement"]
    magnitudes = config["magnitude_distributions"]
    started = perf_counter()
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
    else:
        coordinates = False
    rng = np.random.default_rng(seed)
    problem = problem_factory(n_atoms, optimizer)
    if problem.n_atoms != n_atoms:
        raise ValueError("Wrong atom count")
    # Distances change on every trial. The list of unordered atom pairs stays fixed.
    pairs = np.triu_indices(n_atoms, k=1)
    records, episodes, phases, restarts = [], [], [], []
    timing = dict(
        generation=0.0,
        local_optimizer=0.0,
        energy_evaluation=0.0,
        classification=0.0,
        perturbation=0.0,
        proposal_diagnostics=0.0,
        restart_io=0.0,
    )
    classify_calls = 0
    local_relaxations = 0

    def classify(x):
        """Return the centre and atom indices for accepted coordinates x, timing the call."""
        nonlocal classify_calls
        t = perf_counter()
        c, ls = classify_layers(
            x,
            cutoff,
            core_radius,
            coordination_limit,
            surface_fraction=config.get("surface_fraction"),
            split_intermediate=split,
        )
        timing["classification"] += perf_counter() - t
        classify_calls += 1
        return c, ls

    def relax(x):
        """Relax x and accumulate timings for proposals, initialisation and restarts.

        :return: Relaxed coordinates, energy, optimiser seconds and evaluation seconds.
        """
        nonlocal local_relaxations
        y, e, tr, te = relax_and_evaluate(x, problem, pairs)
        timing["local_optimizer"] += tr
        timing["energy_evaluation"] += te
        local_relaxations += 1
        return y, e, tr, te

    def fresh(iteration, kind):
        """Generate and relax a new starting configuration at a proposal boundary.

        :param iteration: Number of proposals already completed, zero at initialisation.
        :param kind: "initial" or "random_restart" in the restart log.
        :return: Relaxed coordinates and energy used to initialise the episode.
        """
        t = perf_counter()
        raw, restart_seed = generate_restart(
            problem, rng, config["restart_density"], config["restart_min_separation"]
        )
        generation = perf_counter() - t
        timing["generation"] += generation
        unrelaxed = raw.copy()
        x, e, tr, te = relax(raw)
        t = perf_counter()
        if directory is not None:
            np.savez(directory / f"start_{len(restarts):03d}.npz", initial=unrelaxed, relaxed=x)
        timing["restart_io"] += perf_counter() - t
        restarts.append(
            dict(
                iteration=iteration,
                kind=kind,
                seed=restart_seed,
                energy=e,
                generation_seconds=generation,
                relaxation_seconds=tr,
                energy_seconds=te,
                elapsed=perf_counter() - started,
                coordinate_file=f"start_{len(restarts):03d}.npz",
            )
        )
        return x, e

    # A shared restart is already relaxed. Only fresh starts enter the
    # restarts list, which also counts extra local optimiser calls.
    target_limit = None if target is None else target + min_improvement
    # Iteration zero can already satisfy the target after local relaxation.
    coords, energy = fresh(0, "initial")
    if worker_link is not None:
        worker_link.report(0, energy, coords, target_limit)
    centre, layers = classify(coords)  # Initial partition.
    # Best values follow every decrease. Anchors advance only after a meaningful decrease.
    best = episode_best = episode_anchor = historical_anchor = energy
    best_coords = coords.copy()
    best_iteration = 0
    best_time = perf_counter() - started
    n_iter = accepted_count = episode_stag = phase_stag = 0
    episode_id = 1
    episode_begin = phase_begin = 0
    episode_start_energy = phase_start_energy = energy
    episode_meaningful_count = phase_meaningful_count = 0
    first_target = None
    if target is not None and best <= target + min_improvement:
        first_target = dict(iteration=0, elapsed=best_time, kind="initial", energy=best)
    records.append(dict(iteration=0, kind="initial", energy=best, elapsed=best_time))

    def enter_phase(start_at, reason):
        """Choose the first nonempty layer from start_at in cyclic order.

        :return: Layer index, fixed patience, next phase ID and the entry reason.
            The entry size sets patience even if membership subsequently changes.
        """
        index = next_nonempty(layers, start_at)
        name = order[index]
        return index, entry_patiences(layers, multipliers)[name], len(phases) + 1, reason

    layer_index, patience, phase_id, phase_reason = enter_phase(0, "initial")
    phase_best = phase_anchor = energy
    phase_entry_sizes = layer_sizes(layers)
    phase_accepted = 0
    episode_accepted = 0

    def close_phase(reason):
        """Append phase totals and the exit reason before resetting layer counters."""
        phases.append(
            dict(
                phase=phase_id,
                episode=episode_id,
                layer=order[layer_index],
                start_iteration=phase_begin,
                end_iteration=n_iter,
                attempts=n_iter - phase_begin,
                **logged_sizes(phase_entry_sizes, "entry_"),
                patience=patience,
                start_energy=phase_start_energy,
                end_energy=energy,
                best_energy=phase_best,
                meaningful_improvements=phase_meaningful_count,
                accepted=phase_accepted,
                stagnation=phase_stag,
                entry_reason=phase_reason,
                end_reason=reason,
            )
        )

    def close_episode(reason):
        """Record the episode outcome, including its best and final accepted energies."""
        episodes.append(
            dict(
                episode=episode_id,
                start_iteration=episode_begin,
                end_iteration=n_iter,
                attempts=n_iter - episode_begin,
                start_energy=episode_start_energy,
                end_energy=energy,
                best_energy=episode_best,
                global_patience=global_patience,
                stagnation=episode_stag,
                meaningful_improvements=episode_meaningful_count,
                accepted=episode_accepted,
                end_reason=reason,
            )
        )

    def new_phase(start_at, reason):
        """Enter a nonempty layer and reset only the phase-specific state.

        :param start_at: First layer index to consider, wrapping cyclically.
        :param reason: Action that triggered this transition, recorded in phases.csv.
        """
        nonlocal \
            layer_index, \
            patience, \
            phase_id, \
            phase_reason, \
            phase_begin, \
            phase_best, \
            phase_anchor
        nonlocal \
            phase_start_energy, \
            phase_meaningful_count, \
            phase_stag, \
            phase_accepted, \
            phase_entry_sizes
        layer_index, patience, phase_id, phase_reason = enter_phase(start_at, reason)
        phase_begin = n_iter
        phase_start_energy = phase_best = phase_anchor = energy
        phase_meaningful_count = phase_stag = phase_accepted = 0
        phase_entry_sizes = layer_sizes(layers)

    trace = Trace(directory, n_atoms, chunk_size, coordinates) if directory is not None else None
    try:
        while n_iter < budget and not (stop_at_target and first_target is not None):
            n_iter += 1
            # Use current membership with the patience fixed at phase entry.
            layer = order[layer_index]
            before, before_energy, before_layers, before_centre = coords, energy, layers, centre
            moved = before_layers[layer]
            assert len(moved) > 0
            before_best, before_episode, before_phase = best, episode_best, phase_best
            before_phase_anchor, before_episode_anchor = phase_anchor, episode_anchor
            before_phase_stag, before_episode_stag = phase_stag, episode_stag
            t = perf_counter()
            candidate = perturb_vectorized(
                coords, centre, layer, moved, rng, magnitudes, config["surface_max_radial_cosine"]
            )
            proposal_time = perf_counter() - t
            timing["perturbation"] += proposal_time
            t = perf_counter()
            if trace is not None:
                # Preserve the proposal because the numerical optimizer may mutate its input.
                perturbed = candidate.copy()
                geom = geometry_stats(before, perturbed, before_centre, moved)
                timing["proposal_diagnostics"] += perf_counter() - t
            relaxed, trial_energy, relax_time, energy_time = relax(candidate)
            # Compare against the current accepted minimum, even after an uphill move.
            delta = trial_energy - before_energy
            # Neutral rejection excludes both signs inside the tolerance band. With the
            # standard rule, small positive differences still receive a Metropolis draw.
            if not config.get("accept_neutral", True) and abs(delta) <= min_improvement:
                probability = 0.0
                uniform = None
                accepted = False
            else:
                probability = 1.0 if delta <= 0 else float(np.exp(-betas[layer] * delta))
                # Drawing only for positive deltas preserves the seeded random sequence.
                uniform = None if delta <= 0 else float(rng.random())
                accepted = delta <= 0 or uniform < probability
            classification_time = 0.0
            if accepted:
                coords, energy = relaxed, trial_energy
                accepted_count += 1
                episode_accepted += 1
                phase_accepted += 1
                t = perf_counter()
                # A rejected proposal retains the previous partition. Relaxation of an
                # accepted proposal may have moved atoms outside the perturbed layer.
                centre, layers = classify(coords)
                classification_time = perf_counter() - t
                phase_best, episode_best = min(phase_best, energy), min(episode_best, energy)
                if energy < best:
                    best, best_coords, best_iteration = energy, coords.copy(), n_iter
                    best_time = perf_counter() - started
                    if worker_link is not None:
                        worker_link.report(n_iter, best, best_coords, target_limit)
                    records.append(
                        dict(
                            iteration=n_iter,
                            kind="proposal",
                            layer=layer,
                            energy=best,
                            elapsed=best_time,
                        )
                    )
            # Every attempt advances each counter unless its own anchor improves.
            # Several small decreases can cumulatively cross the tolerance.
            phase_improved = before_phase_anchor - phase_best >= min_improvement
            phase_stag = 0 if phase_improved else phase_stag + 1
            if phase_improved:
                phase_anchor = phase_best
                phase_meaningful_count += 1
            episode_improved = before_episode_anchor - episode_best >= min_improvement
            episode_stag = 0 if episode_improved else episode_stag + 1
            if episode_improved:
                episode_anchor = episode_best
                episode_meaningful_count += 1
            historical_improved = historical_anchor - best >= min_improvement
            if historical_improved:
                historical_anchor = best
            if first_target is None and target is not None and best <= target + min_improvement:
                first_target = dict(
                    iteration=n_iter,
                    elapsed=perf_counter() - started,
                    kind="proposal",
                    energy=best,
                    layer=layer,
                )
            # Termination takes priority over restarting. An episode restart takes
            # priority over both an empty layer and exhausted layer patience.
            terminate = n_iter == budget or (stop_at_target and first_target is not None)
            action = (
                ("target" if stop_at_target and first_target is not None else "budget")
                if terminate
                else (
                    "random_restart"
                    if episode_stag >= global_patience
                    else "empty_layer"
                    if len(layers[layer]) == 0
                    else "layer_stagnation"
                    if phase_stag >= patience
                    else "continue"
                )
            )
            if trace is not None:
                # Attribute the proposal to the partition that generated it, even if a
                # successful relaxation changed the number of atoms in that layer.
                sizes = layer_sizes(before_layers)
                row = dict(
                    iteration=n_iter,
                    episode=episode_id,
                    phase=phase_id,
                    layer=layer,
                    beta=betas[layer],
                    phase_patience=patience,
                    global_patience=global_patience,
                    phase_age=n_iter - phase_begin,
                    episode_age=n_iter - episode_begin,
                    n_perturbed_atoms=len(moved),
                    **logged_sizes(sizes, "n_"),
                    energy_before=before_energy,
                    candidate_energy=trial_energy,
                    energy_after=energy,
                    delta_energy=delta,
                    accepted=int(accepted),
                    energy_direction="downhill"
                    if delta < -min_improvement
                    else "uphill"
                    if delta > min_improvement
                    else "neutral",
                    acceptance_probability=probability,
                    acceptance_uniform=uniform,
                    phase_best_before=before_phase,
                    phase_best_after=phase_best,
                    phase_anchor_before=before_phase_anchor,
                    phase_anchor_after=phase_anchor,
                    episode_best_before=before_episode,
                    episode_best_after=episode_best,
                    episode_anchor_before=before_episode_anchor,
                    episode_anchor_after=episode_anchor,
                    best_before=before_best,
                    best_after=best,
                    phase_improved=int(phase_improved),
                    episode_improved=int(episode_improved),
                    historical_improved=int(historical_improved),
                    phase_stagnation_before=before_phase_stag,
                    phase_stagnation_after=phase_stag,
                    global_stagnation_before=before_episode_stag,
                    global_stagnation_after=episode_stag,
                    gap_to_historical_best_before=before_energy - before_best,
                    gap_to_episode_best_before=before_energy - before_episode,
                    **geom,
                    perturbation_seconds=proposal_time,
                    local_optimizer_seconds=relax_time,
                    energy_evaluation_seconds=energy_time,
                    classification_seconds=classification_time,
                    elapsed_seconds=perf_counter() - started,
                    action_after=action,
                )
                trace.append(row, before, perturbed, relaxed, before_layers, layers)
            if progress_every and n_iter % progress_every == 0:
                print(
                    f"{config['experiment']} seed={seed} | {n_iter:,}/{budget:,} | E={best:.9f} | episode={episode_id} | {perf_counter() - started:.1f}s",
                    flush=True,
                )
            if terminate:
                # A final patience expiration can complete the team's warmup.
                # This walker has no budget left to use an adoption.
                if worker_link is not None and episode_stag >= global_patience:
                    worker_link.restart(n_iter, restarting=False)
                break
            if action == "random_restart":
                claim = worker_link.restart(n_iter) if worker_link is not None else None
                if claim is not None:
                    action = "adoption"
                close_phase(action)
                close_episode(action)
                # Both kinds of restart use the identical episode/phase reset below.
                # Preserve the RNG stream and the worker's lifetime best.
                if claim is None:
                    coords, energy = fresh(n_iter, action)
                    if worker_link is not None and energy < best:
                        worker_link.report(n_iter, energy, coords, target_limit)
                else:
                    coords, energy = claim.coords, claim.energy
                centre, layers = classify(coords)  # New episode.
                if energy < best:
                    best, best_coords, best_iteration = energy, coords.copy(), n_iter
                    best_time = perf_counter() - started
                    records.append(
                        dict(iteration=n_iter, kind=action, energy=best, elapsed=best_time)
                    )
                if historical_anchor - best >= min_improvement:
                    historical_anchor = best
                if first_target is None and target is not None and best <= target + min_improvement:
                    first_target = dict(
                        iteration=n_iter, elapsed=perf_counter() - started, kind=action, energy=best
                    )
                episode_id += 1
                episode_begin = n_iter
                episode_best = episode_anchor = episode_start_energy = energy
                episode_stag = episode_meaningful_count = episode_accepted = 0
                new_phase(0, action)
            elif action != "continue":
                close_phase(action)
                new_phase((layer_index + 1) % len(order), action)
        reason = "target" if stop_at_target and first_target is not None else "budget"
        close_phase(reason)
        close_episode(reason)
    finally:
        if trace is not None:
            trace.close()

    # Each proposal belongs to exactly one phase and one episode. Initial
    # structures add a relaxation without consuming a proposal.
    assert trace is None or trace.count == n_iter
    assert sum(p["attempts"] for p in phases) == sum(e["attempts"] for e in episodes) == n_iter
    assert (
        sum(p["accepted"] for p in phases) == sum(e["accepted"] for e in episodes) == accepted_count
    )
    assert len(restarts) + n_iter == local_relaxations
    if directory is not None:
        for name, rows in (
            ("phases", phases),
            ("episodes", episodes),
            ("restarts", restarts),
            ("best_history", records),
        ):
            # best_history fields vary for restart and proposal rows.
            fields = list(dict.fromkeys(k for row in rows for k in row))
            with (directory / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        np.save(directory / "best_coords.npy", best_coords)
    timing["trace_io_and_buffering"] = trace.logging_seconds if trace else 0.0
    elapsed = perf_counter() - started
    summary = dict(
        algorithm=config["experiment"],
        seed=seed,
        n_atoms=n_atoms,
        budget=budget,
        attempts=n_iter,
        accepted=accepted_count,
        best_energy=best,
        best_iteration=best_iteration,
        best_seconds=best_time,
        first_target=first_target,
        success=first_target is not None,
        stop_reason=reason,
        elapsed_seconds=elapsed,
        local_relaxations=local_relaxations,
        random_restarts=len(restarts) - 1,
        classification_calls=classify_calls,
        phases=len(phases),
        episodes=len(episodes),
        timing_seconds=timing,
        optimizer=optimizer,
        target=target,
        attempts_per_second=n_iter / elapsed,
        multipliers=multipliers,
        betas=betas,
        global_patience=global_patience,
        cutoff=cutoff,
        core_radius=core_radius,
        coordination_limit=coordination_limit,
        surface_method="mackay_radial" if "surface_fraction" in config else "coordination",
        surface_fraction=config.get("surface_fraction"),
        split_intermediate=split,
        layer_order=list(order),
        min_improvement=min_improvement,
        neutral_acceptance=(
            NEUTRAL_ACCEPTANCE if config.get("accept_neutral", True) else "reject_neutral"
        ),
        neutral_tolerance=min_improvement,
        metropolis_rule=(
            METROPOLIS_RULE
            if config.get("accept_neutral", True)
            else "reject_neutral_else_standard_metropolis"
        ),
        magnitude_distributions=magnitudes,
        perturbation_implementation=PERTURBATION_IMPLEMENTATION,
        coordinates=coordinates,
        trace_chunks=trace.chunk if trace else 0,
        stop_at_target=stop_at_target,
        restart_density=config["restart_density"],
        restart_min_separation=config["restart_min_separation"],
        surface_max_radial_cosine=config["surface_max_radial_cosine"],
    )
    if worker_link is not None:
        # A walker can have seen a target via adoption. The team reports the
        # first original discovery separately from the per-walker hit flags.
        summary.update(worker=worker_link.worker, adoptions=worker_link.adoptions,
                       first_discovery=worker_link.first_discovery)
        assert len(episodes) == len(restarts) + len(worker_link.adoptions)
    if directory is None:
        return LBHResult(best_coords, best, best_iteration, summary)
    write_json(directory / "run_summary.json", summary)
    return summary


@dataclass(frozen=True)
class LBHResult:
    """Best relaxed structure and diagnostics returned by a single walker.

    :ivar best_coords: Floating-point array of shape (N, 3) at the lowest energy.
    :ivar best_energy: Lowest total energy observed, including initialisations.
    :ivar best_iteration: Proposal count when that exact energy was first saved.
        This can differ from the first target hit within tolerance.
    :ivar summary: Walker statistics, settings, timing and first_target metadata.
        With no target, first_target is None and success is False.

    The dataclass freezes attribute assignment. Its array and dictionary remain
    mutable. Copy them before editing if the original result must be retained.
    """

    best_coords: np.ndarray
    best_energy: float
    best_iteration: int
    summary: dict


def layered_basin_hopping(
    problem: ProblemConfig,
    config: LBHConfig = LBHConfig(),
    seed: int = 7_530_001,
    *,
    target: float | None = None,
    stop_at_target: bool = False,
    directory: Path | str | None = None,
    coordinates: bool = False,
    chunk_size: int = 1000,
    progress_every: int = 0,
) -> LBHResult:
    """Minimise a cluster's energy with one independent LBH walker.

    :param problem: Physical model, number of atoms and local optimiser.
    :param config: Frozen LBHConfig. Its max_iter bounds proposal count.
    :param seed: Nonnegative integer controlling perturbations and restart seeds.
    :param target: Optional energy threshold. A hit occurs when the historical
        best is at most target + config.min_improvement.
    :param stop_at_target: Stop on the first hit, including an initial or restart
        structure. When False, keep searching and retain the first hit in summary.
    :param directory: New directory for this walker. None keeps the run in memory
        and skips the proposal CSV, coordinate snapshots and file-based reports.
    :param coordinates: Save per-proposal coordinate chunks when a directory is
        supplied. Even with False, a recorded run saves starts and best_coords.npy.
    :param chunk_size: Maximum buffered proposals per recorded chunk.
    :param progress_every: Print progress every N proposals. Zero disables it.
    :return: LBHResult with the best coordinates, energy, iteration and summary.
    :raises ValueError: For invalid settings, stopping without a target, coordinate
        tracing without a directory, or a malformed relaxed structure.
    :raises FileExistsError: If directory already exists.

    For a lean run, supply only problem, config and seed. The worker still
    tracks timing, phase and episode statistics in memory. Campaign-wide
    analysis and Excel export are handled by parallel_LBH.
    """
    from .lbh.settings import validate

    # Use the same validation as campaign runs without creating a process pool.
    options = BenchmarkConfig(
        workers=1,
        runs=1,
        seed_start=seed,
        target=target,
        reference_energy=None,
        stop_at_target=stop_at_target,
        coordinates=coordinates,
        chunk_size=chunk_size,
        progress_every=progress_every,
    )
    if coordinates and directory is None:
        raise ValueError("Coordinate tracing requires a new output directory")
    preset = validate(options.preset(problem, config))
    metadata = problem_metadata(problem)
    outcome = run_sequential(
        problem.n_atoms,
        seed,
        config.max_iter,
        directory,
        metadata,
        config=preset,
        problem_factory=lambda n, opt: problem,
    )
    if directory is None:
        return outcome
    return LBHResult(
        np.load(Path(directory) / "best_coords.npy", allow_pickle=False),
        outcome["best_energy"],
        outcome["best_iteration"],
        outcome,
    )


def problem_metadata(problem):
    """Describe a configured problem for inclusion in the run summary.

    :param problem: ProblemConfig already bound to its optimiser.
    :return: Potential name and parameters, plus configuration and wrapper source
        information. For a partial, inspect the underlying callable.
    """
    wrapper = problem.local_optimizer_wrapper
    return dict(
        mode="repo",
        name="ProblemConfig.local_optimizer_wrapper",
        config_source=source_info(type(problem)),
        wrapper_source=source_info(getattr(wrapper, "func", wrapper)),
        potential=problem.potential_function_type,
        potential_parameters=list(problem.potential.potential_parameters),
    )
