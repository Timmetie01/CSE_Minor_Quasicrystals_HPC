"""Reusable independent, cyclic, fully observed layered basin hopping."""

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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def source_info(obj):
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
    # Prefer the exact explicit settings the user just restored in V26_ALL.
    # Otherwise use the repository's existing ProblemConfig, as original V20 did.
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
    from src.main_code.classes import LennardJones

    potential = LennardJones()
    if optimizer["mode"] == "repo":
        return ProblemConfig(n_atoms=n_atoms, potential=potential)
    from src.main_code.local_optimizers.bfgs import lbfgs_njit

    def relax(coords):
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
    """Same evaluation as frozen V13, with separate timing of optimizer and energy."""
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
    """Full precision coordinate data in bounded uncompressed NPZ chunks;
    CSV contains one row per proposal. One writer, one run directory.
    No extra RNG and no compression inside timed search. Chunk size controls
    transient RAM, not the data retained.
    """

    def __init__(self, directory, n_atoms, chunk_size, coordinates=True):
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
        self.flush()
        self.file.close()


def geometry_stats(before, candidate, centre, moved):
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
    n_atoms, seed, budget, directory, optimizer, *, config, problem_factory=make_problem
):
    """One independent walker: all search parameters are supplied explicitly.
    No shared state; config is passed to each spawned process.
    """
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
        nonlocal local_relaxations
        y, e, tr, te = relax_and_evaluate(x, problem, pairs)
        timing["local_optimizer"] += tr
        timing["energy_evaluation"] += te
        local_relaxations += 1
        return y, e, tr, te

    def fresh(iteration, kind):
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

    coords, energy = fresh(0, "initial")
    centre, layers = classify(coords)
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
        index = next_nonempty(layers, start_at)
        name = order[index]
        return index, entry_patiences(layers, multipliers)[name], len(phases) + 1, reason

    layer_index, patience, phase_id, phase_reason = enter_phase(0, "initial")
    phase_best = phase_anchor = energy
    phase_entry_sizes = layer_sizes(layers)
    phase_accepted = 0
    episode_accepted = 0

    def close_phase(reason):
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
            delta = trial_energy - before_energy
            if not config.get("accept_neutral", True) and abs(delta) <= min_improvement:
                probability = 0.0
                uniform = None
                accepted = False
            else:
                probability = 1.0 if delta <= 0 else float(np.exp(-betas[layer] * delta))
                uniform = None if delta <= 0 else float(rng.random())
                accepted = delta <= 0 or uniform < probability
            classification_time = 0.0
            if accepted:
                coords, energy = relaxed, trial_energy
                accepted_count += 1
                episode_accepted += 1
                phase_accepted += 1
                t = perf_counter()
                centre, layers = classify(coords)
                classification_time = perf_counter() - t
                phase_best, episode_best = min(phase_best, energy), min(episode_best, energy)
                if energy < best:
                    best, best_coords, best_iteration = energy, coords.copy(), n_iter
                    best_time = perf_counter() - started
                    records.append(
                        dict(
                            iteration=n_iter,
                            kind="proposal",
                            layer=layer,
                            energy=best,
                            elapsed=best_time,
                        )
                    )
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
                break
            if action == "random_restart":
                close_phase(action)
                close_episode(action)
                coords, energy = fresh(n_iter, action)
                centre, layers = classify(coords)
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
    if directory is None:
        return LBHResult(best_coords, best, best_iteration, summary)
    write_json(directory / "run_summary.json", summary)
    return summary


@dataclass(frozen=True)
class LBHResult:
    """Best relaxed coordinates, their energy and iteration, and walker diagnostics."""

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
    """Run one walker. Omit directory to avoid writing files.

    A directory must be new. A supplied problem always uses its own optimiser.
    """
    from .lbh.settings import validate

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
    """Include the effective wrapper, even when it is a partial."""
    wrapper = problem.local_optimizer_wrapper
    return dict(
        mode="repo",
        name="ProblemConfig.local_optimizer_wrapper",
        config_source=source_info(type(problem)),
        wrapper_source=source_info(getattr(wrapper, "func", wrapper)),
        potential=problem.potential_function_type,
        potential_parameters=list(problem.potential.potential_parameters),
    )
