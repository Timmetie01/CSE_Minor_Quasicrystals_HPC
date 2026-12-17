"""V13 collective cyclic layered basin hopping with complete random restarts.

Normal search is unchanged from V12: radial layers, independent scaled-beta
magnitudes, surface inward-biased directions, unrestricted local relaxation,
and layer-specific Metropolis acceptance. Layer patience scales with layer
population; phase stagnation switches surface -> intermediate -> core.

After 5,000 attempted proposals without cumulative historical global-best
improvement of at least 1e-5, generate a fresh random spherical cluster with
repository random_cluster (density 0.5, minimum separation 0.8*r0), relax it,
and accept that state unconditionally. Preserve the historical best, including
any better minimum found by the restart relaxation. Resume from surface with
both stagnation counters reset. No escape mode, cyclic restart layer, or
best-state restoration. The proposal RNG is never reseeded.

A restart requires an additional local relaxation but is not a perturbation
or Metropolis acceptance. Skip restarts when the target is already reached or
no proposal budget remains. The initial relaxation and restart relaxations
are separately accounted for in the logs and included in timed wall time.
Only BHConfig.max_iter is used; scalar beta, delta and restart_patience are
ignored. No ML training or databank writes are performed.
"""

from collections.abc import Mapping
from time import perf_counter

import numpy as np

from .config import BHConfig, ProblemConfig

LAYERS = ("surface", "intermediate", "core")
MIN_IMPROVEMENT = 1e-5
DEFAULT_GLOBAL_PATIENCE = 5_000
ALGORITHM = "cyclic_layered_basin_hopping_v13"
RESTART_DENSITY = 0.5
RESTART_MIN_SEPARATION = 0.8
SURFACE_MAX_RADIAL_COSINE = 0.5

# Collective strategy: independent magnitudes for every atom in the active layer.
COLLECTIVE_DISPLACEMENT_BOUNDS = {
    "surface": (0.0, 1.0),
    "intermediate": (0.0, 1.0),
    "core": (0.125, 1.125),
}

# Shape parameters of the unit-interval beta distribution. These are unrelated
# to the Metropolis inverse temperatures below. Beta(1, 1) is uniform.
# Concentration alpha + gamma = 4, unchanged from V12 normal mode.
COLLECTIVE_BETA_SHAPES = {
    "surface": (1.7, 2.3),
    "intermediate": (1.9, 2.1),
    "core": (2.0, 2.0),
}

# Override inverse temperatures per run using layer_betas.
DEFAULT_LAYER_BETAS = {
    "surface": 2.0,
    "intermediate": 1.2,
    "core": 1.0,
}

# Phase patience scales with the active layer population.
DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS = {
    "surface": 2.0,
    "intermediate": 3.0,
    "core": 2.0,
}


def classify_layers(coords: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Partition atom indices by squared distance from the cluster centre.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Current locally relaxed coordinates, with at least five atoms.

    Returns
    -------
    centre : ndarray, shape (3,)
        Arithmetic mean of the coordinates.
    layers : dict[str, ndarray]
        Disjoint index arrays for surface, intermediate and core. The core
        and surface counts are rounded down; the middle receives the remainder.
        Atoms tied at a boundary may be assigned to either adjacent layer.

    Notes
    -----
    argpartition finds the two rank boundaries without fully sorting the
    atoms. No pairwise distances or square roots are needed. Recompute only
    when the current coordinates change (after acceptance or random restart).
    """
    n_atoms = len(coords)
    if n_atoms < 5:
        raise ValueError("Layered BH requires at least five atoms.")

    centre = coords.mean(axis=0)
    squared_distances = np.sum((coords - centre) ** 2, axis=1)

    n_core = n_atoms * 20 // 100
    n_surface = n_atoms * 30 // 100
    surface_start = n_atoms - n_surface

    indices = np.argpartition(squared_distances, (n_core, surface_start))
    layers = {
        "core": indices[:n_core],
        "intermediate": indices[n_core:surface_start],
        "surface": indices[surface_start:],
    }
    return centre, layers


def sample_direction(radial_vector: np.ndarray, layer: str, rng) -> np.ndarray:
    """Sample a unit displacement direction uniformly over allowed solid angles.

    radial_vector is the original atom position minus the original cluster
    centre, not the displacement vector. For the surface, exclude only the
    outward cone with half-angle 60 degrees. All inward directions are allowed.
    The other layers use isotropic directions in Cartesian coordinates.

    rng supplies NumPy's uniform method (a Generator or np.random).
    Returns a unit vector of shape (3,). At the exact centre the radial
    direction is undefined, so the isotropic distribution is used instead.
    """
    phi = rng.uniform(0.0, 2 * np.pi)

    if layer == "surface":
        radius = np.linalg.norm(radial_vector)
        if radius > 0.0:
            # Build an orthonormal frame around the outward radial axis.
            radial = radial_vector / radius
            reference = np.zeros(3)
            reference[np.argmin(np.abs(radial))] = 1.0
            tangent_1 = np.cross(radial, reference)
            tangent_1 /= np.linalg.norm(tangent_1)
            tangent_2 = np.cross(radial, tangent_1)

            # A uniform cosine, not a uniform polar angle, gives uniform
            # directions per unit solid angle. No rejection sampling needed.
            u = rng.uniform(-1.0, SURFACE_MAX_RADIAL_COSINE)
            tangent_length = np.sqrt(1.0 - u * u)
            return u * radial + tangent_length * (
                np.cos(phi) * tangent_1 + np.sin(phi) * tangent_2
            )

    # Isotropic direction: use the Cartesian z-axis as the polar axis.
    z = rng.uniform(-1.0, 1.0)
    xy = np.sqrt(1.0 - z * z)
    return np.array([xy * np.cos(phi), xy * np.sin(phi), z])


def perturb_all_atoms(coords, centre, layer, atom_indices, rng, record=False,
                      *, beta_shapes=None):
    """Simultaneously perturb every atom in the active layer.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Current locally relaxed cluster. It is not modified in place.
    centre : ndarray, shape (3,)
        Centre of the original cluster, used to define radial directions.
    layer : str
        Active layer: surface, intermediate or core.
    atom_indices : ndarray
        All indices belonging to the active layer; must not be empty.
    rng : NumPy Generator or np.random module
        Random source for independent magnitudes and directions.
    record : bool
        Whether to collect the geometry of the proposed move.
    beta_shapes : mapping or None
        Per-layer (alpha, gamma) pairs. None selects the frozen V13 shapes.

    Returns
    -------
    candidate : ndarray, shape (N, 3)
        Copy of coords with every active-layer atom displaced. Atoms outside
        the active layer are unchanged until subsequent local relaxation.
    proposal : dict or None
        When record=True, the selected indices, count, displacement magnitudes
        and radial cosines. List entries refer to the same selected atoms.
        A radial cosine is None for an atom exactly at the cluster centre.

    Notes
    -----
    For each atom, sample X ~ Beta(alpha, gamma) independently and transform
    D = lower + (upper - lower) * X. Bounds and shapes are read from
    COLLECTIVE_DISPLACEMENT_BOUNDS and the supplied beta_shapes mapping.
    Defaults are COLLECTIVE_BETA_SHAPES, with concentration 4
    and means (0.425, 0.475, 0.625).
    These are independent per-atom draws, not a shared proposal intensity.
    Each direction is drawn by sample_direction using the original geometry.
    The entire proposal undergoes one subsequent unrestricted relaxation and
    one Metropolis decision. No global BHConfig.delta cap is applied.
    """
    n_moved = len(atom_indices)
    if n_moved == 0:
        raise ValueError("The active layer must contain at least one atom.")
    lower, upper = COLLECTIVE_DISPLACEMENT_BOUNDS[layer]
    shapes = COLLECTIVE_BETA_SHAPES if beta_shapes is None else beta_shapes
    alpha, gamma = shapes[layer]
    magnitudes = lower + (upper - lower) * rng.beta(alpha, gamma, size=n_moved)
    candidate = coords.copy()
    radial_cosines = [] if record else None

    for idx, magnitude in zip(atom_indices, magnitudes):
        radial_vector = coords[idx] - centre
        direction = sample_direction(radial_vector, layer, rng)
        candidate[idx] += magnitude * direction

        if record:
            radius = np.linalg.norm(radial_vector)
            cosine = (
                float(np.clip(
                    np.dot(direction, radial_vector) / radius, -1, 1
                ))
                if radius > 0 else None
            )
            radial_cosines.append(cosine)

    proposal = None

    if record:
        proposal = {
            "atom_indices": atom_indices.tolist(),
            "n_perturbed_atoms": n_moved,
            "displacement_magnitudes": magnitudes.tolist(),
            "radial_cosines": radial_cosines,
        }

    return candidate, proposal


def _relax_and_evaluate(coords, problem_config, pair_indices):
    """Relax once using ProblemConfig and sum the configured pair potential.

    coords is a disposable candidate (the optimiser may modify it in place).
    pair_indices is the precomputed upper-triangle index tuple (i < j), so
    every pair is counted once. Both configured LJ and tapered OP support
    array-valued distance inputs. Returns relaxed coordinates and total
    energy; raises ValueError for invalid/non-finite results.

    The pairwise energy evaluation is required for acceptance, not for layer
    classification. The configured optimiser returns coordinates only, so
    its internal energy and convergence flag cannot be reused here.
    """
    relaxed = np.asarray(problem_config.local_optimizer_wrapper(coords), dtype=float)
    if relaxed.shape != (problem_config.n_atoms, 3) or not np.isfinite(relaxed).all():
        raise ValueError("Local optimiser returned invalid coordinates.")
    i, j = pair_indices
    distances = np.linalg.norm(relaxed[i] - relaxed[j], axis=1)
    if np.any(distances == 0.0):
        raise ValueError("Local relaxation returned coincident atoms.")
    energy = float(np.sum(problem_config.potential_function(distances)))
    if not np.isfinite(energy):
        raise ValueError("Local relaxation returned non-finite energy.")
    return relaxed, energy


def _generate_restart(problem_config, rng):
    """Return fresh coordinates and their reproducible generator seed.

    Use the same repository initializer and physical constraints as the
    benchmark's initial cluster. Import lazily to avoid coupling the proposal
    code to feature extraction until a restart is actually required. The seed
    comes from the existing RNG; random_cluster uses its own local generator.
    No global RNG is reseeded and no previous coordinates are used.
    """
    from .feature_extraction import random_cluster

    draw = rng.integers if hasattr(rng, "integers") else rng.randint
    seed = int(draw(0, 2**32, dtype=np.uint32))
    coords = random_cluster(problem_config, density=RESTART_DENSITY,
                            min_separation=RESTART_MIN_SEPARATION, seed=seed)
    coords = np.array(coords, dtype=float, copy=True)
    if coords.shape != (problem_config.n_atoms, 3) or not np.isfinite(coords).all():
        raise ValueError("Random restart returned invalid coordinates.")
    return coords, seed


def layered_basin_hopping(
    input_coords: np.ndarray,
    problem_config: ProblemConfig,
    bh_config: BHConfig,
    timed: bool = False,
    *,
    perturbation_func=perturb_all_atoms,
    target_energy: float | None = None,
    tolerance: float = 1e-5,
    observations: list[dict] | None = None,
    rng: np.random.Generator | None = None,
    patience_multipliers: Mapping[str, float] | None = None,
    layer_betas: Mapping[str, float] | None = None,
    global_patience: int | None = DEFAULT_GLOBAL_PATIENCE,
) -> tuple[np.ndarray, float, int, int, float | None, float | None]:
    """Optimise an atomic cluster with collective LBH and random restarts.

    Parameters
    ----------
    input_coords : ndarray, shape (N, 3)
        Initial coordinates, copied before relaxation. At least five atoms.
    problem_config : ProblemConfig
        Physical configuration, pair potential and local optimiser wrapper.
    bh_config : BHConfig
        max_iter is the maximum number of attempted perturbations; its other
        parameters are not used by LBH.
    timed : bool
        Measure elapsed wall time and time to best, including initial and
        random-restart relaxations, generation and observation logging.
    perturbation_func : callable
        Accepts (coords, centre, layer, atom_indices, rng, record=False) and
        returns (candidate_coords, proposal_metadata). Must not modify the
        current coordinates in place. Defaults to collective scaled-beta moves.
        With logging enabled, metadata must contain the geometry fields
        documented by perturb_all_atoms.
    target_energy : float or None
        Optional explicit target; stop once the historical best is at or below
        target_energy + tolerance (including initial/restart relaxation hits).
    tolerance : float
        Nonnegative energy tolerance for target attainment.
    observations : list of dict or None
        Append one observation per attempted perturbation, never an extra row
        for a restart. Proposal fields (delta_energy, accepted, success,
        phase_best_energy, stagnation, relaxation_time) exclude restart effects.
        proposal_best_energy and global_stagnation describe the state after the
        proposal and before any restart. best_energy and new_global_best include
        any restart improvement; proposal_new_global_best and
        restart_new_global_best distinguish its source. episode and
        episode_best_energy refer to the outgoing episode. On restart rows,
        restart_seed, restart_energy, restart_generation_time and
        restart_relaxation_time describe the new independently relaxed cluster.
        restart_to_layer is surface on restart rows and empty otherwise.
        search_mode and escape_steps_remaining are compatibility columns:
        always normal and zero. No files are written by this optimiser.
    rng : numpy.random.Generator or None
        Random source. None uses NumPy's global RNG for compatibility with
        np.random.seed. Neither normal proposals nor restarts reseed it.
    patience_multipliers : mapping or None
        Positive finite per-layer multipliers. Default (2, 3, 2); actual
        patience is max(1, floor(multiplier * layer population)).
    layer_betas : mapping or None
        Finite nonnegative per-layer inverse temperatures, default (2,1.2,1).
    global_patience : int or None
        Attempts without cumulative improvement of the historical global best
        by at least MIN_IMPROVEMENT. Default 5000; None disables random restarts.
        Local progress within a new episode does not reset global patience
        unless it improves the all-time best. Both anchors are reset on restart.

    Returns
    -------
    (best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time)
        Historical best relaxed coordinates and energy; proposal counts only;
        times are None unless timed=True. Initial and restart relaxations do
        not increment n_iter or n_accepted. Each restart adds one relaxation.

    Notes
    -----
    Downhill/equal proposals are accepted; uphill proposals use exp(-beta*dE).
    This is energy-only basin hopping, not Hastings-corrected sampling.
    Phase patience uses cumulative improvement relative to the phase anchor.
    Ordinary layer switches preserve the current accepted state. A random
    restart takes precedence over a simultaneous phase switch, replaces all
    coordinates unconditionally, and begins a new surface phase. No restart
    is performed after a target hit or on the final allowed proposal.
    """
    coords = np.array(input_coords, dtype=float, copy=True)
    if coords.shape != (problem_config.n_atoms, 3) or not np.isfinite(coords).all():
        raise ValueError("Input must contain finite coordinates of shape (N, 3).")
    if len(coords) < 5:
        raise ValueError("Layered BH requires at least five atoms.")
    if not isinstance(timed, (bool, np.bool_)):
        raise TypeError("timed must be a boolean.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative.")
    if target_energy is not None and not np.isfinite(target_energy):
        raise ValueError("target_energy must be finite.")
    if not callable(perturbation_func):
        raise TypeError("perturbation_func must be callable.")

    if global_patience is not None and (
            isinstance(global_patience, (bool, np.bool_))
            or not isinstance(global_patience, (int, np.integer))
            or global_patience <= 0):
        raise ValueError("global_patience must be a positive integer or None.")

    # Resolve and copy the default mappings so callers cannot change them mid-run.
    multipliers = dict(DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS
                       if patience_multipliers is None else patience_multipliers)
    betas = dict(DEFAULT_LAYER_BETAS if layer_betas is None else layer_betas)
    if set(betas) != set(LAYERS):
        raise ValueError("layer_betas must contain surface, intermediate and core.")
    for layer, beta in betas.items():
        if (isinstance(beta, (bool, np.bool_))
                or not isinstance(beta, (int, float, np.integer, np.floating))
                or not np.isfinite(beta) or beta < 0):
            raise ValueError(f"Beta for {layer} must be finite and non-negative.")
    if set(multipliers) != set(LAYERS):
        raise ValueError("patience_multipliers must contain surface, intermediate and core.")
    for layer, multiplier in multipliers.items():
        if (isinstance(multiplier, (bool, np.bool_))
                or not isinstance(multiplier, (int, float, np.integer, np.floating))
                or not np.isfinite(multiplier) or multiplier <= 0):
            raise ValueError(f"Patience multiplier for {layer} must be positive and finite.")

    rng = np.random if rng is None else rng
    record = observations is not None
    start_time = perf_counter() if timed else None
    pair_indices = np.triu_indices(len(coords), k=1)

    # Initial relaxation establishes the current, phase-best and global-best
    # energies. The original input coordinates remain untouched.
    coords, energy = _relax_and_evaluate(coords, problem_config, pair_indices)
    centre, layers = classify_layers(coords)
    # Layer populations are fixed by N, so patience only needs computing once.
    patience_by_layer = {
        layer: max(1, int(multipliers[layer] * len(layers[layer])))
        for layer in LAYERS
    }
    best_coords, best_energy = coords.copy(), energy
    phase_best = improvement_anchor = energy
    global_anchor = best_energy
    global_stagnation = 0
    time_to_best = perf_counter() - start_time if timed else None
    layer_index = 0
    episode = 1
    episode_best = energy
    stagnation = n_iter = n_accepted = 0

    while n_iter < bh_config.max_iter:
        if target_energy is not None and best_energy <= target_energy + tolerance:
            break

        layer = LAYERS[layer_index]
        patience = patience_by_layer[layer]
        n_iter += 1
        active_beta = betas[layer]
        candidate, proposal = perturbation_func(
            coords, centre, layer, layers[layer], rng, record
        )
        # Relax the entire cluster once, regardless of the number of
        # atoms displaced by the selected perturbation function.
        relax_start = perf_counter() if record else None
        candidate, new_energy = _relax_and_evaluate(candidate, problem_config, pair_indices)
        relax_time = perf_counter() - relax_start if record else None
        delta_energy = new_energy - energy
        energy_before = energy

        # Energy-only Metropolis acceptance at the active layer's beta.
        # Short-circuit downhill/equal moves; exp is evaluated only for dE > 0.
        accepted = (
            delta_energy <= 0.0
            or rng.random() < np.exp(-active_beta * delta_energy)
        )

        new_global_best = False
        if accepted:
            n_accepted += 1
            coords, energy = candidate, new_energy
            centre, layers = classify_layers(coords)
            phase_best = min(phase_best, energy)
            episode_best = min(episode_best, energy)
            if energy < best_energy:
                best_coords, best_energy = coords.copy(), energy
                new_global_best = True
                if timed:
                    time_to_best = perf_counter() - start_time

        # Count attempted moves, not just rejected moves. Sub-threshold
        # improvements accumulate against the anchor until they reach 1e-5.
        if improvement_anchor - phase_best >= MIN_IMPROVEMENT:
            improvement_anchor = phase_best
            stagnation = 0
        else:
            stagnation += 1

        # Global patience spans all layers. As with phase patience, small
        # improvements accumulate against an anchor instead of resetting
        # the counter for numerical-scale changes.
        if global_anchor - best_energy >= MIN_IMPROVEMENT:
            global_anchor = best_energy
            global_stagnation = 0
        else:
            global_stagnation += 1

        # Save proposal-only values before the restart may change state.
        proposal_best = best_energy
        proposal_record = new_global_best
        outgoing_phase_best, outgoing_stagnation = phase_best, stagnation
        outgoing_global_stagnation = global_stagnation
        outgoing_episode, outgoing_episode_best = episode, episode_best
        target_hit = target_energy is not None and best_energy <= target_energy + tolerance
        global_restart = (global_patience is not None
                          and global_stagnation >= global_patience
                          and n_iter < bh_config.max_iter and not target_hit)
        switch_layer = not global_restart and stagnation >= patience
        restart_seed = restart_energy = restart_generation_time = restart_relaxation_time = None
        restart_record = False
        if global_restart:
            # Replace the current state completely. The historical global best
            # remains intact even when the newly relaxed cluster is much worse.
            generation_start = perf_counter() if record else None
            fresh, restart_seed = _generate_restart(problem_config, rng)
            restart_generation_time = perf_counter() - generation_start if record else None
            restart_start = perf_counter() if record else None
            coords, energy = _relax_and_evaluate(fresh, problem_config, pair_indices)
            restart_relaxation_time = perf_counter() - restart_start if record else None
            restart_energy = energy
            if energy < best_energy:
                best_coords, best_energy = coords.copy(), energy
                restart_record = True
                if timed:
                    time_to_best = perf_counter() - start_time
            centre, layers = classify_layers(coords)
            layer_index = 0
            phase_best = improvement_anchor = energy
            global_anchor = best_energy
            stagnation = global_stagnation = 0
            episode += 1
            episode_best = energy
        elif switch_layer:
            layer_index = (layer_index + 1) % len(LAYERS)
            phase_best = improvement_anchor = energy
            stagnation = 0

        if record:
            observations.append({
                "iteration": n_iter, "layer": layer, "patience": patience,
                **proposal,
                "energy_before": energy_before, "energy_after_optimization": new_energy,
                "delta_energy": delta_energy, "success": bool(delta_energy < -MIN_IMPROVEMENT),
                "accepted": bool(accepted), "new_global_best": bool(proposal_record or restart_record),
                "phase_best_energy": outgoing_phase_best, "best_energy": best_energy,
                "stagnation": outgoing_stagnation, "switch_layer": switch_layer,
                "relaxation_time": relax_time,
                "global_stagnation": outgoing_global_stagnation,
                "global_restart": global_restart,
                "restart_to_layer": "surface" if global_restart else "",
                "search_mode": "normal", "metropolis_beta": active_beta,
                "escape_steps_remaining": 0,
                "episode": outgoing_episode, "episode_best_energy": outgoing_episode_best,
                "proposal_best_energy": proposal_best,
                "proposal_new_global_best": proposal_record,
                "restart_seed": restart_seed, "restart_energy": restart_energy,
                "restart_generation_time": restart_generation_time,
                "restart_relaxation_time": restart_relaxation_time,
                "restart_new_global_best": restart_record,
            })

    total_time = perf_counter() - start_time if timed else None
    return best_coords, best_energy, n_iter, n_accepted, time_to_best, total_time
