"""Define the physical problem and immutable settings for basin hopping.

ProblemConfig binds the potential and local optimiser. Standard basin hopping
uses BHConfig, with MLConfig for candidate selection. Layered basin hopping
uses one LBHConfig containing three LayerConfig instances. ParallelConfig sets
seeds, concurrency and cooperation. BenchmarkConfig sets reporting options.

Use lbh_defaults(problem, workers=4) for a cooperative team or pass sequential=True
for one independent walker. Raw config constructors remain available for
explicit settings. To override just one layer of the selected profile::

    from dataclasses import replace
    search, team, benchmark = lbh_defaults(problem, workers=4)
    warmer = replace(search, surface=replace(search.surface, beta=1.8))

The live coordinates, random generator and patience counters belong to each
walker. No walker needs to mutate these configuration objects.
"""

from dataclasses import dataclass, field
from functools import partial
from math import isfinite
from numbers import Integral, Real
from typing import Callable, NamedTuple

import numpy as np
from src.main_code.local_optimizers.bfgs import lbfgs_njit


def _validate_finite_real(name: str, value: Real) -> None:
    """Check that value is a finite real number, excluding boolean inputs.

    :param name: Field name used in validation errors.
    :param value: Value to check.
    :raises TypeError: If value is boolean or is not a real number.
    :raises ValueError: If value is infinite or NaN.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_positive_real(name: str, value: Real) -> None:
    """Apply the finite-real check and require value > 0 for the named field."""
    _validate_finite_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_positive_integer(name: str, value: Integral) -> None:
    """Require a positive integer for the named field and reject booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _default_local_optimizer(
    coords: np.ndarray,
    potential_derivative_njit: Callable,
    potential_func_njit: Callable,
) -> np.ndarray:
    """
    Relax an atomic cluster using the Numba-compiled L-BFGS
    local optimiser.

    :param coords: np.ndarray
        Initial atomic coordinates of shape (N, 3).

    :param potential_derivative_njit: Callable
        Numba-compiled derivative of the configured pair potential.

    :param potential_func_njit: Callable
        Numba-compiled configured pair potential.

    :return: np.ndarray
        Locally optimised atomic coordinates of shape (N, 3).

    Only the optimised coordinates are returned to maintain
    compatibility with the basin-hopping local optimiser interface.
    """
    return lbfgs_njit(
        coords,
        potential_derivative_njit=potential_derivative_njit,
        potential_func_njit=potential_func_njit,
    )[0]


@dataclass(frozen=True)
class BHConfig:
    """
    Configuration parameters for the basin-hopping algorithm.

    Applicable to both standard and XGBoost-assisted basin hopping.

    :param beta: float
        Inverse temperature parameter used in the Metropolis
        acceptance criterion. Must be finite and non-negative.
        Default is 1.0.

    :param delta: float
        Maximum Euclidean displacement magnitude of a randomly perturbed
        atom. Must be finite and positive. The potential-specific lower
        bound is enforced by random_perturbation(). Default is 3.5.

    :param max_iter: int
        Maximum number of basin-hopping iterations.
        Must be a positive integer. Default is 5000.

    :param restart_patience: int
        Number of iterations without a meaningful improvement
        in the best energy discovered since the most recent
        random restart.

        The stagnation counter is reset when the episode best
        improves cumulatively by at least RESTART_MIN_IMPROVEMENT.

        Random restarts reset the episode best but preserve
        the global best coordinates and energy.

        Must be a positive integer. Default is 100.
        Restarts remain bounded by the iteration budget.

    :raises TypeError:
        If parameters have invalid data types.

    :raises ValueError:
        If parameter values are outside their valid ranges.
    """

    beta: float = 1.0
    delta: float = 3.5
    max_iter: int = 5000
    restart_patience: int = 100

    def __post_init__(self):
        """Validate basin-hopping parameters after initialisation."""

        _validate_finite_real("beta", self.beta)
        if self.beta < 0:
            raise ValueError("beta must be non-negative")

        _validate_positive_real("delta", self.delta)
        _validate_positive_integer("max_iter", self.max_iter)
        _validate_positive_integer("restart_patience", self.restart_patience)


@dataclass(frozen=True)
class ProblemConfig:
    """
    Configuration parameters defining the physical optimisation problem.

    The physical potential is supplied as a configured Potential
    object. Structural parameters are automatically determined
    according to the selected potential and its parameters.

    :param n_atoms: int
        Number of atoms in the cluster.
        Must be a positive integer.

    :param potential: Potential
        Object containing the pair potential function, its derivative,
        potential type identifier and physical parameters.

    :param local_optimizer_wrapper: Callable or None
        Configured local optimisation function accepting atomic
        coordinates and returning optimised coordinates.
        If None, the Numba-compiled L-BFGS optimiser (lbfgs_njit)
        is configured automatically using the compiled potential
        and derivative functions of the supplied Potential object.

    :ivar potential_function: Callable
        Pair potential function retrieved from the Potential object.

    :ivar potential_derivative_function: Callable
        First derivative of the pair potential retrieved from
        the Potential object.

    :ivar potential_function_type: str
        Potential type identifier retrieved from the Potential object.

    :ivar characteristic_distance: float
        Characteristic interatomic distance used to determine
        initial cluster dimensions and minimum atomic separation.

    :ivar cutoff: float
        First coordination shell cutoff.

    :ivar second_cutoff: float
        Outer boundary of the second coordination shell.

    :raises TypeError:
        If n_atoms is not an integer, the potential object does
        not provide the required interface or the local optimiser
        is neither callable nor None.

    :raises ValueError:
        If the number of atoms is non-positive, the potential
        type is unsupported or physical parameters are invalid.

    :raises NotImplementedError:
        If the structural parameters for the selected potential
        have not yet been configured.
    """

    # User-defined parameters
    n_atoms: int
    potential: object
    local_optimizer_wrapper: Callable | None = None

    # Automatically determined parameters
    characteristic_distance: float = field(init=False)
    cutoff: float = field(init=False)
    second_cutoff: float = field(init=False)

    @property
    def potential_function(self) -> Callable:
        """Return the configured pair potential function."""
        return self.potential.potential_func

    @property
    def potential_derivative_function(self) -> Callable:
        """Return the derivative of the configured pair potential."""
        return self.potential.potential_derivative

    @property
    def potential_function_type(self) -> str:
        """Return the configured potential type identifier."""
        return self.potential.potential_str

    def __post_init__(self):
        """
        Validate user-defined parameters, initialise potential-specific
        structural parameters and configure the local optimiser.

        :raises TypeError:
            If the number of atoms, potential object, physical
            parameters or local optimiser have invalid types.

        :raises ValueError:
            If the number of atoms, potential type, physical parameters
            or structural distance parameters are invalid.

        :raises NotImplementedError:
            If the structural parameters for the selected potential
            have not yet been configured.
        """

        _validate_positive_integer("n_atoms", self.n_atoms)

        # Validate the Potential object's required attributes
        required_attributes = (
            "potential_func",
            "potential_derivative",
            "potential_str",
            "potential_parameters",
        )

        for attribute in required_attributes:
            if not hasattr(self.potential, attribute):
                raise TypeError(f"Potential object must provide '{attribute}'")

        # Validate potential functions
        if not callable(self.potential_function):
            raise TypeError("potential_function must be callable")

        if not callable(self.potential_derivative_function):
            raise TypeError("potential_derivative_function must be callable")

        # Validate potential type
        if not isinstance(self.potential_function_type, str):
            raise TypeError("potential_function_type must be a string")

        # Validate local optimiser
        if self.local_optimizer_wrapper is not None and not callable(self.local_optimizer_wrapper):
            raise TypeError("local_optimizer_wrapper must be callable or None")

        # Lennard-Jones potential
        if self.potential_function_type == "LJ":
            epsilon, sigma = self.potential.potential_parameters

            # Validate Lennard-Jones parameters.
            _validate_positive_real("epsilon", epsilon)
            _validate_positive_real("sigma", sigma)

            characteristic_distance = 2 ** (1 / 6) * sigma
            cutoff = 1.35 * sigma
            second_cutoff = 2.0 * sigma

        # Tapered oscillating pair potential
        elif self.potential_function_type == "OP":
            frequency, phase_shift = self.potential.potential_parameters
            _validate_finite_real("frequency", frequency)
            _validate_finite_real("phase_shift", phase_shift)

            # Structural parameters currently only defined for standard OP
            if not (
                np.isclose(frequency, 7.5, rtol=0, atol=1e-12)
                and np.isclose(phase_shift, 0.59, rtol=0, atol=1e-12)
            ):
                raise NotImplementedError(
                    "OP distance parameters are currently only configured "
                    "for frequency=7.5 and phase_shift=0.59"
                )

            characteristic_distance = 1.717262522
            cutoff = 2.141793928
            second_cutoff = 2.920406944

        else:
            raise ValueError("potential_function_type must be 'LJ' or 'OP'")

        # Validate characteristic distance
        if not np.isfinite(characteristic_distance) or characteristic_distance <= 0:
            raise ValueError("characteristic_distance must be finite and positive")

        # Validate first coordination shell cutoff
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")

        # Validate second coordination shell cutoff
        if not np.isfinite(second_cutoff) or second_cutoff <= cutoff:
            raise ValueError("second_cutoff must be finite and greater than cutoff")

        # Configure the default Numba-compiled local optimiser
        if self.local_optimizer_wrapper is None:
            potential_func_njit = getattr(self.potential, "potential_func_njit", None)

            potential_derivative_njit = getattr(self.potential, "potential_derivative_njit", None)

            if not (callable(potential_func_njit) and callable(potential_derivative_njit)):
                raise ValueError(
                    "The default local optimiser requires Numba-compiled "
                    "potential and derivative functions. Alternatively, "
                    "provide an explicit local_optimizer_wrapper."
                )

            local_optimizer = partial(
                _default_local_optimizer,
                potential_derivative_njit=potential_derivative_njit,
                potential_func_njit=potential_func_njit,
            )

            object.__setattr__(self, "local_optimizer_wrapper", local_optimizer)
        # Initialise immutable structural attributes
        object.__setattr__(self, "characteristic_distance", characteristic_distance)

        object.__setattr__(self, "cutoff", cutoff)

        object.__setattr__(self, "second_cutoff", second_cutoff)


@dataclass(frozen=True)
class MLConfig:
    """
    Configuration parameters for XGBoost-assisted basin hopping.

    :param n_pert_candidates: int
        Number of random perturbation candidates generated
        at each basin-hopping iteration.

        Must be a positive integer. Default is 80.

    :param n_training_clusters: int
        Maximum number of distinct smaller cluster sizes
        used for generalised model training.

        Must be a positive integer. Default is 10.

    :param selection_strategy: str
        Strategy used to select perturbation candidates.

        Available strategies:
        - "probabilistic"
        - "hybrid"
        - "greedy"

        Default is "hybrid".

    :param record_databank: bool
        Whether eligible XGBoost-assisted basin-hopping trajectories
        are recorded in the generalised XGBoost databank.

        Default is True. Disable during controlled benchmarking.

    :raises TypeError:
        If parameters have invalid data types.

    :raises ValueError:
        If parameters are outside their valid ranges.
    """

    n_pert_candidates: int = 80
    n_training_clusters: int = 10
    selection_strategy: str = "hybrid"
    record_databank: bool = True

    def __post_init__(self):
        """Validate XGBoost-assisted basin-hopping parameters."""

        _validate_positive_integer("n_pert_candidates", self.n_pert_candidates)
        _validate_positive_integer("n_training_clusters", self.n_training_clusters)

        # Validate candidate selection strategy.
        if not isinstance(self.selection_strategy, str):
            raise TypeError("selection_strategy must be a string")

        if self.selection_strategy not in (
            "probabilistic",
            "hybrid",
            "greedy",
        ):
            raise ValueError("selection_strategy must be 'probabilistic', 'hybrid' or 'greedy'")

        # Validate databank recording flag.
        if not isinstance(self.record_databank, (bool, np.bool_)):
            raise TypeError("record_databank must be a boolean")


# --- Layered basin hopping (V38) ---
@dataclass(frozen=True, kw_only=True)
class LayerConfig:
    """Control a single active layer's visit length, acceptance and displacements.

    :param patience_multiplier: Positive factor applied to the layer size at
        entry. Patience is the integer part of that product, at least one for
        a nonempty layer. Empty layers are skipped.
    :param beta: Nonnegative inverse temperature. An uphill energy difference
        dE is accepted with probability exp(-beta * dE) under standard Metropolis.
    :param magnitude_lower: Nonnegative lower displacement bound in length units.
    :param magnitude_upper: Upper displacement bound, strictly greater than lower.
    :param magnitude_kind: "beta" or "uniform". Uniform uses both bounds and ignores the shapes.
    :param magnitude_alpha: Positive first shape parameter of the Beta draw.
    :param magnitude_beta: Positive second shape parameter of the Beta draw.
        This parameter controls lengths independently of the Metropolis beta.
    :param max_radial_cosine: Upper cosine limit in [-1, 1] relative to the outward
        radius. The default 1 permits the full sphere. A cap of 0.5 gives an
        inward probability of 2/3 for an atom away from the centre.
    :raises TypeError: For nonnumeric settings or boolean numeric arguments.
    :raises ValueError: For nonfinite settings, invalid bounds or shape parameters.

    For Beta draws with bounds L and U, the mean proposed length is L + (U-L)*a/(a+b),
    where a and b are the two shape parameters. Relaxation can change that length.
    """

    patience_multiplier: float
    beta: float
    magnitude_lower: float
    magnitude_upper: float
    magnitude_kind: str = "beta"
    magnitude_alpha: float = 1.0
    magnitude_beta: float = 1.0
    max_radial_cosine: float = 1.0

    def __post_init__(self):
        """Check displacement support, shape parameters, temperature and angular limits."""
        for name in ("patience_multiplier", "magnitude_alpha", "magnitude_beta"):
            _validate_positive_real(name, getattr(self, name))
        for name in ("beta", "magnitude_lower", "magnitude_upper", "max_radial_cosine"):
            _validate_finite_real(name, getattr(self, name))
        if self.magnitude_kind not in ("beta", "uniform"):
            raise ValueError("magnitude_kind must be beta or uniform")
        if self.beta < 0:
            raise ValueError("beta must be nonnegative")
        if not 0 <= self.magnitude_lower < self.magnitude_upper:
            raise ValueError("Expected 0 <= magnitude_lower < magnitude_upper")
        if not -1 <= self.max_radial_cosine <= 1:
            raise ValueError("max_radial_cosine must be in [-1, 1]")

    def distribution(self):
        """Encode uniform lengths as shape (1, 1) for the existing Excel columns."""
        uniform = self.magnitude_kind == "uniform"
        return dict(
            kind=self.magnitude_kind,
            lower=self.magnitude_lower,
            upper=self.magnitude_upper,
            alpha=1.0 if uniform else self.magnitude_alpha,
            beta=1.0 if uniform else self.magnitude_beta,
        )


@dataclass(frozen=True, kw_only=True)
class LBHConfig:
    """Define one walker's layered search, independently of campaign size.

    The bare constructor retains V38 LJ settings. Use lbh_defaults(problem, workers=4).search
    to start from the potential-specific settings when tuning.

    :param max_iter: Proposal budget across all episodes, including rejections.
    :param global_patience: Consecutive attempts without a meaningful episode-best
        improvement before generating a new random cluster.
    :param min_improvement: Positive cumulative decrease needed to reset a patience
        counter. Also used for neutral classification and target-hit tolerance.
    :param neighbor_cutoff: Strict pair-distance threshold for counting neighbours.
        None uses the first OP shell boundary or 1.4 for LJ.
    :param surface_cn_less_than: Atoms with fewer neighbours than this integer
        belong to the surface. The default 9 includes coordination numbers 0 to 8.
    :param core_radius: Inclusive distance from the arithmetic centre for core
        membership among the remaining atoms. None uses the scaled OP radius
        or 1.3 for LJ. All other non-surface atoms are intermediate.
    :param restart_density: Dimensionless density used by the random-cluster generator.
    :param restart_min_separation: Minimum initial separation as a multiple of
        problem.characteristic_distance, also used at random restarts.
    :param op_max_start_draws: Maximum attempts to generate a connected OP start.
    :param accept_neutral: True uses standard Metropolis. False rejects the entire
        interval abs(dE) <= min_improvement before drawing a random number.
    :param surface: Parameters for the first layer visited after initialisation.
    :param intermediate: Parameters for the second layer in the cycle.
    :param core: Parameters for the final layer before returning to the surface.
    :raises TypeError: For invalid field types or missing LayerConfig instances.
    :raises ValueError: For invalid counts, nonpositive scales or nonfinite values.

    Membership follows accepted coordinates. A phase retains the patience computed
    at entry, even when its layer changes size during the visit.
    """

    max_iter: int = 50_000
    global_patience: int = 2_000
    min_improvement: float = 1e-5
    neighbor_cutoff: float | None = None
    surface_cn_less_than: int = 9
    core_radius: float | None = None
    restart_density: float = 0.5
    restart_min_separation: float = 0.8
    op_max_start_draws: int = 100
    accept_neutral: bool = True
    surface: LayerConfig = LayerConfig(
        patience_multiplier=1,
        beta=2.0,
        magnitude_lower=0.0,
        magnitude_upper=1.0,
        magnitude_alpha=1.7,
        magnitude_beta=2.3,
        max_radial_cosine=0.5,
    )
    intermediate: LayerConfig = LayerConfig(
        patience_multiplier=2,
        beta=1.2,
        magnitude_lower=0.0,
        magnitude_upper=1.0,
        magnitude_alpha=2.6,
        magnitude_beta=1.4,
    )
    core: LayerConfig = LayerConfig(
        patience_multiplier=1,
        beta=1.0,
        magnitude_lower=0.125,
        magnitude_upper=1.125,
        magnitude_alpha=2.5,
        magnitude_beta=1.5,
    )

    def __post_init__(self):
        """Validate positive budgets, geometric thresholds, restart scales and layer types."""
        for name in ("max_iter", "global_patience", "surface_cn_less_than", "op_max_start_draws"):
            _validate_positive_integer(name, getattr(self, name))
        for name in ("min_improvement", "restart_density", "restart_min_separation"):
            _validate_positive_real(name, getattr(self, name))
        for name in ("neighbor_cutoff", "core_radius"):
            value = getattr(self, name)
            if value is not None:
                _validate_positive_real(name, value)
        if type(self.accept_neutral) is not bool:
            raise TypeError("accept_neutral must be boolean")
        for name in ("surface", "intermediate", "core"):
            if not isinstance(getattr(self, name), LayerConfig):
                raise TypeError(f"{name} must be a LayerConfig")

    def resolved_geometry(self, problem: ProblemConfig | None = None) -> tuple[float, float]:
        """Return (neighbour distance cutoff, core radius) in coordinate units.

        Explicit values override the defaults independently. Standard tapered
        OP uses the first-shell boundary from ProblemConfig. The starting core
        radius preserves the unit-LJ ratio of radius to characteristic distance.
        This is a geometric heuristic, independent of the potential's taper.
        With LJ or no problem, keep the historical V38 thresholds. No fields
        on this frozen configuration are modified.
        """
        cutoff, radius = self.neighbor_cutoff, self.core_radius
        if problem is not None and problem.potential_function_type == "OP":
            if cutoff is None:
                cutoff = problem.cutoff
            if radius is None:
                radius = 1.3 * (problem.characteristic_distance / (2 ** (1 / 6)))
        else:
            if cutoff is None:
                cutoff = 1.4
            if radius is None:
                radius = 1.3
        _validate_positive_real("neighbor_cutoff", cutoff)
        _validate_positive_real("core_radius", radius)
        return float(cutoff), float(radius)

    def search_parameters(self, problem: ProblemConfig | None = None):
        """Export a new flat preset with concrete distances for the selected problem.

        All dataclass runners pass their ProblemConfig. Calling this method
        without a problem retains V38 LJ defaults for legacy preset exporters.
        The surface cosine has its own legacy key. Other cosine caps are stored
        only when restricted.
        """
        cutoff, radius = self.resolved_geometry(problem)
        layers = {"surface": self.surface, "intermediate": self.intermediate, "core": self.core}
        distributions = {k: layer.distribution() for k, layer in layers.items()}
        for name in ("intermediate", "core"):
            if layers[name].max_radial_cosine != 1:
                distributions[name]["max_radial_cosine"] = layers[name].max_radial_cosine
        return dict(
            budget_per_run=self.max_iter,
            global_patience=self.global_patience,
            min_improvement=self.min_improvement,
            neighbor_cutoff=cutoff,
            surface_cn_less_than=self.surface_cn_less_than,
            core_radius=radius,
            restart_density=self.restart_density,
            restart_min_separation=self.restart_min_separation,
            op_max_start_draws=self.op_max_start_draws,
            accept_neutral=self.accept_neutral,
            surface_max_radial_cosine=self.surface.max_radial_cosine,
            layer_multipliers={k: v.patience_multiplier for k, v in layers.items()},
            layer_betas={k: v.beta for k, v in layers.items()},
            magnitude_distributions=distributions,
        )


@dataclass(frozen=True, kw_only=True)
class ParallelConfig:
    """Schedule independent runs or one cooperative team.

    Workers must be specified. Omitting runs schedules one run per worker.
    An explicit ParallelConfig retains its own cooperation policy.

    Independent mode queues runs when workers < runs. Use workers=runs=1
    to run inline. Each run uses seed_start plus its zero-based index.
    Cooperative mode uses one process per walker and a shared record.
    Once every walker has exhausted global patience warmup_episodes times,
    the first eligible walkers at subsequent restarts may copy the record.
    The last warmup arrival is eligible immediately. A walker may claim only
    once per generation. Smaller refinements update the coordinates without
    replenishing the quota. Scheduling affects which walker claims first.
    """

    workers: int
    runs: int | None = None
    seed_start: int = 7_530_001
    cooperative: bool = False
    warmup_episodes: int = 2
    adoption_fraction: float = 0.5
    min_global_improvement: float = 1e-5
    allow_self_adoption: bool = False
    # Within each shared generation, alternate baseline and scaled layer betas.
    # Odd generations start at baseline, even generations start scaled.
    # Initial and random episodes always use baseline. 1.0 disables scaling.
    alternate_adoption_beta_multiplier: float = 1.0

    def __post_init__(self):
        """Refuse a queued team because queued walkers cannot finish warmup."""
        if self.runs is None:
            object.__setattr__(self, "runs", self.workers)
        for key in ("workers", "runs"):
            _validate_positive_integer(key, getattr(self, key))
        for key in ("seed_start", "warmup_episodes"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if type(self.cooperative) is not bool:
            raise TypeError("cooperative must be boolean")
        if self.cooperative and (self.workers < 2 or self.workers != self.runs):
            raise ValueError("For cooperation use runs = workers >= 2")
        _validate_finite_real("adoption_fraction", self.adoption_fraction)
        if not 0 <= self.adoption_fraction <= 1:
            raise ValueError("adoption_fraction must be between zero and one")
        _validate_positive_real("min_global_improvement", self.min_global_improvement)
        _validate_positive_real(
            "alternate_adoption_beta_multiplier", self.alternate_adoption_beta_multiplier
        )
        if type(self.allow_self_adoption) is not bool:
            raise TypeError("allow_self_adoption must be a boolean")

    @property
    def quota(self) -> int:
        """Return the maximum number of distinct adopters of each record."""
        if not self.cooperative or self.adoption_fraction == 0:
            return 0
        eligible = self.workers if self.allow_self_adoption else self.workers - 1
        return min(eligible, max(1, int(self.workers * self.adoption_fraction)))


@dataclass(frozen=True, kw_only=True)
class BenchmarkConfig:
    """Control first-hit reporting and trace output.

    :param experiment: Filename-safe campaign identifier.
    :param target: Energy for a successful run. None disables target reporting.
    :param reference_energy: Secondary analysis threshold, or None to disable.
        Crossing this reference alone never triggers early stopping.
    :param stop_at_target: Stop each successful walker at its own first hit.
        Other independent walkers continue until they finish.
    :param coordinates: Save per-proposal coordinates for structural diagnostics.
        False still records proposal CSVs in a campaign.
    :param chunk_size: Positive number of proposal rows per trace flush.
    :param progress_every: Console update interval in proposals. Zero disables it.
    :param convergence_every: Positive interval between convergence checkpoints.
        Iteration zero and the final iteration are always included.
    :raises ValueError: For invalid counts, invalid names, nonfinite energies or
        an early-stop request without a target.
    :raises TypeError: For invalid numeric or flag types.

    Set target and reference_energy for the active problem only. Both default
    to None. A cooperative copy can hit a target but counts as an adoption.
    """

    experiment: str = "LBH"
    target: float | None = None
    reference_energy: float | None = None
    stop_at_target: bool = False
    coordinates: bool = True
    chunk_size: int = 1_000
    progress_every: int = 5_000
    convergence_every: int = 1_000

    def __post_init__(self):
        """Validate campaign naming, counts, energy thresholds and stopping options."""
        import re

        if not isinstance(self.experiment, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]*", self.experiment
        ):
            raise ValueError("experiment must be a filename-safe identifier")
        for name in ("chunk_size", "convergence_every"):
            _validate_positive_integer(name, getattr(self, name))
        for name in ("progress_every",):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("target", "reference_energy"):
            if getattr(self, name) is not None:
                _validate_finite_real(name, getattr(self, name))
        if type(self.coordinates) is not bool or type(self.stop_at_target) is not bool:
            raise TypeError("coordinates and stop_at_target must be boolean")
        if self.stop_at_target and self.target is None:
            raise ValueError("stop_at_target requires a target")


def default_lbh_target(problem: ProblemConfig) -> float | None:
    """Track the unit-LJ75 target only when both size and parameters match."""
    if (
        problem.potential_function_type == "LJ"
        and problem.n_atoms == 75
        and tuple(problem.potential.potential_parameters) == (1.0, 1.0)
    ):
        return -397.492331
    return None


class LBHDefaults(NamedTuple):
    """Immutable settings for a walk or team, with optional recording metadata."""

    search: LBHConfig
    parallel: ParallelConfig
    benchmark: BenchmarkConfig


def lbh_defaults(problem: ProblemConfig, *, workers: int | None = None, sequential: bool = False) -> LBHDefaults:
    """Choose the search, schedule and benchmark without starting any work.

    The potential selects the profile independently of cluster size. Only unit
    LJ75 has the stored LJ75 energy thresholds. OP has no assumed target.
    Geometry is resolved by LBHConfig.resolved_geometry(problem) in both modes.

    A team requires an explicit workers count of at least two.
    By default the team shares records asynchronously. Sequential mode uses
    the same search settings, first seed and full per-walker budget, with one
    inline walker and no shared state. Use dataclasses.replace on a returned
    config to tune one field while retaining the other profile settings.
    """
    if type(sequential) is not bool:
        raise TypeError("sequential must be boolean")
    if sequential:
        if workers is not None:
            raise ValueError("Omit workers for a sequential search")
        workers = 1
    elif workers is None:
        raise TypeError("Pass workers for a cooperative team or use sequential=True")
    potential = problem.potential_function_type
    if potential == "LJ":
        # V38 uses Beta-distributed lengths and CN < 9 for the surface.
        search = LBHConfig()
        team = ParallelConfig(
            workers=workers, seed_start=7_530_001, cooperative=not sequential,
            warmup_episodes=0 if sequential else 2, adoption_fraction=0.0 if sequential else 0.5,
        )
        target = default_lbh_target(problem)
        benchmark = BenchmarkConfig(
            experiment="V38",
            target=target,
            reference_energy=-396.282248825569 if target is not None else None,
        )
    elif potential == "OP":
        # Restored OP70 V2. Uniform displacement length is sampled per atom.
        search = LBHConfig(
            global_patience=5_000,
            surface_cn_less_than=10,
            surface=LayerConfig(
                patience_multiplier=3, beta=5.0, magnitude_kind="uniform",
                magnitude_lower=0.05, magnitude_upper=0.8, max_radial_cosine=0.6,
            ),
            intermediate=LayerConfig(
                patience_multiplier=5, beta=5.0, magnitude_kind="uniform",
                magnitude_lower=0.05, magnitude_upper=1.0,
            ),
            core=LayerConfig(
                patience_multiplier=3, beta=5.0, magnitude_kind="uniform",
                magnitude_lower=0.05, magnitude_upper=1.2,
            ),
        )
        team = ParallelConfig(
            workers=workers, seed_start=7_530, cooperative=not sequential,
            warmup_episodes=0 if sequential else 1, adoption_fraction=0.0 if sequential else 1.0,
        )
        benchmark = BenchmarkConfig(experiment="V2_Baseline", progress_every=1_000)
    else:
        raise ValueError(f"No LBH defaults for potential {potential!r}")

    return LBHDefaults(search, team, benchmark)
