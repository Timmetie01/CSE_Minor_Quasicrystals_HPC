"""
Configuration classes for standard and XGBoost-assisted basin hopping.

This module centralises the parameters defining the physical problem,
the basin-hopping algorithm and the XGBoost-assisted
perturbation selection mechanism.

All configuration classes are frozen dataclasses to prevent accidental
field reassignment during optimisation and benchmarking.
"""

import numpy as np
from functools import partial
from typing import Callable
from numbers import Real, Integral
from math import isfinite
from dataclasses import dataclass, field
from src.main_code.local_optimizers.bfgs import lbfgs_njit


def _validate_finite_real(name: str, value: Real) -> None:
    """Require a finite real number, excluding booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_positive_real(name: str, value: Real) -> None:
    """Require a finite, strictly positive real number."""
    _validate_finite_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_positive_integer(name: str, value: Integral) -> None:
    """Require a strictly positive integer, excluding booleans."""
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
            "potential_parameters"
        )

        for attribute in required_attributes:
            if not hasattr(self.potential, attribute):
                raise TypeError(
                    f"Potential object must provide '{attribute}'"
                )

        # Validate potential functions
        if not callable(self.potential_function):
            raise TypeError("potential_function must be callable")

        if not callable(self.potential_derivative_function):
            raise TypeError(
                "potential_derivative_function must be callable"
            )

        # Validate potential type
        if not isinstance(self.potential_function_type, str):
            raise TypeError("potential_function_type must be a string")

        # Validate local optimiser
        if (
            self.local_optimizer_wrapper is not None
            and not callable(self.local_optimizer_wrapper)
        ):
            raise TypeError(
                "local_optimizer_wrapper must be callable or None"
            )

        # Lennard-Jones potential
        if self.potential_function_type == "LJ":

            epsilon, sigma = self.potential.potential_parameters

            # Validate Lennard-Jones parameters.
            _validate_positive_real("epsilon", epsilon)
            _validate_positive_real("sigma", sigma)

            characteristic_distance = 2**(1/6) * sigma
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
            raise ValueError(
                "potential_function_type must be 'LJ' or 'OP'"
            )

        # Validate characteristic distance
        if not np.isfinite(characteristic_distance) or characteristic_distance <= 0:
            raise ValueError(
                "characteristic_distance must be finite and positive"
            )

        # Validate first coordination shell cutoff
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")

        # Validate second coordination shell cutoff
        if not np.isfinite(second_cutoff) or second_cutoff <= cutoff:
            raise ValueError(
                "second_cutoff must be finite and greater than cutoff"
            )

        # Configure the default Numba-compiled local optimiser
        if self.local_optimizer_wrapper is None:

            potential_func_njit = getattr(
                self.potential, "potential_func_njit", None
            )

            potential_derivative_njit = getattr(
                self.potential, "potential_derivative_njit", None
            )

            if not (
                callable(potential_func_njit)
                and callable(potential_derivative_njit)
            ):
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

            object.__setattr__(
                self, "local_optimizer_wrapper", local_optimizer
            )
        # Initialise immutable structural attributes
        object.__setattr__(
            self, "characteristic_distance", characteristic_distance
        )

        object.__setattr__(
            self, "cutoff", cutoff
        )

        object.__setattr__(
            self, "second_cutoff", second_cutoff
        )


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
            raise ValueError(
                "selection_strategy must be "
                "'probabilistic', 'hybrid' or 'greedy'"
            )

        # Validate databank recording flag.
        if not isinstance(self.record_databank, (bool, np.bool_)):
            raise TypeError("record_databank must be a boolean")
