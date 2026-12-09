"""
Configuration classes for standard and ML-assisted basin-hopping.

This module centralises the parameters defining the physical problem,
the basin-hopping algorithm and the machine-learning-assisted
perturbation selection mechanism.

All configuration classes are immutable to prevent accidental
parameter modification during optimisation and benchmarking.
"""

import numpy as np
from functools import partial
from typing import Callable
from numbers import Real, Integral
from dataclasses import dataclass, field
from src.main_code.local_optimizers.bfgs import LBFGS
from src.main_code import potentials_calculations as pot

@dataclass(frozen=True)
class BHConfig:
    """
    Configuration parameters for the basin-hopping algorithm.

    Applicable to both standard and ML-assisted basin hopping.

    :param beta: float
        Inverse temperature parameter used in the Metropolis
        acceptance criterion. Must be finite and non-negative.
        Default is 1.0.

    :param delta: float
        Maximum displacement of a randomly perturbed atom in
        each Cartesian direction. Must be finite and positive.
        Default is 1.8.

    :param max_iter: int
        Maximum number of basin-hopping iterations.
        Must be a positive integer. Default is 5000.

    :raises TypeError:
        If parameters have invalid data types.

    :raises ValueError:
        If parameter values are outside their valid ranges.
    """

    beta: float = 1.0
    delta: float = 1.8
    max_iter: int = 5000

    def __post_init__(self):
        """Validate basin-hopping parameters after initialisation."""

        # Validate beta
        if isinstance(self.beta, bool) or not isinstance(self.beta, Real):
            raise TypeError("beta must be numeric")

        if not np.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and non-negative")

        # Validate delta
        if isinstance(self.delta, bool) or not isinstance(self.delta, Real):
            raise TypeError("delta must be numeric")

        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("delta must be finite and positive")

        # Validate maximum iterations
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral):
            raise TypeError("max_iter must be an integer")

        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")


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
        If None, LBFGS is configured automatically.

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

        # Validate number of atoms
        if isinstance(self.n_atoms, bool) or not isinstance(
            self.n_atoms, Integral
        ):
            raise TypeError("n_atoms must be an integer")

        if self.n_atoms <= 0:
            raise ValueError("n_atoms must be positive")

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

            # Validate Lennard-Jones parameters
            for name, value in (("epsilon", epsilon), ("sigma", sigma)):

                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{name} must be a real number")

                if not np.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"{name} must be finite and positive"
                    )

            characteristic_distance = 2**(1/6) * sigma
            cutoff = 1.35 * sigma
            second_cutoff = 2.0 * sigma

        # Tapered oscillating pair potential
        elif self.potential_function_type == "OP":

            frequency, phase_shift = self.potential.potential_parameters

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

        # Configure the default local optimiser
        if self.local_optimizer_wrapper is None:

            local_optimizer = partial(
                LBFGS,
                potential_derivative_func=self.potential_derivative_function,
                potential_func=self.potential_function,
                print_convergence=False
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
    Configuration parameters for ML-assisted basin hopping.

    :param n_pert_candidates: int
        Number of random perturbation candidates generated
        at each basin-hopping iteration.

        Must be a positive integer. Default is 30.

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
        Whether eligible ML-assisted basin-hopping trajectories
        are recorded in the generalised XGBoost databank.

        Default is True. Disable during controlled benchmarking.

    :raises TypeError:
        If parameters have invalid data types.

    :raises ValueError:
        If parameters are outside their valid ranges.
    """

    n_pert_candidates: int = 30
    n_training_clusters: int = 10
    selection_strategy: str = "hybrid"
    record_databank: bool = True

    def __post_init__(self):
        """Validate ML-assisted basin-hopping parameters."""

        # Validate number of perturbation candidates.
        if isinstance(self.n_pert_candidates, bool) or not isinstance(
            self.n_pert_candidates, Integral
        ):
            raise TypeError("n_pert_candidates must be an integer")

        if self.n_pert_candidates <= 0:
            raise ValueError("n_pert_candidates must be positive")

        # Validate number of training cluster datasets.
        if isinstance(self.n_training_clusters, bool) or not isinstance(
            self.n_training_clusters, Integral
        ):
            raise TypeError("n_training_clusters must be an integer")

        if self.n_training_clusters <= 0:
            raise ValueError("n_training_clusters must be positive")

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
    """
    Configuration parameters for ML-assisted basin hopping.

    Applicable to both Random Forest and XGBoost-assisted
    perturbation selection.

    :param n_pert_candidates: int
        Number of random perturbation candidates generated
        at each basin-hopping iteration.

        Must be a positive integer. Default is 30.

    :param n_training_clusters: int
        Maximum number of distinct smaller cluster sizes
        used for generalised model training.

        Selects the largest available cluster sizes below
        the target cluster size.

        Must be a positive integer. Default is 10.

    :raises TypeError:
        If either parameter is not an integer.

    :raises ValueError:
        If either parameter is non-positive.
    """

    n_pert_candidates: int = 30
    n_training_clusters: int = 10

    def __post_init__(self):
        """Validate ML-assisted basin-hopping parameters."""

        # Validate number of perturbation candidates
        if isinstance(self.n_pert_candidates, bool) or not isinstance(
            self.n_pert_candidates, Integral
        ):
            raise TypeError("n_pert_candidates must be an integer")

        if self.n_pert_candidates <= 0:
            raise ValueError("n_pert_candidates must be positive")

        # Validate number of training cluster datasets
        if isinstance(self.n_training_clusters, bool) or not isinstance(
            self.n_training_clusters, Integral
        ):
            raise TypeError("n_training_clusters must be an integer")

        if self.n_training_clusters <= 0:
            raise ValueError("n_training_clusters must be positive")