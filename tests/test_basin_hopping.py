"""
Tests for the standard basin-hopping global optimization algorithm.

This test suite verifies the numerical correctness, algorithmic behaviour
and input validation of the standard basin-hopping implementation using
the Lennard-Jones potential.

The following components are tested:
    - Recovery of known global minima for LJ4 and LJ7 clusters.
    - Ability to escape local energy minima.
    - Consistency between returned configurations and energies.
    - Validation of input parameters and atomic coordinates.
    - Generation of valid random initial configurations.
    - Correctness of single-atom random perturbations.
    - Metropolis acceptance and rejection decisions.
    - Preservation of the lowest-energy configuration encountered.
    - Iteration counting and optional execution timing.
    - Dataclass parameter validation and potential-specific settings.
    - Reference-energy convergence and training data stopping rules.
    - Training dataset columns and LJ output directories.

The lightweight LJ potential object uses the real numerical factory functions.
It isolates this suite from the group-level Optimizer facade; that facade
should be tested separately.

Fixed random seeds are used where appropriate to ensure reproducibility.
Mock functions are used to isolate algorithmic behaviour from the
numerical behaviour of the local optimizer and potential calculations.
"""

from types import SimpleNamespace
from functools import partial

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from src.main_code.global_optimizers.basin_hopping_library import basin_hopping as bh
from src.main_code.global_optimizers.basin_hopping_library.config import (
    BHConfig, ProblemConfig,
)
from src.main_code.global_optimizers.basin_hopping_library.feature_extraction import (
    FEATURE_NAMES, LJ_GLOBAL_MINIMA, random_cluster, random_perturbation,
)
from src.main_code import potentials_calculations as pot
from src.main_code.local_optimizers.bfgs import LBFGS


def _lj_potential(epsilon: float = 1.0, sigma: float = 1.0):
    """Construct the LJ interface required by ProblemConfig.

    Use the project's actual pair-potential factories, without importing
    the group-level Optimizer module or constructing unused Numba functions.

    :param epsilon: LJ well depth.
    :param sigma: LJ length scale.
    :returns: Object exposing the four required potential attributes.
    """
    return SimpleNamespace(
        potential_func=pot.make_lennard_jones_potential(epsilon, sigma),
        potential_derivative=pot.make_lennard_jones_derivative(epsilon, sigma),
        potential_str="LJ",
        potential_parameters=(epsilon, sigma),
    )


def test_basin_hopping_finds_lj4_global_minimum():
    """
    Tests whether standard basin hopping recovers the known global
    minimum of a four-atom Lennard-Jones cluster.

    The LJ4 global minimum corresponds to a regular tetrahedron with
    all six interatomic distances equal to the equilibrium pair
    distance. Its minimum potential energy is -6.0 in reduced
    Lennard-Jones units.

    Verifies:
        - Recovery of the global minimum within an absolute tolerance
          of 1e-2.
        - Consistency between the returned coordinates and energy.
        - Completion of exactly max_iter iterations.
        - Validity of the accepted move count.
        - Preservation of the original input coordinates.
        - Timing variables are None when timing is disabled.
    """

    np.random.seed(13)

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0],
        [0.5, 0.3, 0.3]
    ])

    original_coords = initial_coords.copy()

    # Basin-hopping parameters
    problem_config = ProblemConfig(
        n_atoms=4,
        potential=_lj_potential(),
    )
    bh_config = BHConfig(beta=1.0, delta=1.0, max_iter=1000)
    max_iter = bh_config.max_iter

    optimized_coords, optimized_energy, iterations, accepted_moves, time_to_best, total_time = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            problem_config=problem_config,
            bh_config=bh_config,
            perturbation_type="random",
            timed=False
        )
    )

    known_global_min_energy = -6.0

    # Verify recovery of the known global minimum
    assert np.isclose(
        optimized_energy,
        known_global_min_energy,
        atol=1e-2,
        rtol=0
    )

    # Independently recalculate the energy of the returned coordinates
    assert np.isclose(
        optimized_energy,
        pot.cluster_potential(
            optimized_coords,
            problem_config.potential_function
        ),
        atol=1e-6,
        rtol=0
    )

    # Verify iteration and acceptance counts
    assert iterations == max_iter
    assert 0 <= accepted_moves <= iterations

    # Verify that the optimizer does not modify the input coordinates
    assert np.array_equal(initial_coords, original_coords)

    # Timing variables should not be populated when timing is disabled
    assert time_to_best is None
    assert total_time is None


def test_bh_config_invalid_parameters():
    """Reject invalid algorithm parameters when constructing BHConfig.

    Invalid numerical values raise ValueError; invalid parameter types
    raise TypeError. No basin-hopping iterations are needed for validation.
    """
    with pytest.raises(ValueError):
        BHConfig(beta=-1.0)
    with pytest.raises(ValueError):
        BHConfig(beta=np.inf)
    with pytest.raises(TypeError):
        BHConfig(beta=True)
    with pytest.raises(ValueError):
        BHConfig(max_iter=0)
    with pytest.raises(TypeError):
        BHConfig(max_iter=10.5)
    with pytest.raises(TypeError):
        BHConfig(max_iter=None)
    with pytest.raises(TypeError):
        BHConfig(delta=None)
    with pytest.raises(ValueError):
        BHConfig(delta=-1.0)
    with pytest.raises(ValueError):
        BHConfig(delta=0.0)
    with pytest.raises(ValueError):
        BHConfig(delta=np.nan)


def test_problem_config():
    """Check LJ properties, default LBFGS binding and input validation."""
    potential = _lj_potential()
    problem_config = ProblemConfig(n_atoms=3, potential=potential)
    assert problem_config.n_atoms == 3
    assert problem_config.potential is potential
    assert problem_config.potential_function_type == "LJ"
    assert problem_config.potential_function is potential.potential_func
    assert problem_config.potential_derivative_function is potential.potential_derivative
    assert isinstance(problem_config.local_optimizer_wrapper, partial)
    assert problem_config.local_optimizer_wrapper.func is LBFGS
    assert problem_config.local_optimizer_wrapper.keywords == {
        "potential_derivative_func": potential.potential_derivative,
        "potential_func": potential.potential_func,
        "print_convergence": False,
    }
    assert np.isclose(problem_config.characteristic_distance, 2**(1/6))
    assert problem_config.cutoff == 1.35
    assert problem_config.second_cutoff == 2.0

    with pytest.raises(ValueError):
        ProblemConfig(n_atoms=0, potential=potential)
    with pytest.raises(TypeError):
        ProblemConfig(n_atoms=2.5, potential=potential)
    with pytest.raises(TypeError):
        ProblemConfig(n_atoms=True, potential=potential)
    with pytest.raises(TypeError):
        ProblemConfig(n_atoms=3, potential=None)
    with pytest.raises(TypeError):
        ProblemConfig(n_atoms=3, potential=potential, local_optimizer_wrapper=42)

    # Explicit None selects the default local optimiser, not an error.
    assert callable(ProblemConfig(n_atoms=3, potential=potential,
                                  local_optimizer_wrapper=None).local_optimizer_wrapper)


def test_scaled_lj_problem_config():
    """Verify length scaling and consistent potential/derivative binding."""
    epsilon, sigma = 2.0, 1.5
    potential = _lj_potential(epsilon, sigma)
    config = ProblemConfig(n_atoms=2, potential=potential)
    r_min = 2**(1/6) * sigma
    assert np.isclose(config.characteristic_distance, r_min)
    assert np.isclose(config.cutoff, 1.35 * sigma)
    assert np.isclose(config.second_cutoff, 2.0 * sigma)
    assert np.isclose(config.potential_function(r_min), -epsilon)
    assert np.isclose(config.potential_derivative_function(r_min), 0.0, atol=1e-10)

    # Exercise the actual default wrapper with a non-standard LJ potential.
    coords = np.array([[0.0, 0.0, 0.0], [r_min * 1.05, 0.0, 0.0]])
    relaxed = config.local_optimizer_wrapper(coords.copy())
    assert relaxed.shape == (2, 3)
    assert np.isclose(pot.cluster_potential(relaxed, config.potential_function),
                      -epsilon, atol=1e-5, rtol=0)


def test_basin_hopping_invalid_parameters():
    """Reject invalid runtime arguments and incompatible cluster coordinates.

    BHConfig and ProblemConfig already validate their own parameters.
    The algorithm remains responsible for coordinate shape, atom count,
    finite coordinates, the perturbation mechanism and the timing flag.
    """
    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0],
    ])
    problem_config = ProblemConfig(n_atoms=3, potential=_lj_potential())
    bh_config = BHConfig(max_iter=10)

    with pytest.raises(ValueError):
        bh.basin_hopping_opt(initial_coords, problem_config, bh_config,
                             perturbation_type="unsupported")
    with pytest.raises(TypeError):
        bh.basin_hopping_opt(initial_coords, problem_config, bh_config,
                             timed="True")
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(np.zeros((3, 2)), problem_config, bh_config)
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(np.empty((0, 3)), problem_config, bh_config)
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(np.zeros((4, 3)), problem_config, bh_config)

    # Correct shape, but one non-finite value; isolates finiteness validation.
    invalid_coords = initial_coords.copy()
    invalid_coords[0, 0] = np.nan
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(invalid_coords, problem_config, bh_config)


def test_basin_hopping_escape_local_minima_lj7_cluster():
    """
    Tests whether standard basin hopping can escape a local minimum
    and recover the known global minimum of an LJ7 cluster.

    An initial seven-atom configuration is first relaxed using LBFGS
    to obtain a local minimum with an energy of approximately
    -15.935043. Basin hopping is then applied to this configuration.

    Unlike a purely local optimization algorithm, basin hopping
    should be capable of transitioning between energy basins and
    finding the lower-energy global minimum of -16.505384.

    Verifies:
        - Initial relaxation reaches the expected local minimum.
        - Basin hopping finds a configuration with lower energy.
        - Recovery of the known global minimum.
        - Consistency between the returned coordinates and energy.
        - Valid iteration and acceptance counts.
        - Valid execution timing when timing is enabled.
    """

    np.random.seed(48)

    # Equilibrium interatomic distance of the Lennard-Jones potential
    a = 2**(1/6)

    initial_coords = np.array([
        [a, 0.0, 0.0],
        [-a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, -a, 0.0],
        [0.0, 0.0, a],
        [0.0, 0.0, -a],
        [a, a, a]
    ])

    # Relax the initial configuration into a local minimum
    local_min_coords = LBFGS(initial_coords, print_convergence=False)

    local_min_energy = pot.cluster_potential(
        local_min_coords,
        pot.lennard_jones_potential
    )

    # Basin-hopping parameters
    problem_config = ProblemConfig(
        n_atoms=7,
        potential=_lj_potential(),
    )
    bh_config = BHConfig(beta=1.0, delta=1.0, max_iter=1000)
    max_iter = bh_config.max_iter

    optimized_coords, optimized_energy, iterations, accepted_moves, time_to_best, total_time = (
        bh.basin_hopping_opt(
            input_coords=local_min_coords,
            problem_config=problem_config,
            bh_config=bh_config,
            perturbation_type="random",
            timed=True
        )
    )

    known_global_min_energy = -16.505384

    # Verify the expected initial local minimum
    assert np.isclose(
        local_min_energy,
        -15.935043,
        atol=1e-2,
        rtol=0
    )

    # Verify that basin hopping escapes the initial energy basin
    assert optimized_energy < local_min_energy

    # Verify recovery of the global minimum
    assert np.isclose(
        optimized_energy,
        known_global_min_energy,
        atol=1e-2,
        rtol=0
    )

    # Independently verify the energy of the returned coordinates
    assert np.isclose(
        optimized_energy,
        pot.cluster_potential(
            optimized_coords,
            problem_config.potential_function
        ),
        atol=1e-6,
        rtol=0
    )

    # Verify iteration and acceptance counts
    assert iterations == max_iter
    assert 0 <= accepted_moves <= iterations

    # Timing variables must be populated when timing is enabled
    assert time_to_best is not None
    assert total_time is not None

    # Both execution times must be finite
    assert np.isfinite(time_to_best)
    assert np.isfinite(total_time)

    # The best configuration cannot be found after the run terminates
    assert 0 < time_to_best <= total_time


def test_random_cluster():
    """
    Tests the geometric validity of randomly generated atomic clusters.

    A cluster of 20 atoms is generated inside a sphere whose radius
    is determined by the prescribed dimensionless atomic density
    and characteristic interatomic distance.

    The minimum permitted separation between two atoms is given by
    min_separation multiplied by characteristic_distance.

    Verifies:
        - The generated coordinate array has shape (n_atoms, 3).
        - All coordinate values are finite.
        - All atoms lie within the prescribed spherical boundary.
        - Every pair of atoms satisfies the minimum separation
          constraint.
    """

    n_atoms = 20
    problem_config = ProblemConfig(n_atoms=n_atoms, potential=_lj_potential())
    characteristic_distance = problem_config.characteristic_distance
    density = 0.5
    min_separation = 0.8

    coords = random_cluster(
        problem_config=problem_config,
        density=density,
        min_separation=min_separation,
        seed=42
    )

    # Verify dimensions and finite coordinate values
    assert coords.shape == (n_atoms, 3)
    assert np.all(np.isfinite(coords))

    # Calculate the prescribed radius of the spherical cluster
    radius = characteristic_distance * (
        3 * n_atoms / (4 * np.pi * density)
    ) ** (1 / 3)

    # Verify that all atoms are contained within the sphere
    assert np.all(np.linalg.norm(coords, axis=1) <= radius)

    # Calculate the minimum permissible interatomic distance
    minimum_distance = min_separation * characteristic_distance

    # Examine each unique pair of atoms
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):

            distance = np.linalg.norm(coords[i] - coords[j])

            assert distance >= minimum_distance


def test_random_perturbation():
    """
    Tests the single-atom random perturbation mechanism.

    A randomly selected atom is displaced independently in each
    Cartesian direction by a value sampled from the interval
    [-delta, delta].

    Note that delta bounds the displacement in each Cartesian
    direction rather than the total Euclidean displacement.

    Verifies:
        - The perturbed configuration retains its original shape.
        - Exactly one atom changes position.
        - Each Cartesian displacement lies within the prescribed
          perturbation bounds.
        - The original configuration remains unchanged.
    """

    np.random.seed(42)

    problem_config = ProblemConfig(n_atoms=10, potential=_lj_potential())
    coords = random_cluster(problem_config=problem_config, seed=42)
    original_coords = coords.copy()

    delta = 1.8

    pert_coords = random_perturbation(coords, delta)

    # Verify that the number of atoms and dimensions are unchanged
    assert pert_coords.shape == coords.shape

    # Calculate the displacement vector of each atom
    displacement = pert_coords - original_coords

    # Identify atoms whose position changed in at least one direction
    moved_atoms = np.any(displacement != 0, axis=1)

    # Exactly one atom must have been perturbed
    assert np.count_nonzero(moved_atoms) == 1

    # Verify the Cartesian displacement bounds, allowing for
    # floating-point rounding errors
    assert np.all(np.abs(displacement) <= delta + 1e-12)

    # Verify that perturbation does not modify the input configuration
    assert np.array_equal(coords, original_coords)


@pytest.mark.parametrize(
    "delta_energy, beta, random_draw, expected_accepted",
    [
        (-1.0, 1.0, 0.99, 1),  # Downhill move
        (0.0, 1.0, 0.99, 1),   # Equal-energy move
        (1.0, 0.0, 0.99, 1),   # Uphill move at beta = 0
        (1.0, 1.0, 0.10, 1),   # Accepted uphill move
        (1.0, 1.0, 0.90, 0)    # Rejected uphill move
    ]
)
def test_metropolis_acceptance(
    monkeypatch,
    delta_energy,
    beta,
    random_draw,
    expected_accepted
):
    """
    Tests the Metropolis acceptance criterion independently of the
    potential calculations and local optimization algorithm.

    The acceptance probability is given by

        P(accept) = min(1, exp(-beta * delta_energy)).

    Prescribed energies and random draws are supplied using pytest's
    monkeypatch fixture. The local optimizer is replaced by a function
    that returns a copy of its input coordinates.

    This isolates the acceptance mechanism and ensures that the
    expected outcome of each test case is deterministic.

    :param monkeypatch:
        Pytest fixture used to temporarily replace functions during
        the test. The original functions are automatically restored
        after execution.

    :param delta_energy: float
        Prescribed energy difference between the proposed and current
        configurations.

    :param beta: float
        Inverse temperature used in the Metropolis criterion.

    :param random_draw: float
        Prescribed uniform random draw used to determine whether
        an energetically non-improving move is accepted.

    :param expected_accepted: int
        Expected number of accepted moves. One indicates acceptance
        and zero indicates rejection.

    Verifies:
        - Downhill moves are always accepted.
        - Equal-energy moves are always accepted.
        - Uphill moves are always accepted when beta is zero.
        - Uphill moves are accepted when the random draw is below
          the Metropolis acceptance probability.
        - Uphill moves are rejected when the random draw exceeds
          the Metropolis acceptance probability.
    """

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0]
    ])

    # Prescribe the energies returned by the initial and subsequent
    # cluster potential evaluations
    energies = iter([-5.0, -5.0 + delta_energy])

    # Replace the actual potential calculation with prescribed energies
    monkeypatch.setattr(
        pot,
        "cluster_potential",
        lambda coords, potential: next(energies)
    )

    # Replace the random acceptance draw with a prescribed value
    monkeypatch.setattr(
        np.random,
        "rand",
        lambda: random_draw
    )

    def local_optimizer(coords):
        """
        Mock local optimizer that returns a copy of the input
        configuration without performing numerical optimization.
        """
        return coords.copy()

    problem_config = ProblemConfig(
        n_atoms=2, potential=_lj_potential(),
        local_optimizer_wrapper=local_optimizer,
    )
    bh_config = BHConfig(beta=beta, max_iter=1, delta=1.0)

    # Perform one basin-hopping iteration to isolate a single
    # Metropolis acceptance decision
    _, _, iterations, accepted_moves, _, _ = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            problem_config=problem_config,
            bh_config=bh_config
        )
    )

    # Verify that exactly one acceptance decision was made
    assert iterations == 1

    # Verify that the acceptance decision matches the expected outcome
    assert accepted_moves == expected_accepted


def test_best_configuration_tracking(monkeypatch):
    """
    Tests whether basin hopping preserves the lowest-energy
    configuration encountered throughout the optimization.

    Basin hopping maintains two distinct configurations:
        - The current configuration, from which subsequent
          perturbations are generated.
        - The best configuration, corresponding to the lowest
          energy encountered during the entire optimization.

    A prescribed energy trajectory is used:

        Initial configuration: -5.0
        First iteration:       -7.0
        Second iteration:      -6.0

    Both proposed moves are accepted because beta is set to zero.
    However, the optimizer must return the configuration associated
    with -7.0, rather than the final configuration with energy -6.0.

    Mock configurations and energies are used to isolate best-state
    tracking from the numerical behaviour of the local optimizer
    and the potential function. The prescribed energies do not
    represent the actual Lennard-Jones energies of these coordinates.

    :param monkeypatch:
        Pytest fixture used to temporarily replace the cluster
        potential calculation with prescribed energy values.

    Verifies:
        - Both basin-hopping iterations are completed.
        - Both proposed configurations are accepted.
        - The lowest energy encountered is preserved.
        - The returned coordinates correspond to the lowest-energy
          configuration rather than the final accepted configuration.
    """

    np.random.seed(42)

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0]
    ])

    # Configuration associated with the lowest prescribed energy
    coords_1 = np.array([
        [0.0, 0.0, 0.0],
        [1.1, 0.0, 0.0]
    ])

    # Final accepted configuration with a higher prescribed energy
    coords_2 = np.array([
        [0.0, 0.0, 0.0],
        [1.2, 0.0, 0.0]
    ])

    # Prescribe the configurations returned by successive calls
    # to the local optimizer, including the initial relaxation
    configurations = iter([
        initial_coords,
        coords_1,
        coords_2
    ])

    # Prescribe the corresponding energy trajectory
    energies = iter([-5.0, -7.0, -6.0])

    def local_optimizer(coords):
        """
        Mock local optimizer that returns the next prescribed
        configuration independently of the input coordinates.
        """
        return next(configurations).copy()

    # Replace the actual potential calculation with the prescribed
    # sequence of energy values
    monkeypatch.setattr(
        pot,
        "cluster_potential",
        lambda coords, potential: next(energies)
    )

    problem_config = ProblemConfig(
        n_atoms=2, potential=_lj_potential(),
        local_optimizer_wrapper=local_optimizer,
    )
    bh_config = BHConfig(beta=0.0, max_iter=2, delta=1.0)

    # Setting beta to zero ensures that both downhill and uphill
    # proposals are accepted
    best_coords, best_energy, iterations, accepted_moves, _, _ = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            problem_config=problem_config,
            bh_config=bh_config
        )
    )

    # Verify that both iterations were performed and accepted
    assert iterations == 2
    assert accepted_moves == 2

    # Verify that the best energy and corresponding configuration
    # were preserved despite the subsequent accepted uphill move
    assert best_energy == -7.0
    assert np.array_equal(best_coords, coords_1)


def test_reference_energy_resolution():
    """Resolve standard and scaled LJ references and explicit targets."""
    lj50 = ProblemConfig(n_atoms=50, potential=_lj_potential())
    lj37 = ProblemConfig(n_atoms=37, potential=_lj_potential())
    scaled = ProblemConfig(n_atoms=50, potential=_lj_potential(2.0, 1.5))

    assert bh._resolve_target_energy(lj50) == LJ_GLOBAL_MINIMA[50]
    assert bh._resolve_target_energy(scaled) == 2.0 * LJ_GLOBAL_MINIMA[50]
    assert bh._resolve_target_energy(lj50, -123.0) == -123.0
    assert bh._resolve_target_energy(scaled, -123.0) == -123.0
    with pytest.raises(ValueError, match="No LJ reference"):
        bh._resolve_target_energy(lj37)
    assert bh._resolve_target_energy(lj37, -123.0) == -123.0
    with pytest.raises(ValueError):
        bh._resolve_target_energy(lj50, np.nan)


def test_data_stopping_criterion():
    """Check both data-generation modes and reject inconsistent settings.

    Fixed-length data generation is allowed for LJ sizes not in the reference
    table. Unlimited convergence needs an available or explicit reference.
    """
    problem_config = ProblemConfig(n_atoms=4, potential=_lj_potential())
    bh_config = BHConfig(max_iter=3)

    assert bh._data_stopping_criterion(
        problem_config, bh_config, False, None, 1e-5
    ) == (3, None)
    assert bh._data_stopping_criterion(
        problem_config, bh_config, True, -6.0, 1e-5
    ) == (np.inf, -6.0)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(problem_config, bh_config, True, None, 1e-5)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(problem_config, bh_config, False, -6.0, 1e-5)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(
            problem_config, BHConfig(max_iter=30000), False, None, 1e-5
        )
    with pytest.raises(TypeError):
        bh._data_stopping_criterion(problem_config, bh_config, "True", None, 1e-5)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(problem_config, bh_config, True, -6.0, 0.0)


def test_convergence_ignores_fixed_iteration_budget(monkeypatch):
    """Reach an explicit target after two moves even when max_iter is one.

    Prescribed energies make the convergence test deterministic and bounded.
    The initial energy and both proposals are supplied by the mock helper.
    """
    problem_config = ProblemConfig(n_atoms=2, potential=_lj_potential())
    bh_config = BHConfig(max_iter=1)
    coords = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    energies = iter([-0.5, -0.75, -1.0])
    monkeypatch.setattr(bh, "_relax_and_evaluate",
                        lambda x, config: (x.copy(), next(energies)))

    _, best_energy, n_iter, n_accepted, total_time = bh.bh_rec_std_clusters(
        coords, problem_config, bh_config, target_energy=-1.0
    )
    assert best_energy == -1.0
    assert n_iter == 2
    assert n_accepted == 2
    assert np.isfinite(total_time) and total_time >= 0


def test_data_creation_records_every_move(monkeypatch):
    """Record both accepted and rejected moves with all canonical features.

    Use a real LJ potential, identity local optimiser and deterministic
    perturbations. The second move increases energy and is rejected.
    The original pre-relaxation coordinates remain available for features.
    """
    def local_optimizer(coords):
        """Return coordinates unchanged, bypassing numerical relaxation."""
        return coords.copy()

    problem_config = ProblemConfig(n_atoms=2, potential=_lj_potential(),
                                   local_optimizer_wrapper=local_optimizer)
    bh_config = BHConfig(beta=1.0, delta=1.0, max_iter=2)
    coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    original_coords = coords.copy()
    candidates = iter([
        np.array([[0.0, 0.0, 0.0], [2**(1/6), 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]),
    ])
    monkeypatch.setattr(bh, "random_perturbation", lambda x, delta: next(candidates))
    monkeypatch.setattr(np.random, "rand", lambda: 0.99)

    _, best_energy, n_iter, n_accepted, observations = bh.bh_data_creation(
        coords, 7, problem_config, bh_config, until_global_minimum=False
    )
    assert n_iter == 2
    assert n_accepted == 1
    assert len(observations) == 2
    assert np.isclose(best_energy, -1.0)
    assert np.array_equal(coords, original_coords)
    for i, observation in enumerate(observations, start=1):
        assert list(observation) == bh.OBSERVATION_COLUMNS
        assert len(observation) == 27
        assert observation["run_id"] == 7
        assert observation["iteration"] == i
        assert np.all(np.isfinite([observation[name] for name in FEATURE_NAMES]))
    assert [int(obs["accepted"]) for obs in observations] == [1, 0]
    assert [obs["success"] for obs in observations] == [1, 0]


def test_generate_data_fixed_iterations(tmp_path, monkeypatch):
    """Write a complete LJ dataset under the new directory, without relaxation.

    All trajectories have the configured length. Feature names and metadata
    columns remain in canonical order, and separate runs have separate IDs.
    The temporary working directory prevents overwriting project datasets.
    """
    def local_optimizer(coords):
        """Return coordinates unchanged for a fast data-generation test."""
        return coords.copy()

    monkeypatch.chdir(tmp_path)
    np.random.seed(42)
    problem_config = ProblemConfig(n_atoms=4, potential=_lj_potential(),
                                   local_optimizer_wrapper=local_optimizer)
    bh_config = BHConfig(max_iter=2, delta=0.1)
    bh.generate_data(problem_config, bh_config, n_bh_runs=2,
                     until_global_minimum=False)

    path = (tmp_path / "basin_hopping_data" / "LJ" / "ml_assisted_bh" /
            "training_datasets" / "ml_bh_4atoms_2runs_2_iter.csv")
    df = pd.read_csv(path)
    assert list(df.columns) == bh.OBSERVATION_COLUMNS
    assert list(df.columns[:20]) == FEATURE_NAMES
    assert df.shape == (4, 27)
    assert df.groupby("run_id").size().to_dict() == {0: 2, 1: 2}
    assert df.groupby("run_id")["iteration"].apply(list).to_dict() == {
        0: [1, 2], 1: [1, 2]
    }


def test_benchmark_output_paths(tmp_path, monkeypatch):
    """Verify LJ benchmark CSV and PNG routing with deterministic mock runs."""
    monkeypatch.chdir(tmp_path)
    problem_config = ProblemConfig(n_atoms=10, potential=_lj_potential())
    bh_config = BHConfig(max_iter=1)
    initial_coords = np.zeros((10, 3))
    monkeypatch.setattr(bh, "random_cluster", lambda **kwargs: initial_coords.copy())
    monkeypatch.setattr(bh, "bh_rec_std_clusters",
                        lambda **kwargs: (initial_coords, -10.0, 2, 1, 0.01))
    bh.benchmark_bh(problem_config, bh_config, n_runs=2, target_energy=-10.0)

    csv_path = (tmp_path / "basin_hopping_data" / "LJ" / "basin_hopping" /
                "run_times_for_global_min" / "10atoms_2runs.csv")
    png_path = (tmp_path / "plots" / "LJ" / "basin_hopping" /
                "run_times" / "10atoms_2runs.png")
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["run_id", "best_energy", "iterations",
                                "accepted_iterations", "time_seconds"]
    assert df["run_id"].tolist() == [0, 1]
    assert png_path.is_file() and png_path.stat().st_size > 0


def test_empty_convergence_dataset(tmp_path, monkeypatch):
    """Save all 27 headers if the initial relaxation already reaches its target.

    The mocked trajectory isolates output handling from physical relaxation.
    """
    monkeypatch.chdir(tmp_path)
    problem_config = ProblemConfig(n_atoms=10, potential=_lj_potential())
    bh_config = BHConfig(max_iter=1)
    coords = np.zeros((10, 3))
    monkeypatch.setattr(bh, "random_cluster", lambda **kwargs: coords.copy())
    monkeypatch.setattr(bh, "_relax_and_evaluate",
                        lambda x, config: (x.copy(), -10.0))
    bh.generate_data(problem_config, bh_config, n_bh_runs=1, target_energy=-10.0)

    path = (tmp_path / "basin_hopping_data" / "LJ" / "ml_assisted_bh" /
            "training_datasets" / "ml_bh_10atoms_1runs_glob_max_iter.csv")
    df = pd.read_csv(path)
    assert df.shape == (0, 27)
    assert list(df.columns) == bh.OBSERVATION_COLUMNS
