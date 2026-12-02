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

Fixed random seeds are used where appropriate to ensure reproducibility.
Mock functions are used to isolate algorithmic behaviour from the
numerical behaviour of the local optimizer and potential calculations.
"""

import numpy as np
import pytest
from src.main_code.global_optimizers.basin_hopping_library import basin_hopping as bh
from src.main_code import potentials_calculations as pot
from src.main_code.local_optimizers.bfgs import LBFGS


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
    beta = 1.0
    max_iter = 1000
    delta = 1.0

    optimized_coords, optimized_energy, iterations, accepted_moves, time_to_best, total_time = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            potential_function=pot.lennard_jones_potential,
            local_optimizer_wrapper=LBFGS,
            beta=beta,
            max_iter=max_iter,
            perturbation_type="random",
            delta=delta,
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
            pot.lennard_jones_potential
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


def test_basin_hopping_invalid_parameters():
    """
    Tests the input validation of the standard basin-hopping optimizer.

    Invalid parameter values must raise ValueError, while parameters
    with unsupported data types must raise TypeError.

    Verifies rejection of:
        - Negative inverse temperature.
        - Non-positive iteration count.
        - Non-integer iteration count.
        - Unsupported perturbation type.
        - Missing, negative or zero perturbation magnitude.
        - Non-boolean timing parameter.
        - Incorrect coordinate dimensions.
        - Empty atomic clusters.
        - Non-finite atomic coordinates.
    """

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0]
    ])

    # Inverse temperature must be non-negative
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            initial_coords,
            beta=-1.0,
            max_iter=10
        )

    # Iteration count must be positive
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=0
        )

    # Iteration count must be an integer
    with pytest.raises(TypeError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10.5
        )

    # Only the implemented perturbation type is supported
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10,
            perturbation_type="unsupported"
        )

    # Perturbation magnitude must be numeric
    with pytest.raises(TypeError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10,
            delta=None
        )

    # Perturbation magnitude cannot be negative
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10,
            delta=-1.0
        )

    # Perturbation magnitude cannot be zero
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10,
            delta=0.0
        )

    # Timing parameter must be a boolean
    with pytest.raises(TypeError):
        bh.basin_hopping_opt(
            initial_coords,
            max_iter=10,
            timed="True"
        )

    # Atomic coordinates must have shape (N, 3)
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            np.zeros((3, 2)),
            max_iter=10
        )

    # The cluster must contain at least one atom
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            np.empty((0, 3)),
            max_iter=10
        )

    # All coordinate values must be finite
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(
            np.array([[np.nan, 0.0, 0.0]]),
            max_iter=10
        )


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
    local_min_coords = LBFGS(initial_coords)

    local_min_energy = pot.cluster_potential(
        local_min_coords,
        pot.lennard_jones_potential
    )

    # Basin-hopping parameters
    beta = 1.0
    max_iter = 1000
    delta = 1.0

    optimized_coords, optimized_energy, iterations, accepted_moves, time_to_best, total_time = (
        bh.basin_hopping_opt(
            input_coords=local_min_coords,
            potential_function=pot.lennard_jones_potential,
            local_optimizer_wrapper=LBFGS,
            beta=beta,
            max_iter=max_iter,
            perturbation_type="random",
            delta=delta,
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
            pot.lennard_jones_potential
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
    characteristic_distance = 2**(1/6)
    density = 0.5
    min_separation = 0.8

    coords = bh.random_cluster(
        n_atoms=n_atoms,
        characteristic_distance=characteristic_distance,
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

    coords = bh.random_cluster(n_atoms=10, seed=42)
    original_coords = coords.copy()

    delta = 1.8

    pert_coords = bh.random_perturbation(coords, delta)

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

    # Perform one basin-hopping iteration to isolate a single
    # Metropolis acceptance decision
    _, _, iterations, accepted_moves, _, _ = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            potential_function=pot.lennard_jones_potential,
            local_optimizer_wrapper=local_optimizer,
            beta=beta,
            max_iter=1,
            delta=1.0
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

    # Setting beta to zero ensures that both downhill and uphill
    # proposals are accepted
    best_coords, best_energy, iterations, accepted_moves, _, _ = (
        bh.basin_hopping_opt(
            input_coords=initial_coords,
            potential_function=pot.lennard_jones_potential,
            local_optimizer_wrapper=local_optimizer,
            beta=0.0,
            max_iter=2,
            delta=1.0
        )
    )

    # Verify that both iterations were performed and accepted
    assert iterations == 2
    assert accepted_moves == 2

    # Verify that the best energy and corresponding configuration
    # were preserved despite the subsequent accepted uphill move
    assert best_energy == -7.0
    assert np.array_equal(best_coords, coords_1)