"""Feature extraction and computational-cost benchmarks for basin hopping.

The module generates random atomic clusters and single-atom perturbations,
computes 20 structural and energetic descriptors before local relaxation,
and records supervised-learning outcomes after relaxation. ProblemConfig
provides the physical parameters and local optimiser; BHConfig supplies the perturbation scale
for feature timing experiments.

FEATURE_NAMES defines the fixed order of the complete feature vector and
training dataset columns. The four RF/XGB and LJ/OP feature lists define
independent model-specific subsets. Their order must agree with the
corresponding trained model. LJ_GLOBAL_MINIMA contains reference energies
for the standard Lennard-Jones potential and is not applicable to OP.

Coordinates are Cartesian arrays of shape (N, 3). The feature functions
assume consistent atom ordering and a single moved atom; they are not
individually responsible for validating every input. Distances and energies
use the units of the configured potential. Output paths are relative to the
working directory, normally the repository root.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from time import perf_counter
import matplotlib.pyplot as plt
from collections.abc import Callable
from src.main_code import potentials_calculations as pot
from .config import BHConfig, ProblemConfig

# Canonical order of all calculated features and training dataset columns.
FEATURE_NAMES = [
    "pert_energy_change",
    "minimum_distance_after",
    "force_magnitude_after",
    "displacement_magnitude",
    "coordination_before",
    "coordination_after",
    "neighbor_connections_changed",
    "mean_three_nearest_distances",
    "distance_from_center_before",
    "radial_displacement",
    "local_energy_before",
    "current_total_energy",
    "minimum_distance_before",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "second_shell_coordination_before",
    "mean_neighbor_distance_change",
    "nearest_neighbor_alignment",
    "local_distance_std_before",
    "distance_to_neighbor_centroid_after",
]

# Model-specific feature subsets; these may be reduced independently.
FEATURE_NAMES_RF_LJ = [
    "pert_energy_change",
    "minimum_distance_after",
    "force_magnitude_after",
    "displacement_magnitude",
    "coordination_before",
    "coordination_after",
    "neighbor_connections_changed",
    "mean_three_nearest_distances",
    "distance_from_center_before",
    "radial_displacement",
    "local_energy_before",
    "current_total_energy",
    "minimum_distance_before",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "second_shell_coordination_before",
    "mean_neighbor_distance_change",
    "nearest_neighbor_alignment",
    "local_distance_std_before",
    "distance_to_neighbor_centroid_after",
]

FEATURE_NAMES_XGB_LJ = [
    "pert_energy_change",
    "minimum_distance_after",
    "force_magnitude_after",
    "displacement_magnitude",
    "coordination_before",
    "coordination_after",
    "neighbor_connections_changed",
    "mean_three_nearest_distances",
    "distance_from_center_before",
    "radial_displacement",
    "local_energy_before",
    "current_total_energy",
    "minimum_distance_before",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "second_shell_coordination_before",
    "mean_neighbor_distance_change",
    "nearest_neighbor_alignment",
    "local_distance_std_before",
    "distance_to_neighbor_centroid_after",
]

FEATURE_NAMES_RF_OP = [
    "pert_energy_change",
    "minimum_distance_after",
    "force_magnitude_after",
    "displacement_magnitude",
    "coordination_before",
    "coordination_after",
    "neighbor_connections_changed",
    "mean_three_nearest_distances",
    "distance_from_center_before",
    "radial_displacement",
    "local_energy_before",
    "current_total_energy",
    "minimum_distance_before",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "second_shell_coordination_before",
    "mean_neighbor_distance_change",
    "nearest_neighbor_alignment",
    "local_distance_std_before",
    "distance_to_neighbor_centroid_after",
]

FEATURE_NAMES_XGB_OP = [
    "pert_energy_change",
    "minimum_distance_after",
    "force_magnitude_after",
    "displacement_magnitude",
    "coordination_before",
    "coordination_after",
    "neighbor_connections_changed",
    "mean_three_nearest_distances",
    "distance_from_center_before",
    "radial_displacement",
    "local_energy_before",
    "current_total_energy",
    "minimum_distance_before",
    "mean_three_nearest_distances_before",
    "radius_of_gyration_before",
    "second_shell_coordination_before",
    "mean_neighbor_distance_change",
    "nearest_neighbor_alignment",
    "local_distance_std_before",
    "distance_to_neighbor_centroid_after",
]

# Reference energies for the standard LJ potential (epsilon = sigma = 1).
# These values must not be used as OP convergence targets.
LJ_GLOBAL_MINIMA = {
    2: -1.000000,
    3: -3.000000,
    4: -6.000000,
    5: -9.103852,
    6: -12.712062,
    7: -16.505384,
    8: -19.821489,
    9: -24.113360,
    10: -28.422532,
    11: -32.765970,
    12: -37.967600,
    13: -44.326801,
    14: -47.845157,
    15: -52.322627,
    16: -56.815742,
    17: -61.317995,
    18: -66.530949,
    19: -72.659782,
    20: -77.177043,
    21: -81.684571,
    22: -86.809782,
    23: -92.844472,
    24: -97.348815,
    25: -102.372663,
    26: -108.315616,
    27: -112.873584,
    28: -117.822402,
    29: -123.587371,
    30: -128.286571,
    31: -133.586422,
    32: -139.635524,
    33: -144.842719,
    34: -150.044528,
    35: -155.756643,
    36: -161.825363,
    37: -167.033672,
    38: -173.928427,
    39: -180.033185,
    40: -185.249839,
    41: -190.536277,
    42: -196.277534,
    43: -202.364664,
    44: -207.688728,
    45: -213.784862,
    46: -220.680330,
    47: -226.012256,
    48: -232.199529,
    49: -239.091864,
    50: -244.549926,
    51: -251.253964,
    52: -258.229991,
    53: -265.203016,
    54: -272.208631,
    55: -279.248470,
    56: -283.643105,
    57: -288.342625,
    58: -294.378148,
    59: -299.738070,
    60: -305.875476,
    61: -312.008896,
    62: -317.353901,
    63: -323.489734,
    64: -329.620147,
    65: -334.971532,
    66: -341.110599,
    67: -347.252007,
    68: -353.394542,
    69: -359.882566,
    70: -366.892251,
    71: -373.349661,
    72: -378.637253,
    73: -384.789377,
    74: -390.908500,
    75: -397.492331,
    76: -402.894866,
    77: -409.083517,
    78: -414.794401,
    79: -421.810897,
    80: -428.083564,
    81: -434.343643,
    82: -440.550425,
    83: -446.924094,
    84: -452.657214,
    85: -459.055799,
    86: -465.384493,
    87: -472.098165,
    88: -479.032630,
    89: -486.053911,
    90: -492.433908,
    91: -498.811060,
    92: -505.185309,
    93: -510.877688,
    94: -517.264131,
    95: -523.640211,
    96: -529.879146,
    97: -536.681383,
    98: -543.665361,
    99: -550.666526,
    100: -557.039820,
}

# Initial cluster generation
def random_cluster(
    problem_config: ProblemConfig,
    density: float = 0.5,
    min_separation: float = 0.8,
    seed: int | None = None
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
    radius = characteristic_distance * (
        3 * n_atoms / (4 * np.pi * density)
    ) ** (1 / 3)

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
            if all(np.linalg.norm(point - atom) >= minimum_distance
                   for atom in coords):
                coords.append(point)
                break

        else:
            raise RuntimeError(
                "Could not place all atoms; try a lower density"
            )

    return np.array(coords)

# Single-atom random perturbation
def random_perturbation(
    coords: np.ndarray,
    delta: float,
    problem_config: ProblemConfig,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Randomly displace one atom in a uniformly distributed direction.

    The displacement magnitude is sampled uniformly between the
    potential-specific minimum magnitude and delta.

    Minimum perturbation magnitudes:
        LJ: 1.0
        OP: 0.5

    No rejection sampling is performed.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param delta: float
        Maximum Euclidean displacement magnitude.
    :param problem_config: ProblemConfig
        Physical configuration determining the potential type.
    :param rng: numpy.random.Generator or None
        Optional random number generator. Defaults to NumPy's
        global random state.
    :returns: ndarray, shape (N, 3)
        Copy of the cluster with exactly one atom displaced.
    :raises ValueError:
        If the potential type or displacement bounds are invalid.
    """

    potential_type = problem_config.potential_function_type

    if potential_type == "LJ":
        min_magnitude = 0.9

    elif potential_type == "OP":
        min_magnitude = 0.5

    else:
        raise ValueError("Unsupported potential type")

    if not np.isfinite(delta) or delta <= min_magnitude:
        raise ValueError(
            "delta must be finite and greater than min_magnitude"
        )

    new_coords = coords.copy()

    if rng is None:
        idx = np.random.randint(len(coords))
        u, v, w = np.random.uniform(0, 1, 3)
    else:
        idx = rng.integers(len(coords))
        u, v, w = rng.uniform(0, 1, 3)

    # Generate a uniformly distributed direction.
    z = 2 * u - 1
    phi = 2 * np.pi * v
    radial = np.sqrt(1 - z**2)

    direction = np.array([
        radial * np.cos(phi),
        radial * np.sin(phi),
        z,
    ])

    # Generate a uniformly distributed magnitude.
    magnitude = min_magnitude + (delta - min_magnitude) * w

    new_coords[idx] += magnitude * direction

    return new_coords


def atom_distances(coords: np.ndarray, atom_idx: int) -> np.ndarray:
    """
    Calculate distances from one atom to all other atoms.

    For atom i, the distance to atom j is ||r_i - r_j||. No distance
    cutoff or periodic boundary condition is applied.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: ndarray, shape (N-1,)
        Euclidean distances, in original atom order with the selected atom removed.
    """
    differences = coords - coords[atom_idx]
    distances = np.linalg.norm(differences, axis=1)
    return np.delete(distances, atom_idx)


def atom_pair_energy(coords: np.ndarray, atom_idx: int,
                     position: np.ndarray, potential_function: Callable) -> float:
    """
    Calculate the interaction energy of an atom at a specified position.

    The selected atom is excluded from the other-atom coordinates. The
    energy is sum_{j != i} V(||position - r_j||). Each interaction with
    the selected atom is counted once; this is not the total cluster energy.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param position: ndarray, shape (3,)
        Position at which the selected atom is evaluated.
    :param potential_function: Callable
        Pair potential V(r), mapping interatomic separation to energy.
    :returns: float
        Sum of pair energies involving the selected atom.
    """
    other_atoms = np.delete(coords, atom_idx, axis=0)
    distances = np.linalg.norm(other_atoms - position, axis=1)

    return float(sum(potential_function(float(r)) for r in distances))


# Feature 1: log transformed Energy change before local optimization

def pert_energy_change(coords: np.ndarray, pert_coords: np.ndarray,
                       atom_idx: int, potential_function: Callable) -> float:
    """
    Feature 1: Signed log-transformed pre-relaxation energy change.

    Compute dE = E_new - E_old using only interactions involving the
    moved atom. For a single-atom perturbation this equals the total
    cluster energy change. Return sign(dE)*log(1 + abs(dE)), preserving
    the direction of the change while compressing large magnitudes.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param potential_function: Callable
        Pair potential V(r), mapping interatomic separation to energy.
    :returns: float
        Signed log1p-transformed energy change.
    :raises ValueError: If the untransformed energy change is not finite.
    """

    old_energy = atom_pair_energy(
        coords, atom_idx, coords[atom_idx], potential_function
    )

    new_energy = atom_pair_energy(
        pert_coords, atom_idx, pert_coords[atom_idx], potential_function
    )

    delta_energy = new_energy - old_energy

    if not np.isfinite(delta_energy):
        raise ValueError("Perturbation energy change is not finite")

    return float(np.sign(delta_energy) * np.log1p(abs(delta_energy)))


# Feature 2: Minimum distance after perturbation

def minimum_distance_after(pert_coords: np.ndarray, atom_idx: int) -> float:
    """
    Feature 2: Minimum interatomic distance after perturbation.

    Requires at least two atoms. Small distances may indicate a strongly
    repulsive configuration before local relaxation.

    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Smallest distance from the moved atom to another atom.
    """
    distances = atom_distances(pert_coords, atom_idx)
    return float(np.min(distances))


# Feature 3: Force magnitude after perturbation

def force_magnitude_after(
    pert_coords: np.ndarray,
    atom_idx: int,
    potential_derivative_function: Callable = pot.lennard_jones_derivative
) -> float:

    """
    Feature 3: Log-transformed magnitude of the force acting
    on the perturbed atom.

    For atom i, sum the force contributions -V'(r_ij)*(r_i-r_j)/r_ij
    for all j != i, then take the norm of the resulting vector.
    Return log(1 + F), where F is the magnitude of the net force,
    not the sum of force magnitudes.

    The logarithmic transformation compresses extreme force magnitudes
    while preserving their ordering and preventing float32 overflow
    when training machine learning models.

    Coincident atoms are not handled explicitly; distances must be nonzero.

    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param potential_derivative_function: Callable
        Radial derivative dV/dr of the selected pair potential.
        Defaults to the Lennard-Jones derivative.
    :returns: float
        Log1p-transformed Euclidean norm of the net force vector.
    :raises ValueError:
        If the untransformed force magnitude is not finite.
    """

    other_atoms = np.delete(pert_coords, atom_idx, axis=0)

    vectors = pert_coords[atom_idx] - other_atoms

    distances = np.linalg.norm(vectors, axis=1)

    force = np.zeros(3)

    for j in range(len(distances)):

        force -= (
            potential_derivative_function(distances[j])
            * vectors[j] / distances[j]
        )

    force_magnitude = np.linalg.norm(force)

    if not np.isfinite(force_magnitude):
        raise ValueError("Force magnitude is not finite")

    return float(np.log1p(force_magnitude))
# Feature 4: Displacement magnitude

def displacement_magnitude(coords: np.ndarray, pert_coords: np.ndarray,
                           atom_idx: int) -> float:
    """
    Feature 4: Euclidean displacement of the selected atom.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Norm of pert_coords[atom_idx] - coords[atom_idx].
    """
    displacement = pert_coords[atom_idx] - coords[atom_idx]
    return float(np.linalg.norm(displacement))


# Feature 5: Coordination number before perturbation

def coordination_before(coords: np.ndarray, atom_idx: int,
                        cutoff: float) -> int:
    """
    Feature 5: First-shell coordination number before perturbation.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :returns: int
        Number of other atoms at distance strictly below cutoff.
    """
    distances = atom_distances(coords, atom_idx)
    return int(np.count_nonzero(distances < cutoff))


# Feature 6: Coordination number after perturbation

def coordination_after(pert_coords: np.ndarray, atom_idx: int,
                       cutoff: float) -> int:
    """
    Feature 6: First-shell coordination number after perturbation.

    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :returns: int
        Number of other atoms at distance strictly below cutoff.
    """
    distances = atom_distances(pert_coords, atom_idx)
    return int(np.count_nonzero(distances < cutoff))


# Feature 7: Number of neighbour connections changed

def neighbor_connections_changed(coords: np.ndarray, pert_coords: np.ndarray,
                                 atom_idx: int, cutoff: float) -> int:
    """
    Feature 7: Number of first-shell neighbour connections gained or lost.

    Compare the two Boolean neighbour masks atom by atom. Both newly
    formed and lost connections contribute equally to the count; it is
    not the signed change in coordination number.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :returns: int
        Count of atoms whose neighbour status differs between configurations.
    """
    distances_before = atom_distances(coords, atom_idx)
    distances_after = atom_distances(pert_coords, atom_idx)

    neighbors_before = distances_before < cutoff
    neighbors_after = distances_after < cutoff

    return int(np.count_nonzero(neighbors_before != neighbors_after))


# Feature 8: Mean distance to three nearest neighbours after perturbation

def mean_three_nearest_distances(pert_coords: np.ndarray,
                                 atom_idx: int) -> float:
    """
    Feature 8: Mean nearest-neighbour distance after perturbation.

    Requires at least two atoms. The nearest neighbours are selected
    by distance, independently of any coordination shell cutoff.

    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Mean of the smallest min(3, N-1) distances.
    """
    distances = np.sort(atom_distances(pert_coords, atom_idx))
    return float(np.mean(distances[:3]))


# Feature 9: Distance from cluster centre before perturbation

def distance_from_center_before(
    coords: np.ndarray,
    atom_idx: int,
) -> float:
    """
    Feature 9: Normalised distance of the selected atom from
    the cluster centre.

    The distance is divided by the radius of gyration of
    the original cluster, making it more comparable across
    different cluster sizes.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom.
    :returns: float
        Dimensionless distance from the cluster centre.
    :raises ValueError:
        If the radius of gyration is zero or non-finite.
    """

    center = np.mean(coords, axis=0)

    squared_distances = np.sum(
        (coords - center)**2,
        axis=1,
    )

    radius = np.sqrt(np.mean(squared_distances))

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid radius of gyration")

    distance = np.sqrt(squared_distances[atom_idx])

    return float(distance / radius)

# Feature 10: Radial displacement

def radial_displacement(coords: np.ndarray, pert_coords: np.ndarray,
                        atom_idx: int) -> float:
    """
    Feature 10: Signed radial component of the displacement.

    The reference centre is the arithmetic mean of the original coordinates.
    Project the displacement onto the unit vector from that centre to the
    original atom position. Positive values indicate outward motion, negative
    values inward motion. This is a projection, not the exact change in
    distance from the centre. If the original atom lies at the centre,
    the direction is undefined and the function returns zero.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Outward radial projection of the displacement, or 0.0 at the centre.
    """
    center = np.mean(coords, axis=0)

    radial_vector = coords[atom_idx] - center
    radial_distance = np.linalg.norm(radial_vector)

    if radial_distance == 0:
        return 0.0

    displacement = pert_coords[atom_idx] - coords[atom_idx]
    radial_direction = radial_vector / radial_distance

    return float(np.dot(displacement, radial_direction))


# Feature 11: Local potential energy before perturbation

def local_energy_before(coords: np.ndarray, atom_idx: int,
                        potential_function: Callable) -> float:
    """
    Feature 11: Local interaction energy before perturbation.

    No factor of one half is applied because each interaction with
    the selected atom is included once. The result is not the energy
    of the entire cluster.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param potential_function: Callable
        Pair potential V(r), mapping interatomic separation to energy.
    :returns: float
        Sum of pairwise energies involving the selected atom.
    """
    return atom_pair_energy(coords, atom_idx, coords[atom_idx], potential_function)


# Feature 12: Current total cluster energy
def current_total_energy(
    coords: np.ndarray,
    potential_function: Callable,
) -> float:
    """
    Feature 12: Average potential energy per atom before
    perturbation.

    The total pairwise cluster energy is divided by the
    number of atoms to reduce dependence on cluster size.

    No reference global minimum is required.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param potential_function: Callable
        Pair potential V(r), mapping interatomic separation
        to energy.
    :returns: float
        Total cluster potential energy divided by N.
    """

    n_atoms = len(coords)

    total_energy = pot.cluster_potential(
        coords,
        potential_function,
    )

    return float(total_energy / n_atoms)

# Feature 13: Minimum distance before perturbation

def minimum_distance_before(coords: np.ndarray, atom_idx: int) -> float:
    """
    Feature 13: Minimum interatomic distance before perturbation.

    Requires at least two atoms.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Smallest distance from the selected atom to another atom.
    """
    distances = atom_distances(coords, atom_idx)
    return float(np.min(distances))


# Feature 14: Mean distance to three nearest neighbours before perturbation

def mean_three_nearest_distances_before(coords: np.ndarray,
                                        atom_idx: int) -> float:
    """
    Feature 14: Mean nearest-neighbour distance before perturbation.

    Requires at least two atoms. Neighbours are selected by distance,
    not by a fixed cutoff.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Mean of the smallest min(3, N-1) distances.
    """
    distances = np.sort(atom_distances(coords, atom_idx))
    return float(np.mean(distances[:3]))


# Feature 15: Radius of gyration before perturbation
def radius_of_gyration_before(
    coords: np.ndarray,
    characteristic_distance: float,
) -> float:
    """
    Feature 15: Normalised radius of gyration of the cluster.

    The radius of gyration is divided by the characteristic
    interaction distance and N**(1/3) to account for the
    approximate spatial scaling of compact 3D clusters.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param characteristic_distance: float
        Characteristic interaction distance of the potential.
    :returns: float
        Dimensionless radius of gyration.
    :raises ValueError:
        If the characteristic distance is invalid.
    """

    if (
        not np.isfinite(characteristic_distance)
        or characteristic_distance <= 0
    ):
        raise ValueError("Invalid characteristic distance")

    n_atoms = len(coords)

    center = np.mean(coords, axis=0)

    squared_distances = np.sum(
        (coords - center)**2,
        axis=1,
    )

    radius = np.sqrt(np.mean(squared_distances))

    normalised_radius = radius / (
        characteristic_distance * n_atoms**(1 / 3)
    )

    return float(normalised_radius)

# Feature 16: Second-shell coordination number

def second_shell_coordination_before(coords: np.ndarray, atom_idx: int,
                                     cutoff: float,
                                     second_cutoff: float) -> int:
    """
    Feature 16: Second-shell coordination number before perturbation.

    The two thresholds define a radial shell, not a graph-based second
    neighbour relationship. The thresholds are structural descriptors,
    not truncations of the physical pair potential.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :param second_cutoff: float
        Outer second-shell threshold, strictly greater than cutoff.
    :returns: int
        Count of atoms with cutoff <= r < second_cutoff.
    """
    distances = atom_distances(coords, atom_idx)

    return int(np.count_nonzero(
        (distances >= cutoff) & (distances < second_cutoff)
    ))


# Feature 17: Mean distance change to original neighbours

def mean_neighbor_distance_change(coords: np.ndarray, pert_coords: np.ndarray,
                                  atom_idx: int, cutoff: float) -> float:
    """
    Feature 17: Mean signed distance change to original first-shell neighbours.

    Identify the neighbours before the perturbation, then compute
    r_after - r_before for those same atoms, even if they leave the shell.
    Positive values indicate average separation; negative values indicate
    average approach.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :returns: float
        Mean change in distance to the original neighbours, or 0.0 if none.
    """
    distances_before = atom_distances(coords, atom_idx)
    distances_after = atom_distances(pert_coords, atom_idx)

    neighbors = distances_before < cutoff

    if not np.any(neighbors):
        return 0.0

    distance_changes = distances_after[neighbors] - distances_before[neighbors]

    return float(np.mean(distance_changes))


# Feature 18: Alignment with nearest-neighbour direction

def nearest_neighbor_alignment(coords: np.ndarray, pert_coords: np.ndarray,
                               atom_idx: int) -> float:
    """
    Feature 18: Alignment of displacement with the original nearest neighbour.

    Select the nearest atom in the original configuration. Compute the
    normalised dot product of the displacement and the vector pointing
    towards that neighbour. +1 indicates motion towards it, -1 away,
    and 0 orthogonal motion (or a degenerate vector). Requires N >= 2.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Cosine similarity (approximately between -1 and 1), or 0.0
        if either vector has zero norm.
    """
    other_atoms = np.delete(coords, atom_idx, axis=0)
    vectors = other_atoms - coords[atom_idx]

    distances = np.linalg.norm(vectors, axis=1)
    nearest_vector = vectors[np.argmin(distances)]

    displacement = pert_coords[atom_idx] - coords[atom_idx]

    norm_displacement = np.linalg.norm(displacement)
    norm_nearest = np.linalg.norm(nearest_vector)

    if norm_displacement == 0 or norm_nearest == 0:
        return 0.0

    return float(
        np.dot(displacement, nearest_vector)
        / (norm_displacement * norm_nearest)
    )


# Feature 19: Standard deviation of original neighbour distances

def local_distance_std_before(coords: np.ndarray, atom_idx: int,
                              cutoff: float) -> float:
    """
    Feature 19: Dispersion of original first-shell neighbour distances.

    Uses np.std with its default ddof=0. One neighbour also gives zero
    standard deviation. This is a measure of local distance variation,
    not angular ordering.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :param cutoff: float
        Positive first-shell distance threshold; neighbours satisfy r < cutoff.
    :returns: float
        Population standard deviation of original neighbour distances,
        or 0.0 when the selected atom has no first-shell neighbours.
    """
    distances = atom_distances(coords, atom_idx)
    neighbors = distances[distances < cutoff]

    if len(neighbors) == 0:
        return 0.0

    return float(np.std(neighbors))


# Feature 20: Distance to centroid of original nearest neighbours

def distance_to_neighbor_centroid_after(coords: np.ndarray,
                                        pert_coords: np.ndarray,
                                        atom_idx: int) -> float:
    """
    Feature 20: Distance to the centroid of the original nearest neighbours.

    Select the closest min(3, N-1) atoms before perturbation and compute
    the arithmetic mean of their original positions. Evaluate the distance
    from the perturbed atom to that fixed centroid. No coordination cutoff
    is used. Requires at least two atoms.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param atom_idx: int
        Zero-based index of the selected atom (0 <= atom_idx < N).
    :returns: float
        Distance from the moved atom to the original neighbour centroid.
    """
    other_atoms = np.delete(coords, atom_idx, axis=0)

    distances = atom_distances(coords, atom_idx)
    nearest_indices = np.argsort(distances)[:3]

    neighbor_center = np.mean(other_atoms[nearest_indices], axis=0)

    return float(np.linalg.norm(pert_coords[atom_idx] - neighbor_center))


# Combine all 20 features into a NumPy array
def calculate_features(
    coords: np.ndarray,
    pert_coords: np.ndarray,
    problem_config: ProblemConfig,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """
    Calculate selected pre-relaxation features for a single
    atom perturbation.

    If no feature subset is supplied, calculate all 20
    features in the canonical FEATURE_NAMES order.

    If a subset is supplied, calculate only the requested
    features, preserving their specified order.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before
        local relaxation.
    :param problem_config: ProblemConfig
        Physical configuration defining cluster size,
        potential, derivative and coordination thresholds.
    :param feature_names: list[str] or None
        Ordered list of features to calculate. If None,
        calculate all canonical features.
    :returns: ndarray
        Finite feature values in the requested order.
    :raises ValueError:
        If coordinates, cluster size, selected features,
        changed-atom count or resulting values are invalid.
    """

    potential_function = problem_config.potential_function

    potential_derivative_function = (
        problem_config.potential_derivative_function
    )

    cutoff = problem_config.cutoff
    second_cutoff = problem_config.second_cutoff

    # Select the requested features.
    if feature_names is None:
        feature_names = FEATURE_NAMES

    if not feature_names:
        raise ValueError("Feature list must not be empty")

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Feature list contains duplicates")

    if not set(feature_names).issubset(FEATURE_NAMES):
        raise ValueError("Unknown feature name")

    # Validate coordinate arrays.
    coords = np.asarray(coords, dtype=float)
    pert_coords = np.asarray(pert_coords, dtype=float)

    if (
        coords.shape != pert_coords.shape
        or coords.ndim != 2
        or coords.shape[1] != 3
    ):
        raise ValueError(
            "Both coordinate arrays must have shape (N, 3)"
        )

    if len(coords) < 2:
        raise ValueError("At least two atoms are required")

    if (
        not np.all(np.isfinite(coords))
        or not np.all(np.isfinite(pert_coords))
    ):
        raise ValueError("Coordinates must be finite")

    if len(coords) != problem_config.n_atoms:
        raise ValueError(
            "Number of atoms must match problem_config.n_atoms"
        )

    # Identify the perturbed atom.
    changed_atoms = np.flatnonzero(
        np.any(coords != pert_coords, axis=1)
    )

    if len(changed_atoms) != 1:
        raise ValueError("Exactly one atom must be perturbed")

    atom_idx = int(changed_atoms[0])

    # Define feature calculations without executing them.
    feature_functions = {

        "pert_energy_change":
            lambda: pert_energy_change(
                coords, pert_coords, atom_idx,
                potential_function
            ),

        "minimum_distance_after":
            lambda: minimum_distance_after(
                pert_coords, atom_idx
            ),

        "force_magnitude_after":
            lambda: force_magnitude_after(
                pert_coords, atom_idx,
                potential_derivative_function
            ),

        "displacement_magnitude":
            lambda: displacement_magnitude(
                coords, pert_coords, atom_idx
            ),

        "coordination_before":
            lambda: coordination_before(
                coords, atom_idx, cutoff
            ),

        "coordination_after":
            lambda: coordination_after(
                pert_coords, atom_idx, cutoff
            ),

        "neighbor_connections_changed":
            lambda: neighbor_connections_changed(
                coords, pert_coords, atom_idx, cutoff
            ),

        "mean_three_nearest_distances":
            lambda: mean_three_nearest_distances(
                pert_coords, atom_idx
            ),

        "distance_from_center_before":
            lambda: distance_from_center_before(
                coords, atom_idx
            ),

        "radial_displacement":
            lambda: radial_displacement(
                coords, pert_coords, atom_idx
            ),

        "local_energy_before":
            lambda: local_energy_before(
                coords, atom_idx, potential_function
            ),

        "current_total_energy":
            lambda: current_total_energy(
                coords, potential_function
            ),

        "minimum_distance_before":
            lambda: minimum_distance_before(
                coords, atom_idx
            ),

        "mean_three_nearest_distances_before":
            lambda: mean_three_nearest_distances_before(
                coords, atom_idx
            ),

        "radius_of_gyration_before":
            lambda: radius_of_gyration_before(
                coords,
                problem_config.characteristic_distance
            ),

        "second_shell_coordination_before":
            lambda: second_shell_coordination_before(
                coords, atom_idx, cutoff, second_cutoff
            ),

        "mean_neighbor_distance_change":
            lambda: mean_neighbor_distance_change(
                coords, pert_coords, atom_idx, cutoff
            ),

        "nearest_neighbor_alignment":
            lambda: nearest_neighbor_alignment(
                coords, pert_coords, atom_idx
            ),

        "local_distance_std_before":
            lambda: local_distance_std_before(
                coords, atom_idx, cutoff
            ),

        "distance_to_neighbor_centroid_after":
            lambda: distance_to_neighbor_centroid_after(
                coords, pert_coords, atom_idx
            ),
    }

    # Execute only the requested feature calculations.
    features = np.array([
        feature_functions[name]()
        for name in feature_names
    ], dtype=float)

    if not np.all(np.isfinite(features)):
        raise ValueError(
            "Feature calculation produced non-finite values"
        )

    return features
# Supervised-learning observation: features, labels and trajectory metadata
def create_observation(
    coords: np.ndarray,
    pert_coords: np.ndarray,
    new_coords: np.ndarray,
    best_energy_before: float,
    iteration: int,
    run_id: int,
    accepted: bool,
    problem_config: ProblemConfig,
    epsilon: float = 1e-5
) -> dict:
    """
    Record all candidate features and the realised outcome of one BH move.

    Features use only the coordinates available before local relaxation.
    The outcome is dE = E_relaxed - E_current; success is 1 if dE < -epsilon
    and 0 otherwise. It is relative to the current basin, not the global
    best energy or the Metropolis decision. The observation records accepted
    and rejected moves alike, provided the caller invokes it for both.
    Outcome fields are labels/metadata, not candidate prediction features.

    :param coords: ndarray, shape (N, 3)
        Cluster coordinates before perturbation.
    :param pert_coords: ndarray, shape (N, 3)
        Cluster coordinates after perturbation and before local relaxation.
    :param new_coords: ndarray, shape (N, 3)
        Candidate coordinates after local relaxation, before any acceptance
        decision changes the current state.
    :param best_energy_before: float
        Lowest energy encountered before this iteration.
    :param iteration: int
        Basin-hopping iteration number.
    :param run_id: int
        Identifier of the independent basin-hopping trajectory.
    :param accepted: bool
        Recorded result of the Metropolis acceptance decision.
    :param problem_config: ProblemConfig
        Physical configuration defining cluster size, pair potential, its
        derivative, characteristic distance and coordination shell cutoffs.
    :param epsilon: float
        Positive energy improvement threshold used for labelling (default
        1e-5). The caller is responsible for selecting a valid threshold.
    :returns: dict
        All 20 feature columns plus energy_after_optimization, delta_energy,
        success, best_energy_before, iteration, run_id and accepted.
    :raises ValueError: If feature extraction fails or relaxed coordinates have
        an invalid shape or contain non-finite values.
    """

    potential_function = problem_config.potential_function

    # Features calculated from the initial and perturbed coordinates
    features = calculate_features(
        coords=coords,
        pert_coords=pert_coords,
        problem_config=problem_config
    )

    new_coords = np.asarray(new_coords, dtype=float)
    if new_coords.shape != (problem_config.n_atoms, 3):
        raise ValueError("new_coords must have shape (n_atoms, 3)")

    if not np.all(np.isfinite(new_coords)):
        raise ValueError("new_coords must contain only finite values")

    # Energies before and after local optimization
    initial_energy = pot.cluster_potential(coords, potential_function)
    new_energy = pot.cluster_potential(new_coords, potential_function)

    delta_energy = new_energy - initial_energy
    success = int(delta_energy < -epsilon)

    # Construct one complete observation
    observation = dict(zip(FEATURE_NAMES, features))

    observation.update({
        "energy_after_optimization": new_energy,
        "delta_energy": delta_energy,
        "success": success,
        "best_energy_before": best_energy_before,
        "iteration": iteration,
        "run_id": run_id,
        "accepted": accepted
    })

    return observation

# Independent feature computation timing and output generation
def benchmark_feature_cost(
    problem_config: ProblemConfig,
    bh_config: BHConfig = BHConfig()
) -> pd.DataFrame:
    """
    Benchmark the standalone computational cost of all 20 ML features.

    Generate one initial cluster (seed 42, density 0.5, min_separation
    0.8), relax it with the configured local optimiser, potential and
    derivative, then
    create 100 single-atom perturbations using a separate generator seeded
    with 42. Every feature is evaluated on the same candidates. One warm-up
    call per feature is excluded from perf_counter timings, as are cluster
    generation, relaxation and candidate creation. Timings include Python
    loop and function-call overhead and do not measure end-to-end BH time.

    Save the ranked CSV to
    basin_hopping_data/{potential}/ml_assisted_bh/compute_expense_features/
    and the PNG to plots/{potential}/ml_assisted_bh/compute_expense_features/.
    Both use the stem {n_atoms}_atom_cluster and overwrite existing results
    with the same filename. Paths are relative to the working directory.
    All 20 features are timed regardless of model-specific feature subsets.

    :param problem_config: ProblemConfig
        Physical configuration defining cluster size, pair potential, its
        derivative, characteristic distance and coordination shell cutoffs.
        The local_optimizer_wrapper must accept coordinates and the keyword
        arguments potential_derivative_func, potential_func and
        print_convergence, and return relaxed coordinates of shape (N, 3).
    :param bh_config: BHConfig
        Basin-hopping settings (default BHConfig()). Only delta is used;
        beta and max_iter do not control this benchmark.
    :returns: pandas.DataFrame
        One row per feature, ordered by descending total_time_seconds.
        Columns: rank, feature, total_time_seconds, mean_time_seconds,
        mean_time_microseconds and percentage_of_total_time.
    :raises ValueError: If the configured cluster contains fewer than two atoms.
    :raises RuntimeError: If initial cluster generation cannot place all atoms.
    """

    n_iterations = 100
    n_atoms = problem_config.n_atoms
    potential_function_type = problem_config.potential_function_type
    potential_function = problem_config.potential_function
    potential_derivative_function = problem_config.potential_derivative_function
    cutoff = problem_config.cutoff
    second_cutoff = problem_config.second_cutoff
    delta = bh_config.delta

    if n_atoms < 2:
        raise ValueError("At least two atoms are required to benchmark features")

    # Generate initial cluster
    coords = random_cluster(
        problem_config=problem_config,
        density=0.5,
        min_separation=0.8,
        seed=42
    )

    # Locally optimize using the configured optimizer, potential and derivative
    coords = problem_config.local_optimizer_wrapper(coords)

    # Generate 100 random perturbations before timing
    rng = np.random.default_rng(42)

    candidates = []

    for _ in range(n_iterations):

        pert_coords = random_perturbation(
            coords,
            delta,
            problem_config,
            rng=rng,
        )

        atom_idx = np.flatnonzero(
            np.any(coords != pert_coords, axis=1)
        )[0]

        candidates.append((pert_coords, atom_idx))

        
    # Define feature calculations
    features = {
        "pert_energy_change":
            lambda p, i: pert_energy_change(
                coords, p, i, potential_function
            ),

        "minimum_distance_after":
            lambda p, i: minimum_distance_after(p, i),

        "force_magnitude_after":
            lambda p, i: force_magnitude_after(
                p, i, potential_derivative_function
            ),

        "displacement_magnitude":
            lambda p, i: displacement_magnitude(coords, p, i),

        "coordination_before":
            lambda p, i: coordination_before(coords, i, cutoff),

        "coordination_after":
            lambda p, i: coordination_after(p, i, cutoff),

        "neighbor_connections_changed":
            lambda p, i: neighbor_connections_changed(
                coords, p, i, cutoff
            ),

        "mean_three_nearest_distances":
            lambda p, i: mean_three_nearest_distances(p, i),

        "distance_from_center_before":
            lambda p, i: distance_from_center_before(coords, i),

        "radial_displacement":
            lambda p, i: radial_displacement(coords, p, i),

        "local_energy_before":
            lambda p, i: local_energy_before(
                coords, i, potential_function
            ),

        "current_total_energy":
            lambda p, i: current_total_energy(
                coords, potential_function
            ),

        "minimum_distance_before":
            lambda p, i: minimum_distance_before(coords, i),

        "mean_three_nearest_distances_before":
            lambda p, i: mean_three_nearest_distances_before(
                coords, i
            ),

        "radius_of_gyration_before":
            lambda p, i: radius_of_gyration_before(coords, problem_config.characteristic_distance),

        "second_shell_coordination_before":
            lambda p, i: second_shell_coordination_before(
                coords, i, cutoff, second_cutoff
            ),

        "mean_neighbor_distance_change":
            lambda p, i: mean_neighbor_distance_change(
                coords, p, i, cutoff
            ),

        "nearest_neighbor_alignment":
            lambda p, i: nearest_neighbor_alignment(
                coords, p, i
            ),

        "local_distance_std_before":
            lambda p, i: local_distance_std_before(
                coords, i, cutoff
            ),

        "distance_to_neighbor_centroid_after":
            lambda p, i: distance_to_neighbor_centroid_after(
                coords, p, i
            )
    }

    records = []

    # Benchmark each feature independently
    for feature_name, feature_function in features.items():

        # Warm-up call outside the timed loop
        feature_function(*candidates[0])

        # Start timer
        start_time = perf_counter()

        for pert_coords, atom_idx in candidates:

            feature_function(pert_coords, atom_idx)

        # Stop timer
        total_time = perf_counter() - start_time

        records.append({
            "feature": feature_name,
            "total_time_seconds": total_time,
            "mean_time_seconds": total_time / n_iterations,
            "mean_time_microseconds": (
                total_time / n_iterations * 1e6
            )
        })

    # Create results DataFrame
    df = pd.DataFrame(records)

    # Rank from most to least computationally expensive
    df = df.sort_values(
        by="total_time_seconds",
        ascending=False
    ).reset_index(drop=True)

    df.insert(0, "rank", df.index + 1)

    # Calculate percentage of total feature computation time
    df["percentage_of_total_time"] = (
        df["total_time_seconds"]
        / df["total_time_seconds"].sum()
        * 100
    )

    # Create output directories
    data_dir = Path(
        f"basin_hopping_data/{potential_function_type}/ml_assisted_bh/compute_expense_features"
    )

    plots_dir = Path(
        f"plots/{potential_function_type}/ml_assisted_bh/compute_expense_features"
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    file_name = f"{n_atoms}_atom_cluster"

    df.to_csv(
        data_dir / f"{file_name}.csv",
        index=False
    )

    # Plot feature computational expense
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        df["feature"],
        df["percentage_of_total_time"],
        color="steelblue"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Percentage of total feature computation time (%)")
    ax.set_ylabel("Feature")
    ax.set_title(f"{potential_function_type}{n_atoms} - Feature Computational Expense")

    fig.tight_layout()

    fig.savefig(
        plots_dir / f"{file_name}.png",
        dpi=300
    )

    plt.close(fig)

    print(df.to_string(index=False))

    return df
