"""Generate independent initial and restart structures for a single walker."""
import numpy as np


def generate_restart(problem, rng, density, min_separation):
    """Draw an unrelaxed cluster using the repository random-cluster generator.

    :param problem: Physical model providing atom count and characteristic distance.
    :param rng: Walker generator used to draw one unsigned 32-bit restart seed.
    :param density: Dimensionless density controlling the placement sphere.
    :param min_separation: Minimum spacing in units of the characteristic distance.
    :return: Independent floating-point (N, 3) coordinate copy and the seed used
        to generate it. The caller performs local relaxation and records the seed.
    :raises ValueError: If the generated array has an invalid shape or nonfinite values.
    """
    from ..feature_extraction import random_cluster
    seed = int(rng.integers(0, 2**32, dtype=np.uint32))
    coords = np.array(random_cluster(problem, density=density,
                       min_separation=min_separation, seed=seed), dtype=float, copy=True)
    if coords.shape != (problem.n_atoms, 3) or not np.isfinite(coords).all():
        raise ValueError("Random restart returned invalid coordinates.")
    return coords, seed
