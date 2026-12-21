"""Repository-compatible random cluster generation for initial and restart states."""
import numpy as np


def generate_restart(problem, rng, density, min_separation):
    from ..feature_extraction import random_cluster
    seed = int(rng.integers(0, 2**32, dtype=np.uint32))
    coords = np.array(random_cluster(problem, density=density,
                       min_separation=min_separation, seed=seed), dtype=float, copy=True)
    if coords.shape != (problem.n_atoms, 3) or not np.isfinite(coords).all():
        raise ValueError("Random restart returned invalid coordinates.")
    return coords, seed
