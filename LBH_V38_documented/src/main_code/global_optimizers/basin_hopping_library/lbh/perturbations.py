"""Draw independent displacement magnitudes and directions for an entire active layer."""

import numpy as np


def perturb_vectorized(
    coords, centre, layer, indices, rng, magnitudes_config, surface_max_radial_cosine
):
    """Displace the selected atoms together before whole-cluster relaxation.

    :param coords: Current accepted Cartesian coordinates of shape (N, 3).
    :param centre: Geometric centre of that configuration.
    :param layer: Name of the active layer and key into magnitudes_config.
    :param indices: Nonempty array of unique atom indices in this layer.
    :param rng: Walker-local NumPy Generator, advanced by this proposal.
    :param magnitudes_config: Per-layer lower and upper bounds, Beta shape
        parameters and any optional non-surface radial cosine limit.
    :param surface_max_radial_cosine: Outward cosine cap used on the surface.
    :return: A new (N, 3) array with inactive atoms unchanged before relaxation.
    :raises ValueError: If there are no active atoms.

    Lengths follow lower + (upper - lower)*Beta(alpha, beta). Uniform azimuth
    and uniform cosine give uniform solid angle within the allowed directions.
    An atom at the centre has no outward axis and uses the full sphere.
    """
    # Preserve batch draw order for reproducible seeded trajectories.
    n = len(indices)
    if n == 0:
        raise ValueError("The active layer must contain at least one atom.")
    spec = magnitudes_config[layer]
    low, high = spec["lower"], spec["upper"]
    a, b = spec["alpha"], spec["beta"]
    magnitudes = low + (high - low) * rng.beta(a, b, size=n)
    phi = rng.uniform(0, 2 * np.pi, size=n)
    raw = coords[indices] - centre
    radii = np.linalg.norm(raw, axis=1)
    upper = np.ones(n)
    limit = surface_max_radial_cosine if layer == "surface" else spec.get("max_radial_cosine", 1.0)
    radial_mask = (radii > 0) if layer == "surface" or limit != 1.0 else np.zeros(n, dtype=bool)
    upper[radial_mask] = limit
    # For restricted atoms, z is measured along their own outward radius.
    # For isotropic atoms, using the fixed Cartesian z-axis gives the same law.
    z = rng.uniform(-1, upper, size=n)
    xy = np.sqrt(1 - z * z)
    cosphi, sinphi = np.cos(phi), np.sin(phi)
    dirs = np.column_stack([xy * cosphi, xy * sinphi, z])
    if radial_mask.any():
        r = raw[radial_mask] / radii[radial_mask, None]
        # Cross the radial direction with its least-aligned Cartesian axis to
        # obtain a stable tangent basis, even close to a coordinate axis.
        ref = np.zeros_like(r)
        ref[np.arange(len(r)), np.argmin(np.abs(r), axis=1)] = 1
        t1 = np.cross(r, ref)
        t1 /= np.linalg.norm(t1, axis=1)[:, None]
        t2 = np.cross(r, t1)
        dirs[radial_mask] = z[radial_mask, None] * r + xy[radial_mask, None] * (
            cosphi[radial_mask, None] * t1 + sinphi[radial_mask, None] * t2
        )
    result = coords.copy()
    result[indices] += magnitudes[:, None] * dirs
    return result
