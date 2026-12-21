"""Vectorized full-active-layer perturbations; independent per-atom draws."""

import numpy as np


def perturb_vectorized(
    coords, centre, layer, indices, rng, magnitudes_config, surface_max_radial_cosine
):
    # Same probability law; different random-number ordering.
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
    z = rng.uniform(-1, upper, size=n)
    xy = np.sqrt(1 - z * z)
    cosphi, sinphi = np.cos(phi), np.sin(phi)
    dirs = np.column_stack([xy * cosphi, xy * sinphi, z])
    if radial_mask.any():
        r = raw[radial_mask] / radii[radial_mask, None]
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
