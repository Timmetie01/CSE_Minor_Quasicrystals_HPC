"""Dynamic LJ layer partition; all lengths expressed in reduced LJ units (sigma)."""
from functools import lru_cache
import numpy as np
from numba import njit

LAYERS = ("surface", "intermediate", "core")
SPLIT_LAYERS = ("surface", "outer_intermediate", "inner_intermediate", "core")


def layer_order(split_intermediate=False):
    return SPLIT_LAYERS if split_intermediate else LAYERS

DEFAULT_NEIGHBOR_CUTOFF = 1.4
DEFAULT_CORE_RADIUS = 1.3
SURFACE_COORDINATION_LIMIT = 11


@njit(cache=True)
def coordination_numbers(coords, neighbor_cutoff=DEFAULT_NEIGHBOR_CUTOFF):
    """Count each unordered pair once, without an N x N temporary or square roots."""
    n = len(coords)
    counts = np.zeros(n, dtype=np.int64)
    cutoff2 = neighbor_cutoff * neighbor_cutoff
    for i in range(n):
        for j in range(i + 1, n):
            dx = coords[i, 0] - coords[j, 0]
            dy = coords[i, 1] - coords[j, 1]
            dz = coords[i, 2] - coords[j, 2]
            if dx*dx + dy*dy + dz*dz < cutoff2:
                counts[i] += 1
                counts[j] += 1
    return counts


@lru_cache(maxsize=128)
def radial_count(n, fraction):
    """Interpolate the Mackay shell index, then take a fraction of its shell."""
    if not 0 < fraction <= 1:
        raise ValueError("surface_fraction must be in (0, 1]")
    lo, hi = 0.0, n ** (1/3)
    for _ in range(60):
        k = (lo + hi) / 2
        if ((10*k + 15)*k + 11)*k + 3 < 3*n:
            lo = k
        else:
            hi = k
    return min(n, max(1, round(fraction * (10*hi**2 + 2))))


def classify_layers(coords, neighbor_cutoff=DEFAULT_NEIGHBOR_CUTOFF,
                    core_radius=DEFAULT_CORE_RADIUS, coordination_limit=SURFACE_COORDINATION_LIMIT,
                    *, surface_fraction=None, split_intermediate=False):
    """Keep the V38 core. Optionally select the outermost non-core atoms by radius.

    Returns centre and disjoint, stable index arrays covering every atom once.
    Omitting surface_fraction preserves the original coordination rule.
    """
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < 5:
        raise ValueError("Expected (N,3) coordinates with N >= 5")
    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite coordinates")
    if not np.isfinite(neighbor_cutoff) or neighbor_cutoff <= 0:
        raise ValueError("neighbor_cutoff must be positive and finite")
    if not np.isfinite(core_radius) or core_radius <= 0:
        raise ValueError("core_radius must be positive and finite")
    centre = coords.mean(axis=0)
    surface = coordination_numbers(coords, neighbor_cutoff) < coordination_limit
    r2 = np.sum((coords-centre)**2, axis=1)
    core = ~surface & (r2 <= core_radius**2)
    if surface_fraction is not None:
        candidates = np.flatnonzero(~core)
        count = min(radial_count(len(coords), surface_fraction), len(candidates))
        surface = np.zeros(len(coords), dtype=bool)
        if count:
            radii = r2[candidates]
            boundary = len(candidates) - count
            threshold = radii[np.argpartition(radii, boundary)[boundary]]
            surface[candidates[radii > threshold]] = True
            # At equal radii prefer lower atom indices for reproducibility.
            needed = count - np.count_nonzero(surface)
            surface[candidates[radii == threshold][:needed]] = True
    intermediate = np.flatnonzero(~(surface | core))
    if split_intermediate:
        # Sort the existing intermediate atoms by decreasing squared radius.
        # Ties retain atom-index order; the outer group gets any extra atom.
        ranked = intermediate[np.argsort(-r2[intermediate], kind="stable")]
        count = (len(ranked) + 1) // 2
        return centre, {
            "surface": np.flatnonzero(surface),
            "outer_intermediate": np.sort(ranked[:count]),
            "inner_intermediate": np.sort(ranked[count:]),
            "core": np.flatnonzero(core),
        }
    return centre, {
        "surface": np.flatnonzero(surface),
        "intermediate": intermediate,
        "core": np.flatnonzero(core),
    }


def layer_sizes(layers):
    return {name: len(indices) for name, indices in layers.items()}


def logged_sizes(sizes, prefix):
    """Include the combined intermediate count for old CSV readers."""
    result = {prefix + name: n for name, n in sizes.items()}
    if "intermediate" not in sizes:
        result[prefix + "intermediate"] = sizes["outer_intermediate"] + sizes["inner_intermediate"]
    return result


def next_nonempty(layers, start_index):
    """Find the first nonempty layer starting at a cyclic index, inclusive."""
    order = tuple(layers)
    for offset in range(len(order)):
        index = (start_index + offset) % len(order)
        if len(layers[order[index]]):
            return index
    raise RuntimeError("No atoms in any layer")

