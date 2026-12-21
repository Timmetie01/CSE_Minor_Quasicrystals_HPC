"""Partition a relaxed cluster into disjoint layers with stable atom indices.

The standard rule uses coordination and distance from the geometric centre.
Optional radial ranking and intermediate splitting support earlier presets.
All lengths use the same units as the coordinate array.
"""
from functools import lru_cache
import numpy as np
from numba import njit

LAYERS = ("surface", "intermediate", "core")
SPLIT_LAYERS = ("surface", "outer_intermediate", "inner_intermediate", "core")


def layer_order(split_intermediate=False):
    """Return the cyclic layer names, optionally splitting intermediate into two visits."""
    return SPLIT_LAYERS if split_intermediate else LAYERS

DEFAULT_NEIGHBOR_CUTOFF = 1.4
DEFAULT_CORE_RADIUS = 1.3
SURFACE_COORDINATION_LIMIT = 11


@njit(cache=True)
def coordination_numbers(coords, neighbor_cutoff=DEFAULT_NEIGHBOR_CUTOFF):
    """Count the neighbours of every atom using a strict distance cutoff.

    :param coords: Cartesian coordinates with shape (N, 3).
    :param neighbor_cutoff: Positive radius of the neighbourhood.
    :return: Length-N integer array. Each unordered pair increments both
        endpoints when its squared separation is below the squared cutoff.

    The loop uses O(N²) time and O(N) extra storage. Self-pairs are excluded.
    """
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
    """Estimate a surface population using a continuous Mackay shell index.

    :param n: Total cluster size.
    :param fraction: Fraction in (0, 1] of the estimated outer shell.
    :return: Rounded fraction of 10*k**2 + 2, clamped to [1, n], where k solves
        (10*k**3 + 15*k**2 + 11*k + 3)/3 = n by bisection.
    :raises ValueError: If fraction is outside the allowed interval.

    The caller caps this estimate at the number of non-core candidates.
    """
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
    """Assign every atom to one layer and return the geometric centre.

    :param coords: Finite (N, 3) coordinates with at least five atoms.
    :param neighbor_cutoff: Strict distance threshold used to count neighbours.
    :param core_radius: Inclusive radius around the arithmetic mean.
    :param coordination_limit: Exclusive upper bound for surface coordination.
        The standalone default is 11. The V38 CN9 preset passes 9 explicitly.
    :param surface_fraction: With None, use coordination alone for the surface.
        Otherwise preserve the computed core and select the most distant non-core
        atoms using radial_count. Equal radii favour smaller atom indices.
    :param split_intermediate: Divide remaining atoms by radius. The outer half
        receives the extra atom when the intermediate count is odd.
    :return: Centre vector of shape (3,) and an ordered dictionary mapping
        layer names to ascending arrays of zero-based atom indices.
    :raises ValueError: For invalid coordinates, cutoffs or shell fraction.

    Under the coordination rule, surface assignment takes priority. Among the
    remaining atoms, those within core_radius form the core. The rest make up
    the intermediate layer. Empty layers retain an entry in the mapping.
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
            # Partition at the first selected radius. Resolve ties separately so the
            # selected count stays exact even for a symmetric shell.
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
    """Return a name-to-count mapping, including empty layers."""
    return {name: len(indices) for name, indices in layers.items()}


def logged_sizes(sizes, prefix):
    """Prefix layer counts for a CSV row and retain the combined intermediate count.

    :param sizes: Mapping of layer names to atom counts.
    :param prefix: Column prefix, for example "entry_" or "n_".
    :return: New mapping suitable for expanding into a trace row.
    """
    result = {prefix + name: n for name, n in sizes.items()}
    if "intermediate" not in sizes:
        result[prefix + "intermediate"] = sizes["outer_intermediate"] + sizes["inner_intermediate"]
    return result


def next_nonempty(layers, start_index):
    """Find the first populated layer in cyclic order, including start_index.

    :param layers: Ordered mapping from layer names to atom indices.
    :param start_index: Position at which to begin the search.
    :return: Integer index in the mapping's iteration order.
    :raises RuntimeError: If every layer is empty.
    """
    order = tuple(layers)
    for offset in range(len(order)):
        index = (start_index + offset) % len(order)
        if len(layers[order[index]]):
            return index
    raise RuntimeError("No atoms in any layer")

