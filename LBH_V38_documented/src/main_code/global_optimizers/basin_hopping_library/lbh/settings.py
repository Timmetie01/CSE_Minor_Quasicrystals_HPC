"""Validate the flat mapping shared by saved presets and the dataclass adapter.

The required fields describe a complete experiment. Optional keys provide
radial ranking, intermediate splitting and explicit neutral rejection.
The richer campaign_config.json metadata is separate from the input preset.
"""

import json
import math
import re
from pathlib import Path

CONFIG_DIR = Path(__file__).with_name("configs")
from .layers import layer_order

OPTIONAL_FIELDS = {"surface_fraction", "split_intermediate", "accept_neutral"}
FIELDS = {
    "experiment",
    "n_atoms",
    "target",
    "reference_energy",
    "workers",
    "runs",
    "budget_per_run",
    "seed_start",
    "global_patience",
    "layer_multipliers",
    "layer_betas",
    "magnitude_distributions",
    "neighbor_cutoff",
    "core_radius",
    "surface_cn_less_than",
    "surface_max_radial_cosine",
    "min_improvement",
    "restart_density",
    "restart_min_separation",
    "optimizer",
    "stop_at_target",
    "coordinates",
    "chunk_size",
    "progress_every",
    "convergence_every",
}


def number(x, key, *, lower=None, strict=False, upper=None):
    """Check a finite numeric value against optional bounds.

    :param x: Python int or float. Boolean values are excluded.
    :param key: Setting name for error messages.
    :param lower: Optional lower bound.
    :param strict: Exclude equality at the lower bound when True.
    :param upper: Optional inclusive upper bound.
    :raises ValueError: If the value is invalid or outside the allowed interval.
    """
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"{key}: expected a finite number")
    if lower is not None and (x <= lower if strict else x < lower):
        raise ValueError(f"{key}: must be {'>' if strict else '>='} {lower}")
    if upper is not None and x > upper:
        raise ValueError(f"{key}: must be <= {upper}")


def validate(c):
    """Check all required fields and the consistency of layer-specific mappings.

    :param c: Complete flat preset dictionary.
    :return: The same dictionary, unchanged.
    :raises ValueError: For missing or unknown fields, invalid parameter values,
        an absent early-stop target or keys inconsistent with the layer order.

    A split preset requires outer_intermediate and inner_intermediate entries
    in all three layer mappings. An unsplit preset uses intermediate.
    """
    if isinstance(c, dict) and "surface_fraction" in c:
        number(c["surface_fraction"], "surface_fraction", lower=0, strict=True, upper=1)
    if not isinstance(c, dict) or set(c) - OPTIONAL_FIELDS != FIELDS:
        actual = set(c) if isinstance(c, dict) else set()
        raise ValueError(
            f"Preset fields: missing {sorted(FIELDS - actual)}, unknown {sorted(actual - FIELDS - OPTIONAL_FIELDS)}"
        )
    if not isinstance(c["experiment"], str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*", c["experiment"]
    ):
        raise ValueError("experiment must be a nonempty filename-safe label")
    for k in (
        "n_atoms",
        "workers",
        "runs",
        "budget_per_run",
        "seed_start",
        "global_patience",
        "surface_cn_less_than",
        "chunk_size",
        "progress_every",
        "convergence_every",
    ):
        minimum = 5 if k == "n_atoms" else 0 if k in ("seed_start", "progress_every") else 1
        if type(c[k]) is not int or c[k] < minimum:
            raise ValueError(f"{k}: expected integer >= {minimum}")
    for k in ("target", "reference_energy"):
        if c[k] is not None:
            number(c[k], k)
    if c["stop_at_target"] and c["target"] is None:
        raise ValueError("stop_at_target requires a target")
    for k in (
        "neighbor_cutoff",
        "core_radius",
        "min_improvement",
        "restart_density",
        "restart_min_separation",
    ):
        number(c[k], k, lower=0, strict=True)
    number(c["surface_max_radial_cosine"], "surface_max_radial_cosine", lower=-1, upper=1)
    for k in ("coordinates", "stop_at_target"):
        if type(c[k]) is not bool:
            raise ValueError(f"{k}: must be true or false")
    if c["optimizer"] not in ("repo", "auto", "v26-all"):
        raise ValueError("optimizer must be repo, auto or v26-all")
    split = c.get("split_intermediate", False)
    if type(split) is not bool:
        raise ValueError("split_intermediate must be true or false")
    order = layer_order(split)
    for k in ("layer_multipliers", "layer_betas", "magnitude_distributions"):
        if not isinstance(c[k], dict) or set(c[k]) != set(order):
            raise ValueError(f"{k}: expected layer keys {order}")
    for layer in order:
        number(c["layer_multipliers"][layer], f"layer_multipliers.{layer}", lower=0, strict=True)
        number(c["layer_betas"][layer], f"layer_betas.{layer}", lower=0)
        m = c["magnitude_distributions"][layer]
        if isinstance(m, dict) and "max_radial_cosine" in m:
            if layer == "surface":
                raise ValueError("Use surface_max_radial_cosine for surface")
            number(m["max_radial_cosine"], layer, lower=-1, upper=1)
        if (
            not isinstance(m, dict)
            or set(m) - {"max_radial_cosine"} != {"kind", "lower", "upper", "alpha", "beta"}
            or m["kind"] != "beta"
        ):
            raise ValueError(f"{layer}: expected scaled beta distribution")
        number(m["lower"], f"{layer}.lower", lower=0)
        number(m["upper"], f"{layer}.upper", lower=m["lower"], strict=True)
        for k in ("alpha", "beta"):
            number(m[k], f"{layer}.{k}", lower=0, strict=True)
    if type(c.get("accept_neutral", True)) is not bool:
        raise ValueError("accept_neutral must be true or false")
    return c


def load_config(name="v38"):
    """Load a complete JSON preset by existing path or by name in lbh/configs.

    :param name: Existing file path or preset basename with optional .json suffix.
    :return: Validated flat mapping.
    :raises FileNotFoundError: If neither lookup finds a file.
    :raises ValueError: For malformed JSON or invalid settings.

    The default name here is v38. The benchmark without --config uses its
    Python experiment() function. The packaged baseline is v38_cn9_baseline.
    """
    path = Path(name)
    if not path.is_file():
        path = CONFIG_DIR / (str(name) if str(name).endswith(".json") else f"{name}.json")
    return validate(json.loads(path.read_text()))
