"""Calculate the fixed stagnation allowance for each potential layer visit."""
def entry_patiences(layers, multipliers):
    """Compute patience from atom counts at entry into a phase.

    :param layers: Ordered mapping of layer names to atom index arrays.
    :param multipliers: Positive patience factors keyed by layer.
    :return: Zero for each empty layer. For other layers the allowance is
        max(1, floor(multiplier * atom_count)) unsuccessful attempts.

    The walker uses the selected layer's allowance for the full visit.
    For example, 22 intermediate atoms and multiplier 2 give patience 44.
    An improvement resets the counter, so the visit can exceed 44 proposals.
    """
    return {name: max(1, int(multipliers[name] * len(indices))) if len(indices) else 0
            for name, indices in layers.items()}
