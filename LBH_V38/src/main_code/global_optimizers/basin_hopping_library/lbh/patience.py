"""One layer budget per visit; frozen until next entry."""
def entry_patiences(layers, multipliers):
    return {name: max(1, int(multipliers[name] * len(indices))) if len(indices) else 0
            for name, indices in layers.items()}
