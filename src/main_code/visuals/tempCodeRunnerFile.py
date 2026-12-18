def launch_history_gui(history, lj_pot):
    """
    Launches an interactive Tkinter GUI to browse recorded GA generations, inspect individual
    clusters in 3D, and visualize cut-and-splice crossover between two parents.

    Supports keyboard navigation (``W/S`` or Up/Down to move, ``A/D`` or Left/Right to switch columns,
    ``Q/E`` to plot the currently selected single cluster, and ``Ctrl+Q`` / ``Ctrl+E`` to pin Parent 1
    and automatically plot Cut & Splice upon selecting Parent 2).

    :param list[tuple[int, list[np.ndarray]]] history:
        Recorded optimization history as a list of ``(gen_num, population)`` tuples returned by ``GA``.
    :param callable lj_pot:
        Pairwise potential energy function passed to ``cluster_potential`` to evaluate and rank members.
    :returns: None
    """
  
    check_type(history, list[tuple[int, list[np.ndarray]]])  # Raises TypeCheckError if invalid
    gen_map = {}
    for gen_num, pop in