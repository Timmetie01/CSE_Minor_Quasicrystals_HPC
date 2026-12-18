import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from typeguard import check_type

from src.main_code.global_optimizers.genetic_algorithm import cut_splice
from data.data_handling import ALLOWED_POTENTIALS

from src.main_code.visuals.visualization import find_lj_bonds, find_op_bonds
from src.main_code.global_optimizers import genetic_algorithm as ga
from src.main_code.potentials_calculations import (
    make_lennard_jones_potential,
    make_lennard_jones_derivative,
    cluster_potential,
)
from src.main_code.local_optimizers.fire import FIRE



def _add_cluster_to_subplot(
    plotter,
    coords,
    atom_colors,
    potential_str="LJ",
    potential_params=(1, 1),
    show_bonds=True,
    atom_radius=0.4,
    bond_radius=0.05,
    bond_color="lightgray",
    sphere_resolution=20,
    bond_resolution=20,
    smooth_shading=True,
    tol=0.05,
):
    """
    Renders a cluster onto the active PyVista subplot using glyph spheres and tubular bonds
    with per-atom RGB coloring.

    :param BackgroundPlotter plotter:
        Active PyVista plotter instance onto which the meshes are added.
    :param np.ndarray, nx3 coords:
        The 3D coordinates of the atoms to be plotted.
    :param list[str] atom_colors:
        Sequence of color names or hex strings (length ``n``) specifying the color of each atom.
    :param str, default="LJ" potential_str:
        The potential type used for bond distance calculation. Should be in ``ALLOWED_POTENTIALS``.
    :param tuple, default=(1, 1) potential_params:
        Parameters of the corresponding potential, e.g. ``(epsilon, sigma)`` or ``(frequency, phase_shift)``.
    :param bool, default=True show_bonds:
        Whether to compute and render cylindrical bond tubes between bonded atom pairs.
    :param float, default=0.4 atom_radius:
        The visual radius of each atom sphere.
    :param float, default=0.05 bond_radius:
        The visual radius of the cylinders representing bonds.
    :param str or tuple[str, str, str], default="lightgray" bond_color:
        The color(s) used for the bond cylinders.
    :param int, default=20 sphere_resolution:
        Theta and phi resolution of the rendered atom spheres.
    :param int, default=20 bond_resolution:
        Number of radial sides used when generating tubular bond meshes.
    :param bool, default=True smooth_shading:
        Enables smooth Gouraud/Phong shading on the rendered spheres if True.
    :param float, default=0.05 tol:
        Maximum absolute deviation from the equilibrium bond distance for two atoms to be considered bonded.
    :returns: None
    :raises ValueError:
        If ``show_bonds`` is True and ``potential_str`` is not in ``ALLOWED_POTENTIALS``.
    """
    if len(coords) == 0:
        return

    cloud = pv.PolyData(coords)
    cloud["radius"] = np.ones(len(coords)) * atom_radius

    rgb_array = np.array([pv.Color(c).int_rgb for c in atom_colors], dtype=np.uint8)
    cloud["colors"] = rgb_array

    spheres = cloud.glyph(
        scale="radius",
        geom=pv.Sphere(theta_resolution=sphere_resolution, phi_resolution=sphere_resolution),
        orient=False,
    )
    plotter.add_mesh(
        spheres,
        scalars="colors",
        rgb=True,
        smooth_shading=smooth_shading,
    )

    if not show_bonds:
        return

    if not isinstance(bond_color, tuple):
        bond_color = (bond_color, bond_color, bond_color)

    if potential_str == "LJ":
        lines, bond_points = find_lj_bonds(
            coords, potential_params[0], potential_params[1], tol=tol
        )
        if len(bond_points) > 0:
            bond_lines = pv.PolyData(bond_points, lines=lines)
            cylinders = bond_lines.tube(radius=bond_radius, n_sides=bond_resolution)
            plotter.add_mesh(cylinders, color=bond_color[0], smooth_shading=True)
    elif potential_str in ("OP", "raw_OP"):
        bond_tuple = find_op_bonds(tol=tol)
        for i in range(3):
            if len(bond_tuple[i][1]) > 0:
                bond_lines = pv.PolyData(bond_tuple[i][1], lines=bond_tuple[i][0])
                cylinders = bond_lines.tube(radius=bond_radius, n_sides=bond_resolution)
                plotter.add_mesh(cylinders, color=bond_color[i], smooth_shading=True)
    elif potential_str not in ALLOWED_POTENTIALS:
        raise ValueError(
            f"Choose one of the allowed potentials. You chose {potential_str}, "
            f"but only {ALLOWED_POTENTIALS} are allowed."
        )


def plot_cut_splice(
    pair,
    rng=None,
    potential_str="LJ",
    potential_params=(1, 1),
    show_bonds=True,
    atom_radius=0.4,
    bond_radius=0.05,
    bond_color="lightgray",
    sphere_resolution=20,
    bond_resolution=20,
    smooth_shading=True,
    tol=0.05,
    title="Cut & Splice Diagnostic",
):
    """
    Executes cut-and-splice crossover on a parent pair and renders a non-blocking 3-panel 3D plot.

    :param tuple[np.ndarray, np.ndarray] pair:
        Pair of parent cluster coordinate arrays ``(parent1, parent2)``, each of shape ``(K, 3)``.
    :param np.random.Generator, optional rng:
        Random number generator passed to ``cut_splice`` to sample the cutting plane normal.
    :param str, default="LJ" potential_str:
        The potential type used for bond distance calculation. Should be in ``ALLOWED_POTENTIALS``.
    :param tuple, default=(1, 1) potential_params:
        Parameters of the corresponding potential, e.g. ``(epsilon, sigma)`` or ``(frequency, phase_shift)``.
    :param bool, default=True show_bonds:
        Whether to compute and render cylindrical bond tubes between bonded atom pairs.
    :param float, default=0.4 atom_radius:
        The visual radius of each atom sphere.
    :param float, default=0.05 bond_radius:
        The visual radius of the cylinders representing bonds.
    :param str or tuple[str, str, str], default="lightgray" bond_color:
        The color(s) used for the bond cylinders.
    :param int, default=20 sphere_resolution:
        Theta and phi resolution of the rendered atom spheres.
    :param int, default=20 bond_resolution:
        Number of radial sides used when generating tubular bond meshes.
    :param bool, default=True smooth_shading:
        Enables smooth Gouraud/Phong shading on the rendered spheres if True.
    :param float, default=0.05 tol:
        Maximum absolute deviation from the equilibrium bond distance for two atoms to be considered bonded.
    :param str, default="Cut & Splice Diagnostic" title:
        Window title displayed on the plot window.
    :returns tuple[dict, BackgroundPlotter]:
        ``(details, plotter)`` where ``details`` is the dictionary returned by
        ``cut_splice(..., return_details=True)`` and ``plotter`` is the active PyVista plotter.
    """
    details = cut_splice(pair, rng=rng, return_details=True)

    p1 = details["p1"]
    p2 = details["p2"]
    unit_normal = details["normal"]
    keep1 = details["keep1"]
    keep2 = details["keep2"]
    child = details["child"]
    n1 = int(keep1.sum())

    max_extent = max(np.linalg.norm(p1, axis=1).max(), np.linalg.norm(p2, axis=1).max()) * 2.4
    cut_plane = pv.Plane(
        center=(0.0, 0.0, 0.0),
        direction=unit_normal,
        i_size=max_extent,
        j_size=max_extent,
    )

    render_kwargs = dict(
        potential_str=potential_str,
        potential_params=potential_params,
        show_bonds=show_bonds,
        atom_radius=atom_radius,
        bond_radius=bond_radius,
        bond_color=bond_color,
        sphere_resolution=sphere_resolution,
        bond_resolution=bond_resolution,
        smooth_shading=smooth_shading,
        tol=tol,
    )

    plotter = BackgroundPlotter(
        toolbar=False,
        menu_bar=False,
        editor=False,
        shape=(1, 3),
        window_size=(1500, 520),
        title=title,
    )

    # --- Panel 1: Parent 1 ---
    plotter.subplot(0, 0)
    plotter.add_text(f"Parent 1 (kept {n1}/{len(p1)})", font_size=11)
    p1_colors = ["limegreen" if k else "crimson" for k in keep1]
    _add_cluster_to_subplot(plotter, p1, p1_colors, **render_kwargs)
    plotter.add_mesh(cut_plane, color="dodgerblue", opacity=0.30, show_edges=True)

    # --- Panel 2: Parent 2 ---
    plotter.subplot(0, 1)
    plotter.add_text(f"Parent 2 (kept {keep2.sum()}/{len(p2)})", font_size=11)
    p2_colors = ["limegreen" if k else "crimson" for k in keep2]
    _add_cluster_to_subplot(plotter, p2, p2_colors, **render_kwargs)
    plotter.add_mesh(cut_plane, color="dodgerblue", opacity=0.30, show_edges=True)

    # --- Panel 3: Spliced Child ---
    plotter.subplot(0, 2)
    plotter.add_text(f"Child ({len(child)} atoms)", font_size=11)
    child_colors = ["limegreen"] * n1 + ["mediumseagreen"] * (len(child) - n1)
    _add_cluster_to_subplot(plotter, child, child_colors, **render_kwargs)
    plotter.add_mesh(cut_plane, color="dodgerblue", opacity=0.20)

    plotter.link_views()
    return details, plotter


def launch_history_gui(history, lj_pot):
    """
    Launches an interactive Tkinter GUI to browse recorded GA generations, inspect individual
    clusters in 3D, and visualize cut-and-splice crossover between two parents.

    :param list[tuple[int, list[np.ndarray]]] history:
        Recorded optimization history as a list of ``(gen_num, population)`` tuples returned by ``GA``.
    :param callable lj_pot:
        Pairwise potential energy function passed to ``cluster_potential`` to evaluate and rank members.
    :returns: None
    """
    check_type(history, list[tuple[int, list[np.ndarray]]])
    gen_map = {}
    for gen_num, pop in history:
        sorted_pop = sorted(
            [(cluster_potential(c, lj_pot), c) for c in pop],
            key=lambda x: x[0],
        )
        gen_map[gen_num] = sorted_pop

    gen_numbers = sorted(gen_map.keys())
    rng = np.random.default_rng()
    open_plotters = []

    state = {
        "tol": 0.1,
        "selected_gen_idx": 0,
        "selected_gen": gen_numbers[0],
        "selected_member_idx": 0,
        "pinned_idx": None,
        "active_column": "mem",
        "settings_open": False,
    }

    root = tk.Tk()
    root.title("GA Cluster Explorer")
    root.geometry("580x490")
    root.minsize(520, 450)

    style = ttk.Style(root)
    style.configure("Title.TLabel", font=("Segoe UI", 13, "bold"))
    style.configure("Section.TLabel", font=("Segoe UI", 10, "bold"))
    style.configure("Energy.TLabel", font=("Segoe UI", 10, "bold"))
    style.configure("Hint.TLabel", font=("Segoe UI", 8), foreground="#555555")
    style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8))

    main_frame = ttk.Frame(root, padding=20)
    main_frame.pack(fill="both", expand=True)

    # --- Top Bar ---
    top_bar = ttk.Frame(main_frame)
    top_bar.pack(fill="x", pady=(0, 14))
    ttk.Label(top_bar, text="GA Population Explorer", style="Title.TLabel").pack(side="left")

    def open_settings():
        state["settings_open"] = True
        settings_win = tk.Toplevel(root)
        settings_win.title("Plot Settings")
        settings_win.geometry("320x170")
        settings_win.resizable(False, False)
        settings_win.transient(root)
        settings_win.grab_set()

        def close_settings():
            state["settings_open"] = False
            settings_win.destroy()
            root.focus_set()

        settings_win.protocol("WM_DELETE_WINDOW", close_settings)

        s_frame = ttk.Frame(settings_win, padding=20)
        s_frame.pack(fill="both", expand=True)

        ttk.Label(s_frame, text="Tolerance (tol):", font=("Segoe UI", 10)).grid(
            row=0, column=0, sticky="w", pady=8
        )
        tol_var = tk.StringVar(value=str(state["tol"]))
        tol_entry = ttk.Entry(s_frame, textvariable=tol_var, width=14, font=("Segoe UI", 10))
        tol_entry.grid(row=0, column=1, sticky="e", padx=(10, 0), pady=8)
        tol_entry.focus_set()
        tol_entry.select_range(0, tk.END)

        def save_settings(*_):
            try:
                val = float(tol_var.get())
                if val < 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Invalid Value",
                    "Please enter a non-negative number for tol (e.g. 0.05).",
                    parent=settings_win,
                )
                return

            state["tol"] = val
            update_status_and_buttons()
            close_settings()

        tol_entry.bind("<Return>", save_settings)
        settings_win.bind("<Escape>", lambda _: close_settings())

        btn_row = ttk.Frame(s_frame)
        btn_row.grid(row=1, column=0, columnspan=2, pady=(16, 0))
        ttk.Button(btn_row, text="Save", command=save_settings).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Cancel", command=close_settings).pack(side="left", padx=6)

    ttk.Button(top_bar, text="⚙ Settings", command=open_settings).pack(side="right")

    # --- Middle Area: Two side-by-side scrollable Listboxes ---
    lists_frame = ttk.Frame(main_frame)
    lists_frame.pack(fill="both", expand=True)
    lists_frame.columnconfigure(0, weight=1)
    lists_frame.columnconfigure(1, weight=2)
    lists_frame.rowconfigure(1, weight=1)

    ttk.Label(lists_frame, text="Generation", style="Section.TLabel").grid(
        row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 6)
    )
    ttk.Label(lists_frame, text="Member", style="Section.TLabel").grid(
        row=0, column=1, sticky="w", padx=(10, 0), pady=(0, 6)
    )

    gen_container = ttk.Frame(lists_frame)
    gen_container.grid(row=1, column=0, sticky="nsew", padx=(0, 10))

    gen_scroll = ttk.Scrollbar(gen_container, orient="vertical")
    gen_listbox = tk.Listbox(
        gen_container,
        yscrollcommand=gen_scroll.set,
        exportselection=False,
        font=("Segoe UI", 10),
        activestyle="none",
        highlightthickness=2,
        highlightcolor="#0078D7",
    )
    gen_scroll.config(command=gen_listbox.yview)
    gen_listbox.pack(side="left", fill="both", expand=True)
    gen_scroll.pack(side="right", fill="y")

    for g in gen_numbers:
        gen_listbox.insert(tk.END, f"Generation {g}")

    mem_container = ttk.Frame(lists_frame)
    mem_container.grid(row=1, column=1, sticky="nsew", padx=(10, 0))

    mem_scroll = ttk.Scrollbar(mem_container, orient="vertical")
    mem_listbox = tk.Listbox(
        mem_container,
        yscrollcommand=mem_scroll.set,
        exportselection=False,
        font=("Segoe UI", 10),
        activestyle="none",
        highlightthickness=2,
        highlightcolor="#0078D7",
    )
    mem_scroll.config(command=mem_listbox.yview)
    mem_listbox.pack(side="left", fill="both", expand=True)
    mem_scroll.pack(side="right", fill="y")

    # --- Bottom Area: Status readout + Action Buttons ---
    status_var = tk.StringVar()
    ttk.Label(main_frame, textvariable=status_var, style="Energy.TLabel").pack(pady=(14, 8))

    btn_frame = ttk.Frame(main_frame)
    btn_frame.pack(pady=(0, 6))

    plot_btn = ttk.Button(btn_frame, text="Plot Selected Cluster", style="Action.TButton")
    plot_btn.pack(side="left", padx=6)

    pin_btn = ttk.Button(btn_frame, text="Pin Parent 1", style="Action.TButton")
    pin_btn.pack(side="left", padx=6)

    def refresh_member_labels():
        g = state["selected_gen"]
        pop_with_energies = gen_map[g]
        pinned = state["pinned_idx"]
        cur = state["selected_member_idx"]

        mem_listbox.delete(0, tk.END)
        for idx, (energy, _) in enumerate(pop_with_energies):
            tag = "  [Pinned P1]" if idx == pinned else ""
            mem_listbox.insert(tk.END, f"#{idx + 1:<2d}   (E = {energy:.6f}){tag}")
            if idx == pinned:
                mem_listbox.itemconfig(idx, bg="#D8EAFB", fg="#003E7E")

        if 0 <= cur < len(pop_with_energies):
            mem_listbox.selection_set(cur)
            mem_listbox.see(cur)

    def set_active_column(col):
        state["active_column"] = col
        if col == "gen":
            gen_listbox.config(highlightbackground="#0078D7")
            mem_listbox.config(highlightbackground="#CCCCCC")
            gen_listbox.focus_set()
        else:
            mem_listbox.config(highlightbackground="#0078D7")
            gen_listbox.config(highlightbackground="#CCCCCC")
            mem_listbox.focus_set()

    def update_status_and_buttons():
        g = state["selected_gen"]
        cur = state["selected_member_idx"]
        pinned = state["pinned_idx"]
        energy = gen_map[g][cur][0]

        if pinned is None:
            status_var.set(f"Gen {g}  |  Member #{cur + 1}  |  E = {energy:.6f}")
            pin_btn.config(text="Pin Parent 1")
        elif pinned == cur:
            status_var.set(f"Gen {g}  |  Member #{cur + 1} [Pinned P1]  |  E = {energy:.6f}")
            pin_btn.config(text="Unpin Parent 1")
        else:
            e_p1 = gen_map[g][pinned][0]
            status_var.set(
                f"Gen {g}  |  P1: #{pinned + 1} (E={e_p1:.3f})  |  Cursor: #{cur + 1} (E={energy:.3f})"
            )
            pin_btn.config(text="Splice with P1")

    def run_cut_splice(i1, i2):
        g = state["selected_gen"]
        tol_val = state["tol"]
        e1, c1 = gen_map[g][i1]
        e2, c2 = gen_map[g][i2]
        title = f"Cut & Splice — Gen {g}: #{i1 + 1} (E={e1:.4f}) + #{i2 + 1} (E={e2:.4f})"
        print(
            f"Plotting Cut & Splice for Generation {g}: "
            f"Member #{i1 + 1} (E = {e1:.6f}) + Member #{i2 + 1} (E = {e2:.6f}), tol = {tol_val}"
        )
        _, plotter = plot_cut_splice((c1, c2), tol=tol_val, rng=rng, title=title)
        open_plotters.append(plotter)

    def handle_pin_or_splice(*_):
        if state["settings_open"]:
            return
        cur = state["selected_member_idx"]
        pinned = state["pinned_idx"]

        if pinned is None:
            state["pinned_idx"] = cur
            refresh_member_labels()
            update_status_and_buttons()
        elif pinned == cur:
            state["pinned_idx"] = None
            refresh_member_labels()
            update_status_and_buttons()
        else:
            state["pinned_idx"] = None
            refresh_member_labels()
            update_status_and_buttons()
            run_cut_splice(pinned, cur)

    def select_gen_index(idx):
        idx = max(0, min(len(gen_numbers) - 1, idx))
        state["selected_gen_idx"] = idx
        state["selected_gen"] = gen_numbers[idx]
        state["pinned_idx"] = None
        gen_listbox.selection_clear(0, tk.END)
        gen_listbox.selection_set(idx)
        gen_listbox.see(idx)
        populate_members(keep_index=True)

    def select_member_index(idx):
        pop_size = len(gen_map[state["selected_gen"]])
        idx = max(0, min(pop_size - 1, idx))
        state["selected_member_idx"] = idx
        mem_listbox.selection_clear(0, tk.END)
        mem_listbox.selection_set(idx)
        mem_listbox.see(idx)
        update_status_and_buttons()

    def populate_members(keep_index=True):
        g = state["selected_gen"]
        pop_with_energies = gen_map[g]
        prev = state["selected_member_idx"] if keep_index else 0
        if prev >= len(pop_with_energies):
            prev = 0
        state["selected_member_idx"] = prev
        refresh_member_labels()
        select_member_index(prev)

    def on_gen_select(_event):
        sel = gen_listbox.curselection()
        if not sel:
            return
        set_active_column("gen")
        state["selected_gen_idx"] = sel[0]
        state["selected_gen"] = gen_numbers[sel[0]]
        state["pinned_idx"] = None
        populate_members(keep_index=True)

    def on_mem_select(_event):
        sel = mem_listbox.curselection()
        if not sel:
            return
        set_active_column("mem")
        state["selected_member_idx"] = sel[0]
        update_status_and_buttons()

    def on_plot(*_):
        if state["settings_open"]:
            return
        g = state["selected_gen"]
        m_idx = state["selected_member_idx"]
        tol_val = state["tol"]
        energy, cluster = gen_map[g][m_idx]
        title = f"Gen {g} — Member #{m_idx + 1} (E = {energy:.6f})"
        print(f"Plotting Generation {g}, Member #{m_idx + 1} (E = {energy:.6f}, tol = {tol_val})")

        plotter = BackgroundPlotter(
            toolbar=False,
            menu_bar=False,
            editor=False,
            title=title,
        )
        _add_cluster_to_subplot(
            plotter,
            cluster,
            atom_colors=["steelblue"] * len(cluster),
            tol=tol_val,
        )
        open_plotters.append(plotter)

    def on_close_gui():
        for p in open_plotters:
            try:
                p.close()
            except Exception:
                pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close_gui)

    plot_btn.config(command=on_plot)
    pin_btn.config(command=handle_pin_or_splice)

    def on_key_press(event):
        if state["settings_open"]:
            return "break"

        key = event.keysym.lower()
        ctrl_held = bool(event.state & 0x0004)

        if key in ("a", "left"):
            set_active_column("gen")
            return "break"
        elif key in ("d", "right"):
            set_active_column("mem")
            return "break"
        elif key in ("w", "up"):
            if state["active_column"] == "gen":
                select_gen_index(state["selected_gen_idx"] - 1)
            else:
                select_member_index(state["selected_member_idx"] - 1)
            return "break"
        elif key in ("s", "down"):
            if state["active_column"] == "gen":
                select_gen_index(state["selected_gen_idx"] + 1)
            else:
                select_member_index(state["selected_member_idx"] + 1)
            return "break"
        elif key in ("q"):
            if ctrl_held:
                set_active_column("mem")
                handle_pin_or_splice()
            else:
                on_plot()
            return "break"

    gen_listbox.bind("<<ListboxSelect>>", on_gen_select)
    mem_listbox.bind("<<ListboxSelect>>", on_mem_select)
    mem_listbox.bind("<Double-Button-1>", on_plot)

    root.bind_all("<KeyPress>", on_key_press)

    select_gen_index(0)
    set_active_column("mem")

    ttk.Label(
        main_frame,
        text="Controls: [W/S] Move   [A/D] Switch Column   [Q] Plot Single   [Ctrl+Q] Pin P1 & P2 for cut and splice",
        style="Hint.TLabel",
    ).pack()

    root.mainloop()


if __name__ == "__main__":
    def build_ga_operators(rng, cutoff_perc=0.5, mutation_prob=0.25, max_frac=0.15):
        lj_pot = make_lennard_jones_potential(1, 1)
        lj_der = make_lennard_jones_derivative(1, 1)

        selection = ga.make_callables(
            ga.truncation_selection,
            potential_func=lj_pot,
            cutoff_perc=cutoff_perc,
            rng=rng,
        )
        crossover = ga.make_callables(
            ga.cut_splice,
            max_attempts=1000,
            rng=rng,
        )
        mutation = ga.make_callables(
            ga.random_displacement,
            rng=rng,
            prob=mutation_prob,
            max_frac=max_frac,
        )
        local_optimizer = ga.make_callables(
            FIRE,
            potential_derivative_func=lj_der,
        )
        return selection, crossover, mutation, local_optimizer, lj_pot

    rng = np.random.default_rng(42)

    Np = 30
    n_atoms = 30
    initial_population = ga.rcube_initial_population(Np=Np, K=n_atoms, r=3.0)
    selection, crossover, mutation, local_optimizer, lj_pot = build_ga_operators(rng)

    history = [3]

    ga.GA(
        initial_population,
        selection,
        crossover,
        mutation,
        local_optimizer,
        number_of_iterations=3,
        elitism=2,
        history=history,
        verbose=True
    )
    launch_history_gui(history,lj_pot)

