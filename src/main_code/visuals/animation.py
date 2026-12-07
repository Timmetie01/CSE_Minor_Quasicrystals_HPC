from unittest.mock import patch
import numpy as np
import pyvista as pv
import vtk
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from src.main_code.visuals.visualization import plot_cluster
from src.main_code.local_optimizers.bfgs import LBFGS
from data.data_handling import read_LJwales_data, read_database
from src.main_code.potentials_calculations import cluster_potential, make_tapered_oscillating_pair_potential, make_lennard_jones_potential


# =====================================================================
# 1. GENERAL BASE FUNCTIONS
# =====================================================================

def kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Computes the optimal 3D rotation matrix R (det = +1) that aligns coordinate
    set Q onto reference set P with minimal RMSD, preventing frame-to-frame
    spinning and mirror-image reflections.

    Assumes P and Q share the same origin (e.g., center of mass or a pinned
    anchor atom at (0, 0, 0)) and that row i in P corresponds to row i in Q.

    :param P: ndarray, shape (N, 3)
        Reference 3D coordinates from the previous frame.
    :param Q: ndarray, shape (N, 3)
        Target 3D coordinates from the next frame to be rotated onto P.
    :returns: ndarray, shape (3, 3)
        Proper orthogonal rotation matrix R satisfying R.T @ R = I and det(R) = +1,
        applied to row-vector coordinates via Q @ R.T.
    """
    H = Q.T @ P
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def match_and_align(
    coords_prev: np.ndarray,
    coords_next: np.ndarray,
    prev_anchor: int,
    match_indices: bool = True,
    pin_atom: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Aligns `coords_next` onto `coords_prev` in 3D space while tracking the same
    physical anchor atom across frames, even when atom indices are reordered
    or new atoms are added.

    :param coords_prev: ndarray, shape (N_prev, 3)
        Already-aligned 3D coordinates from the previous animation frame.
    :param coords_next: ndarray, shape (N_next, 3)
        Raw 3D coordinates for the upcoming frame (N_next >= N_prev).
    :param prev_anchor: int
        Row index of the tracked anchor atom inside `coords_prev`.
    :param match_indices: bool, default True
        If True, solves a 1-to-1 atom assignment (via candidate rotations and
        the Hungarian algorithm, using `linear_sum_assignment`) before rotating, 
        handling re-indexed or growing clusters. If False, assumes row i in 
        `coords_next` is already the same physical atom as row i in `coords_prev`.
    :param pin_atom: bool, default True
        If True, shifts coordinates so the tracked anchor atom stays fixed at
        (0, 0, 0). If False, centers the cluster's center of mass at (0, 0, 0).
    :returns: tuple[ndarray, int]
        aligned_coords_next : ndarray, shape (N_next, 3)
            `coords_next` shifted to the chosen origin and rotated to match
            `coords_prev`.
        next_anchor : int
            Row index of the tracked physical anchor atom inside `coords_next`.
    """
    
    # Fixed-N evolution: atom indices are already in 1-to-1 correspondence
    if not match_indices:
        next_anchor = prev_anchor
        if pin_atom:
            p_ref = coords_prev - coords_prev[prev_anchor]
            q_ref = coords_next - coords_next[next_anchor]
            R = kabsch_rotation(p_ref, q_ref)
            return q_ref @ R.T, next_anchor
        else:
            p_com = coords_prev - coords_prev.mean(axis=0)
            q_com = coords_next - coords_next.mean(axis=0)
            R = kabsch_rotation(p_com, q_com)
            return q_com @ R.T, next_anchor


    # Scrambled-N growth: atom indices are not in 1-to-1 correspondence yet

    # 1: Center both clusters at their centre of mass to find the rotation-invariant atom matching
    p_com = coords_prev - coords_prev.mean(axis=0)
    q_com = coords_next - coords_next.mean(axis=0)

    # 2: Generate candidate initial rotations (4 axis alignments + 24 evenly spread 3D angles)
    _, _, Vt_p = np.linalg.svd(p_com, full_matrices=False)
    _, _, Vt_q = np.linalg.svd(q_com, full_matrices=False)
    if Vt_p.shape[0] < 3:
        Vt_p = np.eye(3)
    if Vt_q.shape[0] < 3:
        Vt_q = np.eye(3)

    sign_flips = [
        np.diag([1, 1, 1]),
        np.diag([1, -1, -1]),
        np.diag([-1, 1, -1]),
        np.diag([-1, -1, 1]),
    ]
    candidates = [Vt_p.T @ S @ Vt_q for S in sign_flips]
    candidates = [R if np.linalg.det(R) > 0 else R @ np.diag([1, 1, -1]) for R in candidates]

    rng = np.random.default_rng(42)
    candidates.extend(Rotation.random(24, random_state=rng).as_matrix())

    # 3: Test candidate initial rotations and keep the best
    best_msd = np.inf
    best_row, best_col = None, None

    for R_init in candidates:
        dist_matrix = cdist(p_com, q_com @ R_init.T)
        row_ind, col_ind = linear_sum_assignment(dist_matrix)
        R_ref = kabsch_rotation(p_com[row_ind], q_com[col_ind])
        diff = p_com[row_ind] - (q_com[col_ind] @ R_ref.T)
        msd = np.mean(np.sum(diff ** 2, axis=1))
        if msd < best_msd:
            best_msd = msd
            best_row, best_col = row_ind, col_ind

    # 4: Return aligned coordinates and anchor
    anchor_pos = np.where(best_row == prev_anchor)[0][0]
    next_anchor = int(best_col[anchor_pos])

    if pin_atom:
        p_pinned = coords_prev - coords_prev[prev_anchor]
        q_pinned = coords_next - coords_next[next_anchor]
        R_final = kabsch_rotation(p_pinned[best_row], q_pinned[best_col])
        return q_pinned @ R_final.T, next_anchor
    else:
        R_final = kabsch_rotation(p_com[best_row], q_com[best_col])
        return q_com @ R_final.T, next_anchor


def compute_trajectory_bounds(
    aligned: list[np.ndarray],
    sphere_padding: float = 0.75,
) -> tuple[float, float, float, float, float, float]:
    """
    Computes padded global limits covering every atom across all 
    animation frames so the 3D frame stays fixed without clipping.

    :param aligned: list[ndarray]
        Sequence of coordinate arrays, each of shape (N, 3), representing
        aligned atom positions per frame (N may vary across frames).
    :param sphere_padding: float, default 0.75
        Margin added beyond the extreme atom centers along each axis (typically
        at least the rendered atom sphere radius so spheres do not clip at the
        frame edges).
    :returns: tuple[float, float, float, float, float, float]
        Padded bounding limits formatted as (xmin, xmax, ymin, ymax, zmin, zmax).
    """
    all_points = np.vstack(aligned)
    mins = all_points.min(axis=0) - sphere_padding
    maxs = all_points.max(axis=0) + sphere_padding
    return (
        float(mins[0]), float(maxs[0]),
        float(mins[1]), float(maxs[1]),
        float(mins[2]), float(maxs[2]),
    )


def subsample_indices(n_total: int, step: int) -> list[int]:
    """
    Generates evenly spaced frame indices `[0, step, 2*step, ...]` for
    downsampling a trajectory, always preserving the first and final frames.

    :param n_total: int
        Total number of frames in the trajectory.
    :param step: int
        Sampling stride between kept frames (must be >= 1; 1 keeps every frame).
    :returns: list[int]
        Sorted frame indices starting at the index of the first frame and ending 
        at the index of the final frame.
    """
    if step < 1:
        raise ValueError("step must be >= 1.")
    indices = list(range(0, n_total, step))
    if indices[-1] != n_total - 1:
        indices.append(n_total - 1)
    return indices


def animate_cluster(
    coords_list: list[np.ndarray],
    energies_list: list[float] | None = None,
    labels: list[str] | None = None,
    frame_delay: float = 0.7,
    gif_path: str | None = None,
    match_indices: bool = True,
    pin_atom: bool = True,
    potential_str: str = 'LJ',
    potential_params: tuple = (1,1)
):
    """
    Animates a sequence of atomic cluster configurations either in an interactive
    PyVista window or by exporting directly to an animated GIF file.

    Wraps the single-frame `plot_cluster` function by intercepting its `pv.Plotter`
    instantiation and `.show()` calls, reusing a single shared plotter across all
    aligned frames to maintain consistent camera bounds, HUD overlays, and responsive
    playback controls.

    :param coords_list: list[np.ndarray]
        Ordered sequence of atomic coordinate arrays, each of shape (N_i, 3).
    :param labels: list[str] | None, optional
        Display title for each frame shown in the upper-left HUD overlay. Defaults to
        `["N = <atom_count>", ...]` when None.
    :param frame_delay: float, optional
        Target delay in seconds between consecutive frames during playback (and inverse
        frame rate for GIF export). Defaults to 0.7.
    :param gif_path: str | None, optional
        Destination file path for GIF export. When None, opens an interactive GUI window 
        instead. Defaults to None.
    :param match_indices: bool, optional
        If True, matches atoms across frames with changing counts (cluster growth).
        If False, aligns frames assuming fixed atom indexing (cluster evolution).
        Defaults to True.
    :param pin_atom: bool, optional
        If True, anchors one physical reference atom at the origin (0, 0, 0) across
        all frames. If False, centers each frame's center of mass at (0, 0, 0).
        Defaults to True.

    Controls (Interactive Mode):
        - Space                 : [ > ] / [ I I ]       (Play / Pause, or replay from frame 0 when finished)
        - Left / Right arrows   : < / >                 (Pause and step backward / forward one frame)
        - B                     : I<                    (Pause and jump back to the first frame)
        - 1 / 2 / 3             : Toggle Green / Yellow / Red bonds on or off
        - Q / Esc / Window Close: X                     (Exit cleanly at any time)
    """
    
    # 0: Validation
    if len(coords_list) == 0:
        raise ValueError("coords_list cannot be empty.")

    if energies_list is not None and len(energies_list) != len(coords_list):
        raise ValueError("energies_list must have the same length as coords_list.")

    if labels is None:
        labels = [f"N = {len(c)}" for c in coords_list]

    # 1: Picking initial anchor atom (central atom of the final frame for evolution, atom 0 for growth)
    if not match_indices:
        final_c = coords_list[-1]
        anchor_idx = int(np.argmin(np.linalg.norm(final_c - final_c.mean(axis=0), axis=1)))
    else:
        anchor_idx = 0

    # 2: Aligning frames and computing global plotting bounds
    first_frame = (coords_list[0] - coords_list[0][anchor_idx] if pin_atom else coords_list[0] - coords_list[0].mean(axis=0)    )
    aligned = [first_frame]

    for nxt in coords_list[1:]:
        aligned_nxt, anchor_idx = match_and_align(
            aligned[-1],
            nxt,
            prev_anchor=anchor_idx,
            match_indices=match_indices,
            pin_atom=pin_atom,
        )
        aligned.append(aligned_nxt)

    n_frames = len(aligned)
    trajectory_bounds = compute_trajectory_bounds(aligned)

    # 3: Initialising PyVista and plotting state
    vtk.vtkObject.GlobalWarningDisplayOff()
    shared_plotter = pv.Plotter()
    real_show = shared_plotter.show

    bond_colors = ('light_green', 'gold', 'orange_red')
    is_op = potential_str in ('OP', 'raw_OP')
    # Key mapping: 1 -> Green (well index 1), 2 -> Yellow (well index 2), 3 -> Red (well index 0)
    stoplight_order = (0, 1, 2) if is_op else (0,)

    state = {
        "idx": 0,
        "paused": False,
        "finished": False,
        "needs_redraw": True,
        "hud_dirty": False,
        "closed": False,
        "visible_bonds": [True, True, True],
    }

    # 4: Defining plotter-helper and user-control functions
    def is_alive() -> bool:
        return (
            not state["closed"]
            and not getattr(shared_plotter, "_closed", False)
            and getattr(shared_plotter, "render_window", None) is not None
        )

    def clear_3d_actors():
        """
        Removes all 3D actors from the plotter renderer while preserving 2D HUD overlays.

        """
        if not is_alive():
            return
        for actor in list(shared_plotter.renderer.GetActors()):
            shared_plotter.remove_actor(actor, render=False)

    def update_hud():
        """
        Updates the top-left frame label, stoplight bond indicators, top-right playback status indicator, and bottom controls legend on the HUD.

        """
        if not is_alive():
            return
        label = labels[state["idx"]]
        if state["finished"] and state["paused"]:
            state_icon = " >I "
        elif state["paused"]:
            state_icon = " I I "
        else:
            state_icon = " > "

        shared_plotter.add_text(
            label,
            position="upper_left",
            name="hud_title",
            font_size=13,
        )
        shared_plotter.add_text(
            f"[{state_icon}]",
            position="upper_right",
            name="hud_status",
            font_size=13,
        )

        toggle_hint = "Show Bonds [1/2/3]" if is_op else "Show Bonds [1]"
        shared_plotter.add_text(
            f"I< [B]    < [Left]    I I / > [Space]    > [Right]    >I [E]    X [Q/Esc]    {toggle_hint}",
            position="lower_left",
            name="hud_controls",
            font_size=10,
            color="gray",
        )

        win_h = shared_plotter.window_size[1]
        bonds_offset = 0
        if energies_list is not None:
            shared_plotter.add_text(
                f"E = {energies_list[state['idx']]:.4f}",
                position=(6, win_h - 80),
                viewport=False,
                name="hud_energy",
                font_size=15,
                color="black",
            )
            bonds_offset = 35
        
        shared_plotter.add_text(
            "Bonds",
            position=(14, win_h - 84 - bonds_offset),
            viewport=False,
            name="hud_bonds_header",
            font_size=11,
            color="black",
        )

        for slot, bond_idx in enumerate(stoplight_order):
            enabled = state["visible_bonds"][bond_idx]
            slot_y_px = win_h - 110 - bonds_offset - slot * 24
            shared_plotter.add_text(
                "—",
                position=(14, slot_y_px),
                viewport=False,
                name=f"hud_stoplight_{slot}",
                font_size=13,
                color=bond_colors[bond_idx],
            )
            shared_plotter.add_text(
                "On" if enabled else "Off",
                position=(50, slot_y_px + 2),
                viewport=False,
                name=f"hud_stoplight_state_{slot}",
                font_size=10,
                color="black",
            )

    def toggle_bond(bond_idx: int):
        """
        Toggles visibility for a specific bond potential well and triggers a frame redraw.
        """
        if not is_op and bond_idx != 0:
            return
        state["visible_bonds"][bond_idx] = not state["visible_bonds"][bond_idx]
        state["needs_redraw"] = True

    def toggle_pause():
        """
        Toggles playback between playing and paused, or restarts from frame 0 if finished.

        """
        if state["finished"] and state["idx"] == n_frames - 1:
            # Restart from the beginning if user presses Space after finishing
            state["idx"] = 0
            state["finished"] = False
            state["paused"] = False
            state["needs_redraw"] = True
        else:
            state["paused"] = not state["paused"]
            state["finished"] = False
            state["hud_dirty"] = True

    def step_prev():
        """
        Pauses playback and steps backward by one frame if not already at frame 0.

        """
        state["paused"] = True
        state["finished"] = False
        if state["idx"] > 0:
            state["idx"] -= 1
            state["needs_redraw"] = True
        else:
            state["hud_dirty"] = True

    def step_next():
        """
        Pauses playback and advances forward by one frame if not already at the final frame.

        """
        state["paused"] = True
        if state["idx"] < n_frames - 1:
            state["idx"] += 1
            state["needs_redraw"] = True
        else:
            state["finished"] = True
            state["hud_dirty"] = True

    def reset_first():
        """
        Resets the animation to frame 0 in a paused state.

        """
        state["idx"] = 0
        state["paused"] = True
        state["finished"] = False
        state["needs_redraw"] = True

    def jump_last():
        """
        Jumps the animation to the final frame in a paused, finished state.

        """
        state["idx"] = n_frames - 1
        state["paused"] = True
        state["finished"] = True
        state["needs_redraw"] = True

    # 5: Main animation
    with patch("pyvista.Plotter", return_value=shared_plotter), patch.object(shared_plotter, "show"):
        # 5.1: Saving animation as GIF
        if gif_path:
            shared_plotter.open_gif(gif_path, fps=max(1, int(round(1.0 / frame_delay))))
            for idx, coords in enumerate(aligned):
                state["idx"] = idx
                with patch.object(shared_plotter, "render"):
                    clear_3d_actors()
                    shared_plotter.add_text(
                        labels[idx],
                        position="upper_left",
                        name="hud_title",
                        font_size=13,
                    )
                    if energies_list is not None:
                        win_h = shared_plotter.window_size[1]
                        shared_plotter.add_text(
                            f"E = {energies_list[idx]:.4f}",
                            position=(6, win_h - 80),
                            viewport=False,
                            name="hud_energy",
                            font_size=15,
                            color="black",
                        )
                    plot_cluster(coords, bond_color=bond_colors, potential_str=potential_str, potential_params=potential_params, visible_bonds=tuple(state["visible_bonds"]))
                    if idx == 0:
                        shared_plotter.reset_camera(bounds=trajectory_bounds)
                    shared_plotter.renderer.ResetCameraClippingRange()
                shared_plotter.write_frame()
        
        # 5.2: Showing animation in interactive window
        else:
            # 5.2.1: Pre-rendering frame 0 before opening the window, and adding key-events
            with patch.object(shared_plotter, "render"):
                update_hud()
                plot_cluster(
                    aligned[0],
                    bond_color=bond_colors,
                    potential_str=potential_str,
                    potential_params=potential_params,
                    visible_bonds=tuple(state["visible_bonds"]),
                )
                shared_plotter.reset_camera(bounds=trajectory_bounds)
                shared_plotter.renderer.ResetCameraClippingRange()
            state["needs_redraw"] = False

            last_win_size = [tuple(shared_plotter.window_size)]
            elapsed = [0.0]
            step_ms = 20
            step_sec = step_ms / 1000.0
            camera_finetuned = [False]
            timer_id = [None]

            def close_window():
                if state["closed"]:
                    return
                state["closed"] = True
                if getattr(shared_plotter, "iren", None) is not None:
                    iren = shared_plotter.iren.interactor
                    if timer_id[0] is not None:
                        iren.DestroyTimer(timer_id[0])
                        timer_id[0] = None
                    iren.TerminateApp()

            def on_window_resize(_caller, _event):
                if not is_alive():
                    return
                cur_size = tuple(shared_plotter.window_size)
                if cur_size != last_win_size[0]:
                    last_win_size[0] = cur_size
                    update_hud()

            def on_timer(_caller, _event):
                if not is_alive():
                    return

                # Re-applying trajectory bounds once the OS window has its final viewport size (finetuning)
                if not camera_finetuned[0]:
                    camera_finetuned[0] = True
                    last_win_size[0] = tuple(shared_plotter.window_size)
                    update_hud()
                    shared_plotter.reset_camera(bounds=trajectory_bounds)
                    shared_plotter.renderer.ResetCameraClippingRange()
                    shared_plotter.render()
                    return

                cur_size = tuple(shared_plotter.window_size)
                if cur_size != last_win_size[0]:
                    last_win_size[0] = cur_size
                    update_hud()
                    shared_plotter.render()

                if state["needs_redraw"]:
                    with patch.object(shared_plotter, "render"):
                        clear_3d_actors()
                        update_hud()
                        plot_cluster(
                            aligned[state["idx"]],
                            bond_color=bond_colors,
                            potential_str=potential_str,
                            potential_params=potential_params,
                            visible_bonds=tuple(state["visible_bonds"]),
                        )
                        shared_plotter.renderer.ResetCameraClippingRange()
                    shared_plotter.render()
                    state["needs_redraw"] = False
                    state["hud_dirty"] = False
                    elapsed[0] = 0.0
                    return

                if state["hud_dirty"]:
                    update_hud()
                    shared_plotter.render()
                    state["hud_dirty"] = False
                    return

                if not state["paused"]:
                    elapsed[0] += step_sec
                    if elapsed[0] >= frame_delay:
                        elapsed[0] = 0.0
                        if state["idx"] < n_frames - 1:
                            state["idx"] += 1
                            state["needs_redraw"] = True
                        else:
                            state["paused"] = True
                            state["finished"] = True
                            update_hud()
                            shared_plotter.render()

            if getattr(shared_plotter, "iren", None) is not None:
                iren = shared_plotter.iren.interactor
                iren.RemoveObservers("ExitEvent")
                iren.Initialize()
                timer_id[0] = iren.CreateRepeatingTimer(step_ms)
                iren.AddObserver("TimerEvent", on_timer)
                iren.AddObserver("ExitEvent", lambda *_: close_window())
                if hasattr(shared_plotter.iren, "_key_press_event_callbacks"):
                    shared_plotter.iren._key_press_event_callbacks.pop("q", None)
                    shared_plotter.iren._key_press_event_callbacks.pop("e", None)
                    shared_plotter.iren._key_press_event_callbacks.pop("Escape", None)

                style = iren.GetInteractorStyle()
                if style is not None:
                    style.RemoveObservers("CharEvent")
                    def on_char(obj, event):
                        if iren.GetKeySym() in ("e", "E"):
                            return
                        obj.OnChar()
                    style.AddObserver("CharEvent", on_char)

            shared_plotter.add_key_event("space", toggle_pause)
            shared_plotter.add_key_event("Left", step_prev)
            shared_plotter.add_key_event("Right", step_next)
            shared_plotter.add_key_event("b", reset_first)
            shared_plotter.add_key_event("e", jump_last)
            shared_plotter.add_key_event("1", lambda: toggle_bond(0))
            shared_plotter.add_key_event("2", lambda: toggle_bond(1))
            shared_plotter.add_key_event("3", lambda: toggle_bond(2))
            shared_plotter.add_key_event("q", close_window)
            shared_plotter.add_key_event("Escape", close_window)

            if getattr(shared_plotter, "render_window", None) is not None:
                shared_plotter.render_window.AddObserver("ModifiedEvent", on_window_resize)

            # Blocks cleanly inside VTK's native event loop until [X], Q, or Esc is pressed
            real_show(auto_close=True)

    # 6: Cleaning up and closing the plotter if necessary
    try:
        if not getattr(shared_plotter, "_closed", False):
            shared_plotter.close()
        pv.close_all()
    except Exception:
        pass

# =====================================================================
# 2. SPECIALIZED ANIMATION FUNCTIONS (INPUT: PRE-COMPUTED COORDINATES)
# =====================================================================

def animate_cluster_growth(
    coords_list: list[np.ndarray],
    energies_list: list[float] | None = None,
    frame_delay: float = 0.7,
    gif_path: str | None = None,
    pin_atom: bool = True,
    step: int = 1,
    potential_str: str = 'LJ',
    potential_params: tuple = (1,1)

):
    """
    Animates the growth of an atomic cluster across configurations of increasing
    atom count (matching atoms across frames even when atom indexing changes) in 
    either an interactive PyVista window or by exporting directly to an animated 
    GIF file.

    :param coords_list: list[np.ndarray]
        Ordered sequence of coordinate arrays, each of shape (N_i, 3) with
        non-decreasing atom counts.
    :param frame_delay: float, optional
        Target delay in seconds between consecutive frames during playback (and inverse
        frame rate for GIF export). Defaults to 0.7.
    :param gif_path: str | None, optional
        Destination file path for GIF export. When None, opens an interactive GUI
        window instead. Defaults to None.
    :param pin_atom: bool, optional
        If True, anchors one physical reference atom at the origin (0, 0, 0) across
        all frames. If False, centers each frame's center of mass at (0, 0, 0).
        Defaults to True.
    :param step: int, optional
        Sampling stride between kept cluster sizes (must be >= 1; 1 shows every
        cluster size, k shows every k'th cluster size, always preserving the first 
        and final frames). Defaults to 1.

    """
    all_coords = list(coords_list)
    if len(all_coords) == 0:
        raise ValueError("coords_list cannot be empty.")
    indices = subsample_indices(len(all_coords), step)
    sampled_coords = [all_coords[i] for i in indices]
    sampled_energies = [energies_list[i] for i in indices] if energies_list is not None else None
    labels = [f"N = {len(coords)}" for coords in sampled_coords]

    animate_cluster(
        sampled_coords,
        energies_list=sampled_energies,
        labels=labels,
        frame_delay=frame_delay,
        gif_path=gif_path,
        match_indices=True,
        pin_atom=pin_atom,
        potential_str=potential_str,
        potential_params=potential_params
    )


def animate_cluster_evolution(
    coords_list: list[np.ndarray] | np.ndarray,
    energies_list: list[float] | None = None,
    frame_delay: float = 0.4,
    gif_path: str | None = None,
    pin_atom: bool = True,
    step: int = 1,
    potential_str: str = 'LJ',
    potential_params: tuple = (1,1)
):
    """
    Animates the structural evolution (e.g., intermediate optimisation steps) of a
    fixed-size atomic cluster across coordinate snapshots in either an interactive 
    PyVista window or by exporting directly to an animated GIF file.

    :param coords_list: list[np.ndarray] | np.ndarray
        Ordered sequence of coordinate arrays, each of shape (N, 3), or a single
        3D array of shape (S, N, 3) for S optimization steps and N atoms.
    :param frame_delay: float, optional
        Target delay in seconds between consecutive frames during playback (and inverse
        frame rate for GIF export). Defaults to 0.4.
    :param gif_path: str | None, optional
        Destination file path for GIF export. When None, opens an interactive GUI
        window instead. Defaults to None.
    :param pin_atom: bool, optional
        If True, anchors the central reference atom at the origin (0, 0, 0) across
        all frames. If False, centers each frame's center of mass at (0, 0, 0).
        Defaults to True.
    :param step: int, optional
        Sampling stride between kept (optimisation) steps (must be >= 1; 1 shows every 
        step, k shows every k'th step, always preserving the first and final frames). 
        Defaults to 1.

    """
    all_steps = list(coords_list)
    if len(all_steps) == 0:
        raise ValueError("coords_list cannot be empty.")
    total_steps = len(all_steps)
    indices = subsample_indices(total_steps, step)
    sampled_steps = [all_steps[i] for i in indices]
    sampled_energies = [energies_list[i] for i in indices] if energies_list is not None else None

    n_atoms = len(sampled_steps[0])
    if any(len(s) != n_atoms for s in sampled_steps):
        raise ValueError("All snapshots in coords_list must have the same number of atoms.")
    labels = [f"N = {n_atoms}  (Step {i + 1}/{total_steps})" for i in indices]

    animate_cluster(
        sampled_steps,
        energies_list=sampled_energies,
        labels=labels,
        frame_delay=frame_delay,
        gif_path=gif_path,
        match_indices=False,
        pin_atom=pin_atom,
        potential_str=potential_str,
        potential_params=potential_params
    )


# =====================================================================
# 3. EXAMPLE USAGE
# =====================================================================

if __name__ == "__main__":
    # --- 1. Growth animation ---
    growth_trajectory = []
    potential_trajectory = []
    tapered_oscillating_pair_potential = make_tapered_oscillating_pair_potential(frequency=7.5, phase_shift=0.59)
    for i in range(2, 151):
        final_coords = read_database(i, 'OP', (7.5, 0.59))
        E = cluster_potential(final_coords, potential_func=tapered_oscillating_pair_potential)
        # print(f'Total potential for {i} atoms: {E}')
        growth_trajectory.append(final_coords)
        potential_trajectory.append(E)

    animate_cluster_growth(growth_trajectory, potential_trajectory, frame_delay=0.7, step=1, potential_str='OP', potential_params=(7.5, 0.59), pin_atom=False)


    # --- 2. Evolution animation (intermediate optimization steps) ---
    x_init = np.array([
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 1.0, 1.0],
        [4.0, 1.0, 0.0],
    ])
    final_coords, intermediate_coords = LBFGS(x_init, keep_steps=True, print_convergence=False)
    LJ_potential = make_lennard_jones_potential()
    potential_evolution = []
    for i in intermediate_coords:
        E = cluster_potential(i, potential_func=LJ_potential)
        potential_evolution.append(E)

    animate_cluster_evolution(intermediate_coords, energies_list=potential_evolution, frame_delay=0.4, step=1)

