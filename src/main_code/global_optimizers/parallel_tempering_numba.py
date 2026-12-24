import os
os.environ.setdefault("NUMBA_NUM_THREADS", "32")


import time
from src.benchmarking.benchmarking_global_optimizers import BenchmarkRun
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, objmode, prange
from src.main_code.potentials_calculations import (
    lennard_jones_potential,
    cluster_potential,
    lennard_jones_derivative,
    lennard_jones_potential_njit,
    lennard_jones_derivative_njit,
    single_atom_potential_njit,
    cluster_potential_njit,
    make_tapered_oscillating_pair_potential,
    make_tapered_oscillating_pair_potential_njit,
    make_tapered_oscillating_pair_derivative_njit,
)
from src.main_code.monte_carlo_sweep import mc_sweep, mc_sweep_njit
from src.main_code.local_optimizers.fire import FIRE
from src.main_code.local_optimizers.bfgs import LBFGS, lbfgs_njit
from src.main_code.visuals.visualization import plot_cluster
from data.data_handling import highscores, read_LJwales_data


@njit
def _seed_numba(seed):
    np.random.seed(seed)


@njit
def _check_interrupt():  # Lets you exit njit run with ctrl c
    with objmode():
        pass  # Entering objmode acquires the GIL and triggers any pending KeyboardInterrupt


@njit
def attempt_temp_swaps_njit(
    M,
    replica_at,
    betas,
    energies,
    attempt_count,
    track_diagnostics,
    swap_attempts,
    swap_accepts,
):
    """
    Attempts to swap configurations between adjacent temperatures using the parallel tempering Metropolis criterion.
    Modifies replica_at in place and optionally records per-interval swap statistics.
    """
    start = attempt_count % 2
    for t in range(start, M - 1, 2):
        r_i, r_j = replica_at[t], replica_at[t + 1]
        if track_diagnostics:
            swap_attempts[t] += 1
        delta = (betas[t] - betas[t + 1]) * (energies[r_i] - energies[r_j])
        if delta >= 0.0 or np.random.rand() < np.exp(delta):
            replica_at[t], replica_at[t + 1] = r_j, r_i
            if track_diagnostics:
                swap_accepts[t] += 1


@njit
def update_temp_ladder_njit(
    energies: np.ndarray,
    replica_at: np.ndarray,
    temps: np.ndarray,
    betas: np.ndarray,
    T_min: float,
    T_max: float,
    step_size: float,
):
    """
    Updates interior temperatures directly following Vousden, Farr, & Mandel (2016),
    MNRAS 455, 1919-1937 (Eqs. 11-13):
        S_t = ln(T_{t+1} - T_t)
        S_t <- S_t + step_size * (A_t - A_{t+1}),   t = 0, ..., M - 3
        T_{t+1} = T_t + exp(S_t)
    Updates temps and betas in place. Returns True if update succeeded.
    """
    M = betas.shape[0]
    if M <= 2:
        return True
    n_intervals = M - 1

    # 1. Adjacent swap acceptance probabilities A_t for t = 0, ..., M - 2
    accept_probs = np.empty(n_intervals, dtype=np.float64)
    for t in range(n_intervals):
        e_low = energies[replica_at[t]]
        e_high = energies[replica_at[t + 1]]
        log_ratio = (betas[t] - betas[t + 1]) * (e_low - e_high)
        accept_probs[t] = 1.0 if log_ratio >= 0.0 else np.exp(log_ratio)

    # 2. Update log-spacings S_t = ln(T_{t+1} - T_t) and reconstruct interior temperatures
    new_temps = np.empty(M, dtype=np.float64)
    new_temps[0] = T_min
    for t in range(M - 2):
        s_t = np.log(temps[t + 1] - temps[t])
        s_t_next = s_t + step_size * (accept_probs[t] - accept_probs[t + 1])
        new_temps[t + 1] = new_temps[t] + np.exp(s_t_next)
    new_temps[M - 1] = T_max

    # Finite-T_max guard (Vousden et al. use T_max = inf, where overshoot cannot occur)
    if new_temps[M - 2] >= T_max:
        return False

    # 3. Write updated temperatures and inverse temperatures in place
    for j in range(M):
        temps[j] = new_temps[j]
        betas[j] = 1.0 / new_temps[j]
    return True


@njit
def update_temp_ladder_feedback_njit(
    n_up: np.ndarray,
    n_down: np.ndarray,
    temps: np.ndarray,
    betas: np.ndarray,
    T_min: float,
    T_max: float,
    damping: float = 0.5,
):
    """
    Updates interior temperatures on a fixed [T_min, T_max] interval via
    Katzgraber-Trebst-Huse-Troyer (2006) feedback optimization to maximize
    round-trip replica flux across phase transitions.
    Updates temps and betas in place. Returns True if update succeeded, False if data was insufficient.
    adapteed from: (https://doi.org/10.48550/arXiv.cond-mat/0602085)
    """
    M = temps.shape[0]
    n_intervals = M - 1

    # Calculate f as in equation 3 of the paper
    f = np.empty(M, dtype=np.float64)
    f[0] = 1.0
    f[M - 1] = 0.0
    total_labeled = 0.0
    for j in range(1, M - 1):
        tot = n_up[j] + n_down[j]
        if tot == 0.0:
            return False
        total_labeled += tot
        f[j] = n_up[j] / tot

    if total_labeled < float(M):
        return False

    # Added enforcing monotonic non-increasing f[0] >= f[1] >= ... >= f[M-1], since the noise in the approxmation might break this. This is not needed in the papers theoretical approach.
    blocks_val = np.empty(M, dtype=np.float64)
    blocks_len = np.empty(M, dtype=np.int64)
    n_blocks = 0
    for j in range(M):
        blocks_val[n_blocks] = f[j]
        blocks_len[n_blocks] = 1
        n_blocks += 1
        while n_blocks > 1 and blocks_val[n_blocks - 2] < blocks_val[n_blocks - 1]:
            w1 = float(blocks_len[n_blocks - 2])
            w2 = float(blocks_len[n_blocks - 1])
            blocks_val[n_blocks - 2] = (w1 * blocks_val[n_blocks - 2] + w2 * blocks_val[n_blocks - 1]) / (w1 + w2)
            blocks_len[n_blocks - 2] += blocks_len[n_blocks - 1]
            n_blocks -= 1

    idx = 0
    for b in range(n_blocks):
        for _ in range(blocks_len[b]):
            f[idx] = blocks_val[b]
            idx += 1
    f[0] = 1.0
    f[M - 1] = 0.0

    # Eta as in equation 8 and 10. We use the log of the temperatures in stead of temps directly as the spacing is a bit different
    log_temps = np.log(temps)
    eta = np.empty(n_intervals, dtype=np.float64)
    cum_eta = np.empty(M, dtype=np.float64)
    cum_eta[0] = 0.0
    eps_floor = 0.05 / float(n_intervals)
    for t in range(n_intervals):
        d_log_t = log_temps[t + 1] - log_temps[t]
        df = f[t] - f[t + 1]
        if df < eps_floor:
            df = eps_floor
        eta[t] = np.sqrt(df) / d_log_t
        cum_eta[t + 1] = cum_eta[t] + eta[t] * d_log_t

    total_integral = cum_eta[M - 1]
    if total_integral <= 0.0:
        return False

    # Invert cumulative integral to place interior temperatures at equal flux-weight quantiles
    new_temps = np.empty(M, dtype=np.float64)
    new_temps[0] = T_min
    new_temps[M - 1] = T_max

    seg = 0
    for j in range(1, M - 1):
        target_c = total_integral * (float(j) / float(n_intervals))
        while seg < n_intervals - 1 and cum_eta[seg + 1] < target_c:
            seg += 1
        denom = cum_eta[seg + 1] - cum_eta[seg]
        frac = (target_c - cum_eta[seg]) / denom if denom > 0.0 else 0.0
        target_log_t = log_temps[seg] + frac * (log_temps[seg + 1] - log_temps[seg])
        # Damp update in log-T space for stability across epochs
        blended_log_t = (1.0 - damping) * log_temps[j] + damping * target_log_t
        new_temps[j] = np.exp(blended_log_t)

    # Guarantee strict monotonicity and update temps / betas in place
    temps[0] = T_min
    betas[0] = 1.0 / T_min
    for j in range(1, M - 1):
        if new_temps[j] <= temps[j - 1]:
            new_temps[j] = temps[j - 1] * 1.0001
        temps[j] = new_temps[j]
        betas[j] = 1.0 / new_temps[j]
    temps[M - 1] = T_max
    betas[M - 1] = 1.0 / T_max

    return True


@njit
def update_temp_ladder_feedback_exact_njit(
    n_up: np.ndarray,
    n_down: np.ndarray,
    temps: np.ndarray,
    betas: np.ndarray,
    T_min: float,
    T_max: float,
):
    """
    Exact linear-T implementation of Katzgraber, Trebst, Huse, & Troyer (2006),
    J. Stat. Mech. P03018:
      1. f(T_i) = n_up(T_i) / (n_up(T_i) + n_down(T_i)),  f(T_0) = 1, f(T_{M-1}) = 0
      2. eta'(T) = C' * sqrt( (1 / dT) * |df / dT| )
      3. Integral_{T_min}^{T'_k} eta'(T) dT = k / (M - 1)
    Updates temps and betas in place. Returns True if update succeeded.
    """
    M = temps.shape[0]
    n_intervals = M - 1

    # 1. Up-moving replica fraction f(T_j) with boundary conditions f(T_min)=1, f(T_max)=0
    f = np.empty(M, dtype=np.float64)
    f[0] = 1.0
    f[M - 1] = 0.0
    total_labeled = 0.0
    for j in range(1, M - 1):
        tot = n_up[j] + n_down[j]
        if tot == 0.0:
            return False
        total_labeled += tot
        f[j] = n_up[j] / tot

    if total_labeled < float(M):
        return False

    # 2. Estimate eta and sum over domain to estimate the integral
    cum_eta = np.empty(M, dtype=np.float64)
    cum_eta[0] = 0.0
    for t in range(n_intervals):
        d_t = temps[t + 1] - temps[t]
        abs_df = abs(f[t + 1] - f[t])
        if abs_df < 1e-12:
            abs_df = 1e-12
        df_dT = abs_df / d_t
        eta_t = np.sqrt(df_dT / d_t)
        cum_eta[t + 1] = cum_eta[t] + eta_t * d_t

    total_integral = cum_eta[M - 1]
    if total_integral <= 0.0:
        return False

    # 3. Solve integral equation
    new_temps = np.empty(M, dtype=np.float64)
    new_temps[0] = T_min
    new_temps[M - 1] = T_max

    seg = 0
    for j in range(1, M - 1):
        target_c = total_integral * (float(j) / float(n_intervals))
        while seg < n_intervals - 1 and cum_eta[seg + 1] < target_c:
            seg += 1
        denom = cum_eta[seg + 1] - cum_eta[seg]
        frac = (target_c - cum_eta[seg]) / denom if denom > 0.0 else 0.0
        new_temps[j] = temps[seg] + frac * (temps[seg + 1] - temps[seg])

    # Write updated temperatures and inverse temperatures in place
    temps[0] = T_min
    betas[0] = 1.0 / T_min
    for j in range(1, M - 1):
        if new_temps[j] <= temps[j - 1]:
            new_temps[j] = temps[j - 1] + 1e-12
        temps[j] = new_temps[j]
        betas[j] = 1.0 / new_temps[j]
    temps[M - 1] = T_max
    betas[M - 1] = 1.0 / T_max
    return True


@njit(parallel=True)
def _pt_chunk_njit(
    chunk_start,
    chunk_end,
    coords_lst,
    energies_lst,
    best_coords_out,
    M,
    temps_arr,
    betas,
    replica_at,
    deltas_arr,
    log_deltas,
    d_min,
    d_max,
    R_c,
    swap_every,
    target_accept_rate,
    gamma_scale,
    gamma_offset,
    gamma_decay,
    quench_every,
    quench_lowest_n,
    adapt_cutoff,
    has_adapt_cutoff,
    attempt_count,
    best_energy,
    successes,
    slot_accepted,
    sweep_low_en,
    sweep_low_step,
    sweep_low_coords,
    extreme_state,
    fb_n_up,
    fb_n_down,
    fb_epoch_len,
    fb_next_update,
    print_diagnostics,
    diag_swap_attempts,
    diag_swap_accepts,
    diag_half_trips,
    diag_mc_accepted,
    diag_mc_moves,
    diag_max_r_stats,
    diag_best_info,
    use_feedback_update,
    feedback_damping,
    use_feedback_update_exact,
    use_equal_accept_update,
    potential_func_njit,
    potential_derivative_njit,
    local_optimisor_njit,
):
    """
    Runs sweeps [chunk_start, chunk_end) in blocks of swap_every.
    All arrays are mutated in place; scalar loop state is returned.
    """
    T_min = temps_arr[0]
    T_max = temps_arr[-1]
    n_atoms = coords_lst.shape[1]
    n_moves = n_atoms
    moves_per_window = float(swap_every * n_moves)
    log_d_min = np.log(d_min)
    log_d_max = np.log(d_max)

    any_feedback = use_feedback_update or use_feedback_update_exact
    track_extremes = print_diagnostics or any_feedback

    for i in range(chunk_start, chunk_end, swap_every):
        block_sweeps = min(swap_every, chunk_end - i)
        end_sweep = i + block_sweeps

        for j in prange(M):
            r = replica_at[j]
            cur_energy = energies_lst[r]
            block_accepted = 0.0
            best_block_en = np.inf
            best_block_step = end_sweep

            for s in range(block_sweeps):
                cur_energy, low_en, low_en_coords, num_accepted = mc_sweep_njit(
                    coords_lst[r],
                    cur_energy,
                    n_atoms,
                    betas[j],
                    n_moves,
                    deltas_arr[j],
                    R_c,
                    potential_func_njit,
                )
                block_accepted += num_accepted
                if low_en < best_block_en:
                    best_block_en = low_en
                    best_block_step = i + s + 1
                    for a in range(n_atoms):
                        sweep_low_coords[j, a, 0] = low_en_coords[a, 0]
                        sweep_low_coords[j, a, 1] = low_en_coords[a, 1]
                        sweep_low_coords[j, a, 2] = low_en_coords[a, 2]

            energies_lst[r] = cur_energy
            slot_accepted[j] += block_accepted
            sweep_low_en[j] = best_block_en
            sweep_low_step[j] = best_block_step
            if print_diagnostics:
                diag_mc_accepted[j] += block_accepted
                diag_mc_moves[j] += block_sweeps * n_moves

        for j in range(M):
            low_en = sweep_low_en[j]
            if low_en < best_energy:
                is_meaningful_improvement = (best_energy - low_en) > 1e-6
                best_energy = low_en
                best_coords_out[:] = sweep_low_coords[j]
                if print_diagnostics and is_meaningful_improvement:
                    diag_best_info[0] = float(sweep_low_step[j])
                    diag_best_info[1] = float(j)
                    diag_best_info[2] = temps_arr[j]
                    diag_best_info[3] = 1.0

        if end_sweep % swap_every == 0:
            for m in range(M):
                cx = 0.0
                cy = 0.0
                cz = 0.0
                for a in range(n_atoms):
                    cx += coords_lst[m, a, 0]
                    cy += coords_lst[m, a, 1]
                    cz += coords_lst[m, a, 2]
                cx /= n_atoms
                cy /= n_atoms
                cz /= n_atoms
                for a in range(n_atoms):
                    coords_lst[m, a, 0] -= cx
                    coords_lst[m, a, 1] -= cy
                    coords_lst[m, a, 2] -= cz

            if print_diagnostics:
                r_hot = replica_at[M - 1]
                max_rad = 0.0
                for a in range(n_atoms):
                    dx = coords_lst[r_hot, a, 0]
                    dy = coords_lst[r_hot, a, 1]
                    dz = coords_lst[r_hot, a, 2]
                    rad = np.sqrt(dx * dx + dy * dy + dz * dz)
                    if rad > max_rad:
                        max_rad = rad
                diag_max_r_stats[0] += max_rad
                diag_max_r_stats[1] += 1.0
                if max_rad > diag_max_r_stats[2]:
                    diag_max_r_stats[2] = max_rad

            attempt_temp_swaps_njit(
                M,
                replica_at,
                betas,
                energies_lst,
                attempt_count,
                print_diagnostics,
                diag_swap_attempts,
                diag_swap_accepts,
            )
            attempt_count += 1

            if track_extremes:
                r_low = replica_at[0]
                if extreme_state[r_low] == 1:
                    if print_diagnostics:
                        diag_half_trips[r_low] += 1
                    extreme_state[r_low] = -1
                elif extreme_state[r_low] == 0:
                    extreme_state[r_low] = -1

                r_high = replica_at[M - 1]
                if extreme_state[r_high] == -1:
                    if print_diagnostics:
                        diag_half_trips[r_high] += 1
                    extreme_state[r_high] = 1
                elif extreme_state[r_high] == 0:
                    extreme_state[r_high] = 1

            if (not has_adapt_cutoff) or (end_sweep <= adapt_cutoff):
                gamma_n = gamma_scale / ((attempt_count + gamma_offset) ** gamma_decay)
                if use_feedback_update_exact:
                    for j in range(M):
                        st = extreme_state[replica_at[j]]
                        if st == -1:
                            fb_n_up[j] += 1.0
                        elif st == 1:
                            fb_n_down[j] += 1.0

                    if end_sweep >= fb_next_update:
                        updated = update_temp_ladder_feedback_exact_njit(
                            fb_n_up, fb_n_down, temps_arr, betas, T_min, T_max
                        )
                        if updated:
                            successes += 1
                            fb_n_up[:] = 0.0
                            fb_n_down[:] = 0.0
                            fb_epoch_len *= 2
                        fb_next_update = end_sweep + fb_epoch_len
                elif use_feedback_update:
                    for j in range(M):
                        st = extreme_state[replica_at[j]]
                        if st == -1:
                            fb_n_up[j] += 1.0
                        elif st == 1:
                            fb_n_down[j] += 1.0

                    if end_sweep >= fb_next_update:
                        updated = update_temp_ladder_feedback_njit(
                            fb_n_up, fb_n_down, temps_arr, betas, T_min, T_max, feedback_damping
                        )
                        if updated:
                            successes += 1
                            fb_n_up[:] = 0.0
                            fb_n_down[:] = 0.0
                            fb_epoch_len = int(fb_epoch_len * 1.5)
                        fb_next_update = end_sweep + fb_epoch_len
                elif use_equal_accept_update:
                    succes = update_temp_ladder_njit(
                        energies_lst, replica_at, temps_arr, betas, T_min, T_max, gamma_n
                    )
                    if succes:
                        successes += 1

                for j in range(M):
                    acc_rate = slot_accepted[j] / moves_per_window
                    ld = log_deltas[j] + gamma_n * (acc_rate - target_accept_rate)
                    if ld < log_d_min:
                        ld = log_d_min
                    elif ld > log_d_max:
                        ld = log_d_max
                    log_deltas[j] = ld
                    deltas_arr[j] = np.exp(ld)

            for j in range(M):
                slot_accepted[j] = 0.0

        if quench_every is not None and (end_sweep // quench_every) > (i // quench_every):
            for j in range(min(quench_lowest_n, M)):
                r = replica_at[j]
                q_coords, q_energy, _, _ = local_optimisor_njit(
                    coords_lst[r].copy(), potential_derivative_njit, potential_func_njit
                )
                if q_energy < best_energy:
                    is_meaningful_improvement = (best_energy - q_energy) > 1e-8
                    best_energy = q_energy
                    best_coords_out[:] = q_coords
                    if print_diagnostics and is_meaningful_improvement:
                        diag_best_info[0] = float(end_sweep)
                        diag_best_info[1] = float(j)
                        diag_best_info[2] = temps_arr[j]
                        diag_best_info[3] = 2.0

    return (
        attempt_count,
        best_energy,
        successes,
        fb_epoch_len,
        fb_next_update,
    )


def parallel_tempering_run(
    start_coords,
    start_energies,
    M,
    temps,
    rho_bounds,
    deltas,
    d_min,
    d_max,
    R_c,
    swap_every,
    target_accept_rate,
    gamma_scale,
    gamma_offset,
    gamma_decay,
    quench_every,
    quench_lowest_n,
    N_sweeps,
    print_progress,
    print_diagnostics,
    adapt_fraction,
    potential_func_njit,
    potential_derivative_njit,
    local_optimisor_njit,
    temp_update_method="feedback_exact",
    feedback_damping=0.5,
    max_runtime_s: float | None = None,
    bench_rec: BenchmarkRun | None = None,
    chunk_sweeps: int = 100,
    target_energy: float | None = None,
):
    """
    Runs a parallel tempering Monte Carlo simulation across M temperature replicas
    to search for the global minimum potential energy.

    :param N_sweeps: int | None,
        Total MC sweeps per replica. May be None if max_runtime_s is provided.
    :param temp_update_method: str,
        Temperature adaptation strategy: "equal_accept" (Vousden/Atchadé Robbins-Monro),
        "feedback" (damped Katzgraber et al.), "feedback_exact" (Katzgraber et al.),
        or "constant" (fixed ladder).
    :param feedback_damping: float,
        Blending factor in (0, 1] used per epoch when temp_update_method="feedback".
    :param max_runtime_s: float | None,
        Maximum wall-clock runtime in seconds (checked between chunks via time.perf_counter()).
        If None, runs until N_sweeps completes.
    :param bench_rec: BenchmarkRun | None,
        Optional benchmark recorder updated after each chunk and after the final quench.
    :param chunk_sweeps: int,
        Target number of sweeps per compiled chunk (rounded down to a multiple of swap_every).
    :param target_energy: float | None,
        Optional known ground-state energy. If provided, stops early once
        ``best_energy <= target_energy + target_tol`` (checked between chunks).
    :returns tuple[float, np.ndarray],
        (best_energy, best_coords) found during the run.
    """
    # Validate M
    if isinstance(M, (bool, np.bool_)) or not isinstance(M, (int, np.integer)):
        raise TypeError("M must be an integer")
    if M < 2:
        raise ValueError("M must be a positive integer and greater than 1")

    # Validate R_c
    if isinstance(R_c, (bool, np.bool_)) or not isinstance(R_c, (int, float, np.integer, np.floating)):
        raise TypeError("R_c must be a numeric value")
    if not np.isfinite(R_c) or R_c <= 0:
        raise ValueError("R_c must be finite and positive")

    # Validate d_min and d_max
    if isinstance(d_min, (bool, np.bool_)) or not isinstance(d_min, (int, float, np.integer, np.floating)):
        raise TypeError("d_min must be a numeric value")
    if not np.isfinite(d_min) or d_min <= 0:
        raise ValueError("d_min must be finite and positive")

    if isinstance(d_max, (bool, np.bool_)) or not isinstance(d_max, (int, float, np.integer, np.floating)):
        raise TypeError("d_max must be a numeric value")
    if not np.isfinite(d_max) or d_max < d_min:
        raise ValueError("d_max must be finite and greater than or equal to d_min")

    # Validate swap_every
    if isinstance(swap_every, (bool, np.bool_)) or not isinstance(swap_every, (int, np.integer)):
        raise TypeError("swap_every must be an integer")
    if swap_every <= 0:
        raise ValueError("swap_every must be a positive integer")

    # Validate target_accept_rate
    if isinstance(target_accept_rate, (bool, np.bool_)) or not isinstance(target_accept_rate, (int, float, np.integer, np.floating)):
        raise TypeError("target_accept_rate must be a numeric value")
    if not np.isfinite(target_accept_rate) or not (0.0 < target_accept_rate < 1.0):
        raise ValueError("target_accept_rate must be strictly between 0 and 1")

    # Validate Robbins-Monro parameters
    if isinstance(gamma_scale, (bool, np.bool_)) or not isinstance(gamma_scale, (int, float, np.integer, np.floating)):
        raise TypeError("gamma_scale must be a numeric value")
    if not np.isfinite(gamma_scale) or gamma_scale <= 0:
        raise ValueError("gamma_scale must be finite and positive")

    if isinstance(gamma_offset, (bool, np.bool_)) or not isinstance(gamma_offset, (int, float, np.integer, np.floating)):
        raise TypeError("gamma_offset must be a numeric value")
    if not np.isfinite(gamma_offset) or gamma_offset < 0:
        raise ValueError("gamma_offset must be finite and non-negative")

    if isinstance(gamma_decay, (bool, np.bool_)) or not isinstance(gamma_decay, (int, float, np.integer, np.floating)):
        raise TypeError("gamma_decay must be a numeric value")
    if not np.isfinite(gamma_decay) or not (0.5 < gamma_decay <= 1.0):
        raise ValueError("gamma_decay must be in the interval (0.5, 1.0]")

    # Validate quench_every and quench_lowest_n
    if quench_every is not None:
        if isinstance(quench_every, (bool, np.bool_)) or not isinstance(quench_every, (int, np.integer)):
            raise TypeError("quench_every must be an integer or None")
        if quench_every <= 0:
            raise ValueError("quench_every must be a positive integer")

    if isinstance(quench_lowest_n, (bool, np.bool_)) or not isinstance(quench_lowest_n, (int, np.integer)):
        raise TypeError("quench_lowest_n must be an integer")
    if quench_lowest_n < 0:
        raise ValueError("quench_lowest_n must be non-negative")

    # Validate N_sweeps, max_runtime_s, and chunk_sweeps
    if N_sweeps is not None:
        if isinstance(N_sweeps, (bool, np.bool_)) or not isinstance(N_sweeps, (int, np.integer)):
            raise TypeError("N_sweeps must be an integer or None")
        if N_sweeps <= 0:
            raise ValueError("N_sweeps must be a positive integer")

    if max_runtime_s is not None:
        if isinstance(max_runtime_s, (bool, np.bool_)) or not isinstance(max_runtime_s, (int, float, np.integer, np.floating)):
            raise TypeError("max_runtime_s must be a numeric value or None")
        if not np.isfinite(max_runtime_s) or max_runtime_s <= 0:
            raise ValueError("max_runtime_s must be finite and positive")

    if N_sweeps is None and max_runtime_s is None:
        raise ValueError("At least one of N_sweeps or max_runtime_s must be provided")

    if isinstance(chunk_sweeps, (bool, np.bool_)) or not isinstance(chunk_sweeps, (int, np.integer)):
        raise TypeError("chunk_sweeps must be an integer")
    if chunk_sweeps <= 0:
        raise ValueError("chunk_sweeps must be a positive integer")

    # Validate boolean flags
    if not isinstance(print_progress, (bool, np.bool_)):
        raise TypeError("print_progress must be a boolean")
    if not isinstance(print_diagnostics, (bool, np.bool_)):
        raise TypeError("print_diagnostics must be a boolean")

    # Validate adapt_fraction
    if isinstance(adapt_fraction, (bool, np.bool_)) or not isinstance(adapt_fraction, (int, float, np.integer, np.floating)):
        raise TypeError("adapt_fraction must be a numeric value")
    if not np.isfinite(adapt_fraction) or not (0.0 <= adapt_fraction <= 1.0):
        raise ValueError("adapt_fraction must be between 0.0 and 1.0 inclusive")

    # Validate temp_update_method and feedback_damping
    if temp_update_method not in ("equal_accept", "feedback", "feedback_exact", "constant"):
        raise ValueError("temp_update_method must be 'equal_accept', 'feedback', 'feedback_exact', or 'constant'")
    use_feedback_update = (temp_update_method == "feedback")
    use_equal_accept_update = (temp_update_method == "equal_accept")
    use_feedback_update_exact = (temp_update_method == "feedback_exact")

    if isinstance(feedback_damping, (bool, np.bool_)) or not isinstance(feedback_damping, (int, float, np.integer, np.floating)):
        raise TypeError("feedback_damping must be a numeric value")
    if not np.isfinite(feedback_damping) or not (0.0 < feedback_damping <= 1.0):
        raise ValueError("feedback_damping must be in the interval (0.0, 1.0]")

    # Validate rho_bounds (retained for call-site compatibility)
    if not isinstance(rho_bounds, (tuple, list)) or len(rho_bounds) != 2:
        raise TypeError("rho_bounds must be a tuple or list of length 2")
    rho_min, rho_max = rho_bounds
    if isinstance(rho_min, (bool, np.bool_)) or not isinstance(rho_min, (int, float, np.integer, np.floating)):
        raise TypeError("rho_bounds elements must be numeric values")
    if isinstance(rho_max, (bool, np.bool_)) or not isinstance(rho_max, (int, float, np.integer, np.floating)):
        raise TypeError("rho_bounds elements must be numeric values")
    if not (np.isfinite(rho_min) and np.isfinite(rho_max)) or rho_min >= rho_max:
        raise ValueError("rho_bounds must satisfy -inf < rho_min < rho_max < inf")

    # Validate callables
    if not callable(potential_func_njit):
        raise TypeError("potential_func_njit must be callable")
    if not callable(potential_derivative_njit):
        raise TypeError("potential_derivative_njit must be callable")
    if not callable(local_optimisor_njit):
        raise TypeError("local_optimisor_njit must be callable")

    # Validate temps
    temps_arr = np.asarray(temps)
    if temps_arr.dtype == bool or not np.issubdtype(temps_arr.dtype, np.number):
        raise TypeError("temps must contain numeric values")
    temps_arr = temps_arr.astype(float, copy=True)
    if temps_arr.ndim != 1 or temps_arr.shape[0] != M:
        raise ValueError("temps must be a 1D array with shape (M)")
    if not np.all(np.isfinite(temps_arr)) or np.any(temps_arr <= 0):
        raise ValueError("temps must contain only finite, positive values")
    if np.any(np.diff(temps_arr) <= 0):
        raise ValueError("temps must be ordered from lowest to highest temperature")

    # Validate deltas
    deltas_arr = np.asarray(deltas)
    if deltas_arr.dtype == bool or not np.issubdtype(deltas_arr.dtype, np.number):
        raise TypeError("deltas must contain numeric values")
    deltas_arr = deltas_arr.astype(float, copy=True)
    if deltas_arr.ndim != 1 or deltas_arr.shape[0] != M:
        raise ValueError("deltas must be a 1D array with shape (M)")
    if not np.all(np.isfinite(deltas_arr)) or np.any(deltas_arr <= 0):
        raise ValueError("deltas must contain only finite, positive values")

    # Validate start_coords and protect original input
    coords_lst = np.array(start_coords)
    if coords_lst.dtype == bool or not np.issubdtype(coords_lst.dtype, np.number):
        raise TypeError("start_coords must contain numeric values")
    coords_lst = coords_lst.astype(float, copy=True)
    if coords_lst.ndim != 3 or coords_lst.shape[0] != M or coords_lst.shape[2] != 3:
        raise ValueError("start_coords must have shape (M, N, 3)")
    if coords_lst.shape[1] == 0:
        raise ValueError("At least one particle is required")
    if not np.all(np.isfinite(coords_lst)):
        raise ValueError("start_coords must contain only finite values")

    # Validate start_energies and protect original input
    energies_lst = np.array(start_energies)
    if energies_lst.dtype == bool or not np.issubdtype(energies_lst.dtype, np.number):
        raise TypeError("start_energies must contain numeric values")
    energies_lst = energies_lst.astype(float, copy=True)
    if energies_lst.ndim != 1 or energies_lst.shape[0] != M:
        raise ValueError("start_energies must be a 1D array with shape (M,)")
    if not np.all(np.isfinite(energies_lst)):
        raise ValueError("start_energies must contain only finite values")

    #Validate target energy
    if target_energy is not None:
        if isinstance(target_energy, (bool, np.bool_)) or not isinstance(target_energy, (int, float, np.integer, np.floating)):
            raise TypeError("target_energy must be a numeric value or None")
        if not np.isfinite(target_energy):
            raise ValueError("target_energy must be finite")

    M_int = int(M)
    swap_every_int = int(swap_every)
    chunk_sweeps_aligned = max(swap_every_int, (int(chunk_sweeps) // swap_every_int) * swap_every_int)

    best_coords_out = np.empty_like(coords_lst[0])

    # Pre-allocate diagnostic buffers
    diag_swap_attempts = np.zeros(max(1, M_int - 1), dtype=np.int64)
    diag_swap_accepts = np.zeros(max(1, M_int - 1), dtype=np.int64)
    diag_half_trips = np.zeros(M_int, dtype=np.int64)
    diag_mc_accepted = np.zeros(M_int, dtype=np.float64)
    diag_mc_moves = np.zeros(M_int, dtype=np.float64)
    diag_max_r_stats = np.zeros(3, dtype=np.float64)
    diag_best_info = np.zeros(4, dtype=np.float64)

    # Persistent simulation state mutated across chunks
    replica_at = np.arange(M_int, dtype=np.int64)
    betas = 1.0 / temps_arr
    log_deltas = np.log(deltas_arr)
    slot_accepted = np.zeros(M_int, dtype=np.float64)
    sweep_low_en = np.empty(M_int, dtype=np.float64)
    sweep_low_step = np.empty(M_int, dtype=np.int64)
    sweep_low_coords = np.empty_like(coords_lst)

    any_feedback = bool(use_feedback_update or use_feedback_update_exact)
    track_extremes = bool(print_diagnostics or any_feedback)
    extreme_state = np.zeros(M_int, dtype=np.int64)
    fb_n_up = np.zeros(M_int, dtype=np.float64)
    fb_n_down = np.zeros(M_int, dtype=np.float64)

    if N_sweeps is not None:
        has_adapt_cutoff = True
        adapt_cutoff = int(adapt_fraction * int(N_sweeps))
        fb_epoch_len = max(swap_every_int * 200, adapt_cutoff // 32)
    else:
        has_adapt_cutoff = (adapt_fraction == 0.0)
        adapt_cutoff = 0
        fb_epoch_len = swap_every_int * 200
    fb_next_update = fb_epoch_len

    best_idx = int(np.argmin(energies_lst))
    best_energy = float(energies_lst[best_idx])
    best_coords_out[:] = coords_lst[best_idx]

    if track_extremes:
        extreme_state[replica_at[0]] = -1
        extreme_state[replica_at[M_int - 1]] = 1

    if print_diagnostics:
        diag_best_info[0] = 0.0
        diag_best_info[1] = float(best_idx)
        diag_best_info[2] = temps_arr[best_idx]
        diag_best_info[3] = 0.0

    # Wall-clock timer using monotonic perf_counter (matches GA wall-clock semantics)
    t0 = time.perf_counter()
    if max_runtime_s is not None:
        def time_within_limit():
            return (time.perf_counter() - t0) < max_runtime_s
    else:
        def time_within_limit():
            return True

    attempt_count = 0
    successes = 0
    sweeps_done = 0
    quench_arg = None if quench_every is None else int(quench_every)

    try:
        while (N_sweeps is None or sweeps_done < int(N_sweeps)) and time_within_limit():
            step_chunk = (
                chunk_sweeps_aligned
                if N_sweeps is None
                else min(chunk_sweeps_aligned, int(N_sweeps) - sweeps_done)
            )
            chunk_end = sweeps_done + step_chunk

            (
                attempt_count,
                best_energy,
                successes,
                fb_epoch_len,
                fb_next_update,
            ) = _pt_chunk_njit(
                sweeps_done,
                chunk_end,
                coords_lst,
                energies_lst,
                best_coords_out,
                M_int,
                temps_arr,
                betas,
                replica_at,
                deltas_arr,
                log_deltas,
                float(d_min),
                float(d_max),
                float(R_c),
                swap_every_int,
                float(target_accept_rate),
                float(gamma_scale),
                float(gamma_offset),
                float(gamma_decay),
                quench_arg,
                int(quench_lowest_n),
                adapt_cutoff,
                has_adapt_cutoff,
                attempt_count,
                best_energy,
                successes,
                slot_accepted,
                sweep_low_en,
                sweep_low_step,
                sweep_low_coords,
                extreme_state,
                fb_n_up,
                fb_n_down,
                fb_epoch_len,
                fb_next_update,
                bool(print_diagnostics),
                diag_swap_attempts,
                diag_swap_accepts,
                diag_half_trips,
                diag_mc_accepted,
                diag_mc_moves,
                diag_max_r_stats,
                diag_best_info,
                bool(use_feedback_update),
                float(feedback_damping),
                bool(use_feedback_update_exact),
                bool(use_equal_accept_update),
                potential_func_njit,
                potential_derivative_njit,
                local_optimisor_njit,
            )
            sweeps_done = chunk_end

            if bench_rec is not None:
                bench_rec.track_record(sweeps_done, best_energy, best_coords_out.copy())

            if target_energy is not None and (best_energy - target_energy) <= 1e-5:
                if print_progress:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"Target energy reached ({best_energy:.6f} <= {target_energy + "1e-6."}) "
                        f"at sweep {sweeps_done} ({elapsed:.1f}s)."
                    )
                break

            if print_progress:
                elapsed = time.perf_counter() - t0
                if N_sweeps is not None:
                    pct = int(round(100.0 * sweeps_done / int(N_sweeps)))
                    print(
                        f"Progress: {pct}% | Sweep: {sweeps_done}/{N_sweeps} | "
                        f"Time: {elapsed:.1f}s | Best: {best_energy:.6f}"
                    )
                else:
                    print(
                        f"Elapsed: {elapsed:.1f}s/{max_runtime_s}s | Sweep: {sweeps_done} | "
                        f"Best: {best_energy:.6f}"
                    )
    except KeyboardInterrupt:
        print("\nInterrupted! Running final quench on best coordinates found so far.")

    print("number of succesfull temp updates:", successes)

    # Single final quench for normal completion, timeout, and Ctrl+C
    final_coords, final_energy, _, _ = local_optimisor_njit(
        best_coords_out.copy(), potential_derivative_njit, potential_func_njit
    )
    if final_energy < best_energy:
        is_meaningful_improvement = (best_energy - final_energy) > 1e-8
        best_energy = float(final_energy)
        best_coords_out[:] = final_coords
        if print_diagnostics and is_meaningful_improvement:
            diag_best_info[0] = float(sweeps_done)
            diag_best_info[3] = 3.0

    if bench_rec is not None:
        bench_rec.track_record(sweeps_done, best_energy, best_coords_out.copy())

    best_coords = best_coords_out.copy()

    if print_diagnostics:
        _print_pt_diagnostics(
            temps_arr,
            deltas_arr,
            float(d_min),
            float(d_max),
            float(R_c),
            float(target_accept_rate),
            diag_swap_attempts,
            diag_swap_accepts,
            diag_half_trips,
            diag_mc_accepted,
            diag_mc_moves,
            diag_max_r_stats,
            diag_best_info,
        )

    return float(best_energy), best_coords

def _print_pt_diagnostics(
    temps_arr,
    deltas_arr,
    d_min,
    d_max,
    R_c,
    target_accept_rate,
    diag_swap_attempts,
    diag_swap_accepts,
    diag_half_trips,
    diag_mc_accepted,
    diag_mc_moves,
    diag_max_r_stats,
    diag_best_info,
):
    M = len(temps_arr)
    print("\n================ Parallel Tempering Diagnostics ================")
    print("Final temperatures:", np.round(temps_arr, 5))

    # 1. Adjacent swap acceptance rates (tests M & ladder adaptation)
    if M > 1 and np.any(diag_swap_attempts > 0):
        valid = diag_swap_attempts > 0
        swap_rates = np.zeros(M - 1, dtype=float)
        swap_rates[valid] = diag_swap_accepts[valid] / diag_swap_attempts[valid]
        min_idx = int(np.argmin(swap_rates))
        max_idx = int(np.argmax(swap_rates))
        print(
            f"Adjacent swap acceptance: min={swap_rates[min_idx]:.3f} (at T={temps_arr[min_idx]:.4f}->{temps_arr[min_idx+1]:.4f}), "
            f"mean={np.mean(swap_rates):.3f}, max={swap_rates[max_idx]:.3f} (target ~0.20-0.40)"
        )
        print("Swap rates per interval: ", np.round(swap_rates, 3))

    # 2. Round trips (tests ergodic mixing across T_min <-> T_max)
    round_trips = diag_half_trips // 2
    print(
        f"Replica round trips (T_max <-> T_min): total={int(np.sum(round_trips))}, "
        f"min/replica={int(np.min(round_trips))}, max/replica={int(np.max(round_trips))}"
    )

    # 3. MC step acceptance & step-size bounds (tests deltas, d_min, d_max, Robbins-Monro)
    valid_mc = diag_mc_moves > 0
    mc_rates = np.zeros(M, dtype=float)
    mc_rates[valid_mc] = diag_mc_accepted[valid_mc] / diag_mc_moves[valid_mc]
    n_pinned_min = int(np.sum(np.isclose(deltas_arr, d_min, rtol=1e-3)))
    n_pinned_max = int(np.sum(np.isclose(deltas_arr, d_max, rtol=1e-3)))
    print(
        f"MC acceptance rates: min={np.min(mc_rates):.3f}, mean={np.mean(mc_rates):.3f}, "
        f"max={np.max(mc_rates):.3f} (target={target_accept_rate:.3f})"
    )
    print(
        f"Final step sizes delta: min={np.min(deltas_arr):.5f}, max={np.max(deltas_arr):.5f} "
        f"| pinned at d_min: {n_pinned_min}, pinned at d_max: {n_pinned_max}"
    )

    # 4. Confinement & Melting checks (tests T_min, T_max, R_c)
    if diag_max_r_stats[1] > 0:
        mean_max_r = diag_max_r_stats[0] / diag_max_r_stats[1]
        peak_max_r = diag_max_r_stats[2]
        print(
            f"Outermost atom radius at T_max: mean={mean_max_r:.3f}, peak={peak_max_r:.3f} vs R_c={R_c:.3f} "
            f"({100.0 * mean_max_r / R_c:.1f}% of R_c)"
        )

    # 5. Best energy discovery attribution (tests N_sweeps & quench_lowest_n)
    source_map = {
        0: "initial configuration",
        1: "MC sweep",
        2: "periodic quench",
        3: "final quench",
    }
    src_label = source_map.get(int(diag_best_info[3]), "unknown")
    print(
        f"Best energy found at sweep {int(diag_best_info[0])} | slot {int(diag_best_info[1])} "
        f"(T={diag_best_info[2]:.5f}) | via {src_label}"
    )
    print("================================================================\n")



def make_deltas(temps, d_ref, T_ref):
    return d_ref * np.sqrt(np.asarray(temps) / T_ref)


def random_cluster(N, R_start, min_dist=0.8, max_tries=10000):
    pos = np.empty((N, 3))
    n = 0
    tries = 0
    while n < N:
        p = np.random.uniform(-R_start, R_start, 3)
        if np.linalg.norm(p) <= R_start and (n == 0 or np.all(np.sum((pos[:n] - p) ** 2, axis=1) > min_dist**2)):
            pos[n] = p
            n += 1
        tries += 1
        if tries > max_tries:
            raise RuntimeError("Could not place atoms; increase R_start or lower min_dist")
    return pos


def make_start(N, M, R_c, cluster_pot_func):
    R_start = R_c - 0.5
    start_coords = np.array([random_cluster(N, R_start) for _ in range(M)])
    start_energies = np.array([cluster_pot_func(c) for c in start_coords])
    return start_energies, start_coords


if __name__ == "__main__":

    N = 50                                                  # Number of atoms in the cluster
    M = 32                                                  # Number of replicas, for N around 50 M should be around 20 usually
    R_c = round(1.3 * (N ** (1.0 / 3.0)), 2)                # Confining sphere radius (~1.3 * N^(1/3))
    swap_every = 5                                          # Sweeps between swap attempts between temperatures, should be between 1 and 10 usually
    quench_every = 40 * N                                   # Sweeps between periodic local optimisor quenches
    quench_lowest_n = max(2, int(round(0.35 * M)))          # How many of the lowest temperature slots to quench, 1/3 of M is usually good
    N_sweeps = None                                       # Total MC sweeps per replica (set to None for pure time-bounded runs)
    temps = np.geomspace(0.08, 0.40, M)                     # Initial geometric ladder has been shown to work often
    deltas = make_deltas(temps, 0.08, temps[0])             # Initial max displacements in the MC steps
    d_min = 1e-4                                            # Lower bound on MC step size
    d_max = R_c                                             # Upper bound on MC step size
    adapt_fraction = 1.0                                    # After what fraction of the sweeps do we freeze the temperatures (0 to 1; 1 updates for the whole run)
    temp_update_method = "feedback_exact"                   # "equal_accept", "feedback", "feedback_exact", or "constant"
    feedback_damping = 0.5                                  # Damping factor per feedback epoch in (0, 1], 0.5 is usually fine
    rho_bounds = (-10.0, 10.0)                              # Bounds retained for compatibility
    target_accept_rate = 0.234                              # Target MC step acceptance rate
    gamma_scale = 0.5                                       # Gamma parameters for decaying step size in updates
    gamma_offset = 50.0
    gamma_decay = 0.6
    print_progress = False
    print_diagnostics = False

    # New runtime, benchmarking, and chunking controls
    max_runtime_s = 30                                    # Max wall-clock runtime in seconds, or None for sweep-only runs
    bench_rec = None                                        # Optional BenchmarkRun(...) instance
    chunk_sweeps = 100                                      # Sweeps per compiled chunk (rounded down to a multiple of swap_every)

    freq, phase = 7.5, 0.59
    op_pot = make_tapered_oscillating_pair_potential(freq, phase)
    op_pot_njit = make_tapered_oscillating_pair_potential_njit(freq, phase)
    op_deriv_njit = make_tapered_oscillating_pair_derivative_njit(freq, phase)

    energies, coords = make_start(N, M, R_c, lambda c: cluster_potential(c, op_pot))

    best_e, best_c = parallel_tempering_run(
        coords,
        energies,
        M,
        temps,
        rho_bounds,
        deltas,
        d_min,
        d_max,
        R_c,
        swap_every,
        target_accept_rate,
        gamma_scale,
        gamma_offset,
        gamma_decay,
        quench_every,
        quench_lowest_n,
        N_sweeps,
        print_progress,
        print_diagnostics,
        adapt_fraction,
        op_pot_njit,
        op_deriv_njit,
        lbfgs_njit,
        temp_update_method=temp_update_method,
        feedback_damping=feedback_damping,
        max_runtime_s=max_runtime_s,
        bench_rec=bench_rec,
        chunk_sweeps=chunk_sweeps,
    )
    print(best_e)