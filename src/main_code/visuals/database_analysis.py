from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from data.data_handling import (
    read_LJwales_data,
    read_database,
    cluster_potential,
    get_potential_func,
    RECORDS_DIR,
    ALLOWED_POTENTIALS,
    ALLOWED_METHODS,
)


def _parse_chronological_log(log_path: Path):
    """
    Parses a chronological log file (overall.log or {method}.log) with pipe-delimited lines:
      DD-MM-YYYY HH:MM:SS | N=  50 | LJ_1.0_1.0 | E = -265.58... | method = ... | ... | STATUS | extra
    Returns a sorted list of (datetime, n_atoms, energy, method, status).
    """
    entries = []
    if not log_path.exists():
        return entries

    with open(log_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 7:
                continue
            try:
                ts = datetime.strptime(parts[0], "%d-%m-%Y %H:%M:%S")
                n_atoms = int(parts[1].split("=", 1)[1].strip())
                energy = float(parts[3].split("=", 1)[1].strip())
                method = parts[4].split("=", 1)[1].strip()
                status = parts[6].strip()
                entries.append((ts, n_atoms, energy, method, status))
            except Exception:
                continue

    entries.sort(key=lambda x: x[0])
    return entries


def plot_record_ownership_over_time(tol: float = 1e-7, plot: bool = True, plot_upper_picture=False):
    """
    Reconstructs the timeline from both overall.log and methods/{method}.log:
      - Top panel: cumulative record updates over time (overall and per method).
      - Bottom panel: active best-known records held over time by each method.
        Multiple methods co-own a record for N if their best energies for N are within
        `tol` (default 1e-7) of the global best at that timestamp; if another method
        strictly out-optimizes them (by > `tol`), they lose ownership.
    """
    if not RECORDS_DIR.exists():
        print(f"No records directory found at: {RECORDS_DIR}")
        return {}

    history = {}

    for pot_dir in sorted(RECORDS_DIR.iterdir()):
        if not pot_dir.is_dir() or pot_dir.name not in ALLOWED_POTENTIALS:
            continue
        potential_str = pot_dir.name

        for param_dir in sorted(pot_dir.iterdir()):
            if not param_dir.is_dir():
                continue
            param_tag = param_dir.name

            try:
                params = tuple(float(x) for x in param_tag.split("_"))
                pot_func = get_potential_func(potential_str, params)
            except Exception as e:
                print(f"Skipping {potential_str}/{param_tag}: {e}")
                continue

            overall_log = param_dir / "overall.log"
            methods_dir = param_dir / "methods"
            overall_entries = _parse_chronological_log(overall_log)

            method_entries = {}
            if methods_dir.exists():
                for log_file in sorted(methods_dir.glob("*.log")):
                    if log_file.stem.endswith("_by_N"):
                        continue
                    method_str = log_file.stem
                    if method_str in ALLOWED_METHODS:
                        parsed = _parse_chronological_log(log_file)
                        if parsed:
                            method_entries[method_str] = parsed

            if not overall_entries and not method_entries:
                continue

            config_key = f"{potential_str}_{param_tag}"
            is_lj_1_1 = (potential_str == "LJ" and params == (1.0, 1.0))

            wales_energies = {}
            if is_lj_1_1:
                all_ns = {e[1] for e in overall_entries}
                for entries in method_entries.values():
                    all_ns.update(e[1] for e in entries)
                for n in all_ns:
                    if n <= 150:
                        wales_energies[n] = float(cluster_potential(read_LJwales_data(n), pot_func))

            # --- Top panel series: cumulative record updates ---
            ov_cum_times = [e[0] for e in overall_entries]
            ov_cum_counts = list(range(1, len(overall_entries) + 1))

            m_cum_series = {
                m: ([e[0] for e in ents], list(range(1, len(ents) + 1)))
                for m, ents in method_entries.items()
            }

            # --- Bottom panel series: co-ownership within `tol` across all logs ---
            all_methods = sorted(
                set(method_entries.keys()) | {e[3] for e in overall_entries if e[3] in ALLOWED_METHODS}
            )

            # Merge all method log events (plus overall log fallback) chronologically
            combined_events = []
            for m_str, ents in method_entries.items():
                for ts, n_atoms, energy, _m, _status in ents:
                    combined_events.append((ts, n_atoms, energy, m_str))
            for ts, n_atoms, energy, m_str, _status in overall_entries:
                if m_str not in method_entries and m_str in ALLOWED_METHODS:
                    combined_events.append((ts, n_atoms, energy, m_str))
            combined_events.sort(key=lambda x: x[0])

            # method_best[m][n] = lowest energy method `m` has achieved for size `n` so far
            method_best = {m: {} for m in all_methods}
            global_best_by_n = {}

            ownership_times = []
            ownership_counts = {m: [] for m in all_methods}
            total_n_discovered = []
            total_wales_reached = []

            for ts, n_atoms, energy, method in combined_events:
                if method not in method_best:
                    continue

                prev_m_best = method_best[method].get(n_atoms)
                if prev_m_best is None or energy < prev_m_best:
                    method_best[method][n_atoms] = energy

                prev_g_best = global_best_by_n.get(n_atoms)
                if prev_g_best is None or energy < prev_g_best:
                    global_best_by_n[n_atoms] = energy

                ownership_times.append(ts)
                for m in all_methods:
                    owned = sum(
                        1
                        for n, g_best in global_best_by_n.items()
                        if n in method_best[m] and method_best[m][n] <= g_best + tol
                    )
                    ownership_counts[m].append(owned)

                total_n_discovered.append(len(global_best_by_n))
                if is_lj_1_1:
                    wales_hits = sum(
                        1
                        for n, g_best in global_best_by_n.items()
                        if n in wales_energies and g_best <= wales_energies[n] + tol
                    )
                    total_wales_reached.append(wales_hits)

            history[config_key] = {
                "overall_cum": (ov_cum_times, ov_cum_counts),
                "methods_cum": m_cum_series,
                "ownership_times": ownership_times,
                "ownership_counts": ownership_counts,
                "total_n_discovered": total_n_discovered,
                "total_wales_reached": total_wales_reached if is_lj_1_1 else None,
            }

            if plot and plot_upper_picture:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)

                # Top panel: Cumulative record updates logged over time
                if ov_cum_times:
                    ax1.step(
                        ov_cum_times,
                        ov_cum_counts,
                        where="post",
                        color="black",
                        lw=2.2,
                        label=f"overall ({len(ov_cum_times)} events)",
                    )
                for m_str, (m_times, m_counts) in m_cum_series.items():
                    ax1.step(
                        m_times,
                        m_counts,
                        where="post",
                        lw=1.5,
                        alpha=0.9,
                        label=f"{m_str} ({len(m_times)})",
                    )
                ax1.set_ylabel("Cumulative Record Updates")
                ax1.set_title(f"{config_key}: Optimization Progress & Co-Owned Records (tol={tol:g})")
                ax1.grid(ls="--", alpha=0.5)
                ax1.legend(loc="upper left")

                # Bottom panel: Active best records co-owned per method (within `tol`)
                if ownership_times:
                    ax2.step(
                        ownership_times,
                        total_n_discovered,
                        where="post",
                        color="black",
                        ls="--",
                        lw=1.4,
                        alpha=0.75,
                        label=f"total N discovered ({total_n_discovered[-1]})",
                    )
                    if is_lj_1_1:
                        ax2.step(
                            ownership_times,
                            total_wales_reached,
                            where="post",
                            color="dimgray",
                            lw=2.0,
                            label=f"overall at Wales min ({total_wales_reached[-1]})",
                        )
                    for m_str in all_methods:
                        counts = ownership_counts[m_str]
                        ax2.step(
                            ownership_times,
                            counts,
                            where="post",
                            lw=1.7,
                            alpha=0.9,
                            label=f"{m_str} (holds {counts[-1]})",
                        )

                ax2.set_ylabel(f"Best Records Held (within {tol:g})")
                ax2.set_xlabel("Timestamp")
                ax2.grid(ls="--", alpha=0.5)
                ax2.legend(loc="upper left")

                ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))
                fig.autofmt_xdate(rotation=25)

                plt.tight_layout()
                plt.show()

            elif plot and not plot_upper_picture:
                fig, (ax2) = plt.subplots(1, 1, sharex=True)

                # Top panel: Cumulative record updates logged over time
                # if ov_cum_times:
                #     ax1.step(
                #         ov_cum_times,
                #         ov_cum_counts,
                #         where="post",
                #         color="black",
                #         lw=2.2,
                #         label=f"overall ({len(ov_cum_times)} events)",
                #     )
                # for m_str, (m_times, m_counts) in m_cum_series.items():
                #     ax1.step(
                #         m_times,
                #         m_counts,
                #         where="post",
                #         lw=1.5,
                #         alpha=0.9,
                #         label=f"{m_str} ({len(m_times)})",
                #     )
                # ax1.set_ylabel("Cumulative Record Updates")
                # ax1.set_title(f"{config_key}: Optimization Progress & Co-Owned Records (tol={tol:g})")
                # ax1.grid(ls="--", alpha=0.5)
                # ax1.legend(loc="upper left")

                # Bottom panel: Active best records co-owned per method (within `tol`)
                ax2.set_title(f"{config_key}: Co-Owned Records (tol={tol:g})")
                if ownership_times:
                    ax2.step(
                        ownership_times,
                        total_n_discovered,
                        where="post",
                        color="black",
                        ls="--",
                        lw=1.4,
                        alpha=0.75,
                        label=f"total N discovered ({total_n_discovered[-1]})",
                    )
                    if is_lj_1_1:
                        ax2.step(
                            ownership_times,
                            total_wales_reached,
                            where="post",
                            color="dimgray",
                            lw=2.0,
                            label=f"overall at Wales min ({total_wales_reached[-1]})",
                        )
                    for m_str in all_methods:
                        counts = ownership_counts[m_str]
                        ax2.step(
                            ownership_times,
                            counts,
                            where="post",
                            lw=1.7,
                            alpha=0.9,
                            label=f"{m_str} (holds {counts[-1]})",
                        )

                ax2.set_ylabel(f"Best Records Held (within {tol:g})")
                ax2.set_xlabel("Timestamp")
                ax2.grid(ls="--", alpha=0.5)
                ax2.legend(loc="upper left")

                ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))
                fig.autofmt_xdate(rotation=25)

                plt.tight_layout()
                plt.show()                

    return history

def report_lj_1_1_overall(tol: float = 1e-4, plot: bool = True):
    """
    Audits all saved overall records in data/records/LJ/1.0_1.0/overall/
    against the Wales database, prints a table, and optionally plots residuals vs. N.
    """
    overall_dir = RECORDS_DIR / "LJ" / "1.0_1.0" / "overall"
    if not overall_dir.exists():
        print(f"No overall records directory found at: {overall_dir}")
        return []

    pot_func = get_potential_func("LJ", (1, 1))
    n_values = sorted(
        int(f.stem) for f in overall_dir.glob("*.npy") if f.stem.isdigit()
    )

    if not n_values:
        print(f"No .npy record files found in: {overall_dir}")
        return []

    rows = []
    for n_atoms in n_values:
        coords = read_database(n_atoms, "LJ", (1, 1))
        e_rec = float(cluster_potential(coords, pot_func))

        if n_atoms > 150:
            rows.append((n_atoms, e_rec, None, None, "NO WALES REF"))
            continue

        wales_coords = read_LJwales_data(n_atoms)
        e_wales = float(cluster_potential(wales_coords, pot_func))
        diff = e_rec - e_wales

        if diff < -tol:
            status = "BEAT WALES"
        elif abs(diff) <= tol:
            status = "GLOBAL MIN"
        else:
            status = "SUBOPTIMAL"

        rows.append((n_atoms, e_rec, e_wales, diff, status))

    comparable = [r for r in rows if r[2] is not None]
    reached = [r for r in comparable if r[4] in ("GLOBAL MIN", "BEAT WALES")]
    beat = [r for r in comparable if r[4] == "BEAT WALES"]
    missed = [r for r in comparable if r[4] == "SUBOPTIMAL"]

    print("=" * 72)
    print(f"LJ (1.0, 1.0) OVERALL RECORDS REPORT ({overall_dir})")
    print("=" * 72)
    print(f"Total saved cluster sizes : {len(rows)}")
    print(f"With Wales reference      : {len(comparable)}")
    if comparable:
        pct = 100.0 * len(reached) / len(comparable)
        print(f"Reached Global Minimum    : {len(reached)}/{len(comparable)} ({pct:.1f}%)")
        if beat:
            print(f"Beat Wales Reference      : {len(beat)} ({[r[0] for r in beat]})")
    print("-" * 72)
    print(f"{'N':>4s} | {'Record E':>14s} | {'Wales E':>14s} | {'Delta E':>12s} | Status")
    print("-" * 72)
    for n_atoms, e_rec, e_wales, diff, status in rows:
        if e_wales is None:
            print(f"{n_atoms:4d} | {e_rec:14.6f} | {'N/A':>14s} | {'N/A':>12s} | {status}")
        else:
            print(f"{n_atoms:4d} | {e_rec:14.6f} | {e_wales:14.6f} | {diff:+12.6f} | {status}")
    print("=" * 72)

    if missed:
        print(f"Suboptimal N values: {[r[0] for r in missed]}")

    if plot and comparable:
        ns = np.array([r[0] for r in comparable])
        diffs = np.array([r[3] for r in comparable])
        is_hit = np.array([r[4] in ("GLOBAL MIN", "BEAT WALES") for r in comparable])

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )

        ax1.axhline(0.0, color="black", lw=1.0, ls="--", label="Wales Global Minimum (ΔE = 0)")
        ax1.scatter(ns[is_hit], diffs[is_hit], color="seagreen", s=45, zorder=3, label=f"Global Min Reached ({np.sum(is_hit)})")
        ax1.scatter(ns[~is_hit], diffs[~is_hit], color="crimson", s=50, marker="x", lw=2, zorder=3, label=f"Suboptimal ({np.sum(~is_hit)})")
        ax1.set_ylabel(r"$\Delta E = E_{\mathrm{record}} - E_{\mathrm{Wales}}$")
        ax1.set_title(f"LJ (1.0, 1.0) Overall Records — {len(reached)}/{len(comparable)} ({100*len(reached)/len(comparable):.1f}%) at Global Minimum")
        ax1.grid(ls="--", alpha=0.5)
        ax1.legend()

        colors = ["seagreen" if hit else "crimson" for hit in is_hit]
        ax2.bar(ns, np.ones_like(ns), width=0.8, color=colors, edgecolor="none")
        ax2.set_yticks([])
        ax2.set_xlabel("Cluster Size N (atoms)")
        ax2.set_ylabel("Status")
        ax2.set_xlim(ns.min() - 1, ns.max() + 1)

        plt.tight_layout()
        plt.show()

    return rows


def compare_methods_across_records(tol: float = 1e-4, plot: bool = True):
    """
    Iterates over all present potentials and parameter sets in RECORDS_DIR,
    compares every recorded method against the overall best (and Wales reference
    for LJ 1.0_1.0), prints a per-configuration table, and optionally plots results.
    """

    summary = {}

    for pot_dir in sorted(RECORDS_DIR.iterdir()):
        if not pot_dir.is_dir() or pot_dir.name not in ALLOWED_POTENTIALS:
            continue
        potential_str = pot_dir.name

        for param_dir in sorted(pot_dir.iterdir()):
            if not param_dir.is_dir():
                continue
            param_tag = param_dir.name

            try:
                params = tuple(float(x) for x in param_tag.split("_"))
                pot_func = get_potential_func(potential_str, params)
            except Exception as e:
                print(f"Skipping {potential_str}/{param_tag}: {e}")
                continue

            overall_dir = param_dir / "overall"
            methods_dir = param_dir / "methods"
            if not overall_dir.exists() or not methods_dir.exists():
                continue

            overall_ns = sorted(
                int(f.stem) for f in overall_dir.glob("*.npy") if f.stem.isdigit()
            )
            if not overall_ns:
                continue

            overall_energies = {
                n: float(cluster_potential(read_database(n, potential_str, params), pot_func))
                for n in overall_ns
            }

            is_lj_1_1 = (potential_str == "LJ" and params == (1.0, 1.0))
            wales_energies = {}
            if is_lj_1_1:
                for n in overall_ns:
                    if n <= 150:
                        wales_energies[n] = float(cluster_potential(read_LJwales_data(n), pot_func))

            method_dirs = sorted(
                d for d in methods_dir.iterdir()
                if d.is_dir() and d.name in ALLOWED_METHODS
            )
            if not method_dirs:
                continue

            config_key = f"{potential_str}_{param_tag}"
            config_stats = {}

            print("\n" + "=" * 88)
            print(f"METHOD COMPARISON: {potential_str} | params = {params} ({param_dir})")
            print("=" * 88)
            header = (
                f"{'Method':<26s} | {'Tried':>5s} | {'Matched Overall':>17s} | "
                f"{'Mean ΔE vs Best':>15s}"
            )
            if is_lj_1_1:
                header += f" | {'Hit Wales Global Min':>20s}"
            print(header)
            print("-" * 88)

            for m_dir in method_dirs:
                method_str = m_dir.name
                m_ns = sorted(
                    int(f.stem) for f in m_dir.glob("*.npy") if f.stem.isdigit()
                )
                if not m_ns:
                    continue

                deltas_overall = []
                matched_overall = 0
                wales_comparable = 0
                matched_wales = 0

                for n in m_ns:
                    coords = read_database(n, potential_str, params, method_str=method_str)
                    e_m = float(cluster_potential(coords, pot_func))

                    if n in overall_energies:
                        diff_ov = e_m - overall_energies[n]
                        deltas_overall.append(diff_ov)
                        if diff_ov <= tol:
                            matched_overall += 1

                    if is_lj_1_1 and n in wales_energies:
                        wales_comparable += 1
                        if e_m - wales_energies[n] <= tol:
                            matched_wales += 1

                n_tried = len(m_ns)
                pct_ov = 100.0 * matched_overall / n_tried
                mean_delta = float(np.mean(deltas_overall)) if deltas_overall else float("nan")

                row_str = (
                    f"{method_str:<26s} | {n_tried:5d} | "
                    f"{matched_overall:3d}/{n_tried:<3d} ({pct_ov:5.1f}%) | "
                    f"{mean_delta:+15.6f}"
                )
                if is_lj_1_1:
                    pct_w = (100.0 * matched_wales / wales_comparable) if wales_comparable else 0.0
                    row_str += f" | {matched_wales:3d}/{wales_comparable:<3d} ({pct_w:5.1f}%)"

                print(row_str)

                config_stats[method_str] = {
                    "n_values": m_ns,
                    "deltas_overall": deltas_overall,
                    "matched_overall": matched_overall,
                    "n_tried": n_tried,
                    "mean_delta": mean_delta,
                    "matched_wales": matched_wales if is_lj_1_1 else None,
                    "wales_comparable": wales_comparable if is_lj_1_1 else None,
                }

            print("=" * 88)
            summary[config_key] = config_stats

            if plot and config_stats:
                methods = list(config_stats.keys())
                match_rates = [
                    100.0 * config_stats[m]["matched_overall"] / config_stats[m]["n_tried"]
                    for m in methods
                ]

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

                # Left: % of attempted N where this method holds/ties the overall best
                bars = ax1.bar(methods, match_rates, color="steelblue")
                ax1.set_ylim(0, 112)
                ax1.set_ylabel("Matched / Tied Overall Best (%)")
                ax1.set_title(f"{config_key}: Share of Overall Best Records")
                ax1.tick_params(axis="x", rotation=25)
                ax1.grid(ls="--", alpha=0.5)
                for bar, m in zip(bars, methods):
                    st = config_stats[m]
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 2,
                        f"{st['matched_overall']}/{st['n_tried']}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )

                # Right: Energy gap ΔE = E_method - E_overall across N
                for m in methods:
                    st = config_stats[m]
                    ax2.plot(
                        st["n_values"],
                        st["deltas_overall"],
                        marker="o",
                        ms=4,
                        lw=1.2,
                        alpha=0.85,
                        label=m,
                    )
                ax2.axhline(0.0, color="black", ls="--", lw=1.0)
                ax2.set_xlabel("Cluster Size N (atoms)")
                ax2.set_ylabel(r"$\Delta E = E_{\mathrm{method}} - E_{\mathrm{overall}}$")
                ax2.set_title(f"{config_key}: Energy Gap Above Overall Best vs. N")
                ax2.tick_params(axis="x", rotation=25)
                ax2.grid(ls="--", alpha=0.5)
                ax2.set_xlim(0, 155)
                ax2.legend()

                plt.tight_layout()
                plt.show()

    return summary


if __name__ == "__main__":
    report_lj_1_1_overall(tol=1e-4, plot=True)
    compare_methods_across_records(tol=1e-4, plot=True)
    plot_record_ownership_over_time(tol=1e-4, plot=True, plot_upper_picture=False)
