"""Benchmark asynchronous cooperative V13 LBH on LJ75, LJ76 and LJ77.

Place beside parallel_LBH.py, LBH.py and config.py. Run from the repo root:

    python -m src.main_code.global_optimizers.basin_hopping_library.test_parallel_lbh --dry-run
    caffeinate -i python -u -m src.main_code.global_optimizers.basin_hopping_library.test_parallel_lbh

Default: five independent teams per cluster, six walkers per team, 30,000
proposals per walker (180,000 per team). Teams run sequentially; only the
walkers within one team execute concurrently. Each team stops cooperatively
if any walker hits the reference energy. Initial and random-restart
relaxations are extra work and are reported separately.

No change to the serial or cooperative optimiser. Save compact diagnostics
and best coordinates for every completed team; checkpoint campaign_analysis.json
and convenience CSVs after each team. Upload only campaign_analysis.json for
analysis. Prior V12/V13 20,000-attempt serial benchmarks are included as
historical references, not equal-work or equal-seed parallel speedup controls.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

# Set numerical thread limits before importing NumPy or spawning workers.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

CLUSTERS = (75, 76, 77)
TARGETS = {75: -397.492331, 76: -402.894866, 77: -409.083517}
COMPETITORS = {75: -396.2822488255697, 76: -402.3845797257977,
               77: -408.51826516978457}
LAYERS = ("surface", "intermediate", "core")
TOLERANCE = 1e-5
GLOBAL_PATIENCE = 5000
DEFAULT_WORKERS = 6
DEFAULT_ATTEMPTS_PER_WORKER = 30_000
DEFAULT_RUNS = 5
# Frozen values from the user's completed V12 and V13 campaign summary CSVs.
# Runtime is per serial trajectory measured in the previous concurrent benchmark.
HISTORICAL = {'V12': {'75': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -396.2822488255697,
                'mean_final_gap': 1.2100821744305676,
                'median_final_gap': 1.2100821744303971,
                'mean_run_seconds': 71.83231460838579,
                'restarts': 14},
         '76': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -402.3845797257975,
                'mean_final_gap': 0.5102862742027241,
                'median_final_gap': 0.5102862742027696,
                'mean_run_seconds': 77.33941675841342,
                'restarts': 14},
         '77': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -408.5182651697851,
                'mean_final_gap': 0.6065493394187911,
                'median_final_gap': 0.5652518302156864,
                'mean_run_seconds': 78.18900519978487,
                'restarts': 13}},
 'V13': {'75': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -396.2822488255697,
                'mean_final_gap': 1.2100821744308063,
                'median_final_gap': 1.2100821744306813,
                'mean_run_seconds': 69.409136983403,
                'restarts': 14},
         '76': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -402.3845797257977,
                'mean_final_gap': 0.5102862742027924,
                'median_final_gap': 0.5102862742027128,
                'mean_run_seconds': 80.07545433320338,
                'restarts': 14},
         '77': {'runs': 5,
                'hits': 0,
                'attempts': 100000,
                'best_energy': -408.51826516978457,
                'mean_final_gap': 0.5652518302161524,
                'median_final_gap': 0.5652518302162548,
                'mean_run_seconds': 76.78545722520212,
                'restarts': 12}}}


def positive_int(value):
    """Reject nonpositive command-line counts."""
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def write_json(path, data):
    """Checkpoint atomically; reject NaN/Inf rather than writing invalid JSON."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    """Write flattened scalar summary rows, allowing optional fields."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def ratio(numerator, denominator):
    """Return None for an undefined rate, including zero-attempt workers."""
    return numerator / denominator if denominator else None


def validate_modules(LBH, parallel):
    """Ensure that the installed serial defaults are the frozen V13 settings."""
    expected = {
        "ALGORITHM": "cyclic_layered_basin_hopping_v13",
        "LAYERS": LAYERS, "MIN_IMPROVEMENT": TOLERANCE,
        "DEFAULT_GLOBAL_PATIENCE": GLOBAL_PATIENCE,
        "RESTART_DENSITY": 0.5, "RESTART_MIN_SEPARATION": 0.8,
        "SURFACE_MAX_RADIAL_COSINE": 0.5,
        "COLLECTIVE_DISPLACEMENT_BOUNDS": dict(zip(LAYERS, [(0., 1.), (0., 1.), (.125, 1.125)])),
        "COLLECTIVE_BETA_SHAPES": dict(zip(LAYERS, [(1.7, 2.3), (1.9, 2.1), (2., 2.)])),
        "DEFAULT_LAYER_BETAS": dict(zip(LAYERS, [2., 1.2, 1.])),
        "DEFAULT_COLLECTIVE_PATIENCE_MULTIPLIERS": dict(zip(LAYERS, [2., 3., 2.])),
    }
    for key, value in expected.items():
        if getattr(LBH, key, None) != value:
            raise RuntimeError(f"LBH.py does not match frozen V13: {key}")
    if parallel.ALGORITHM != "asynchronous_cooperative_lbh_v13":
        raise RuntimeError("Wrong parallel_LBH.py version")
    return {
        "serial_sha256": hashlib.sha256(Path(LBH.__file__).read_bytes()).hexdigest(),
        "parallel_sha256": hashlib.sha256(Path(parallel.__file__).read_bytes()).hexdigest(),
        "v13_parameters": expected,
    }


def layer_metrics(records):
    """Pool counts first, then calculate proposal-weighted rates by layer.

    Neutral includes accepted and rejected proposals with |delta E| <= 1e-5.
    Downhill and accepted uphill exclude neutral proposals. All meaningful
    downhill proposals are accepted by the optimiser. The four exclusive
    outcomes are neutral, downhill, accepted uphill and rejected non-neutral.
    """
    result = {}
    for layer in LAYERS:
        stats = {key: sum(w["layer_stats"][layer][key] for w in records)
                 for key in ("attempts", "accepted", "neutral", "downhill",
                             "accepted_uphill", "relaxation_time")}
        n = stats["attempts"]
        stats["rejected_non_neutral"] = n - stats["neutral"] - stats["downhill"] - stats["accepted_uphill"]
        stats["neutral_accepted"] = stats["accepted"] - stats["downhill"] - stats["accepted_uphill"]
        if not (0 <= stats["neutral_accepted"] <= stats["neutral"] and stats["rejected_non_neutral"] >= 0):
            raise RuntimeError("Inconsistent proposal outcome counts")
        for key in ("accepted", "neutral", "downhill", "accepted_uphill", "rejected_non_neutral"):
            stats[key + "_rate"] = ratio(stats[key], n)
        stats["relaxation_seconds_per_attempt"] = ratio(stats["relaxation_time"], n)
        result[layer] = stats
    return result


def exchange_metrics(records):
    """Summarise home visits, improvement transfers and subsequent progress.

    A gain from an adoption is an imported historical-best improvement, not a
    fresh discovery by the recipient. Follow-up gains are measured against
    the personal historical best immediately after a visit, using the next
    visit's pre-exchange best or the final best. This is descriptive only:
    incomplete intervals and different starting energies are not controlled.
    """
    events = [event for w in records for event in w["home_visits"]]
    result = {"visits": len(events), "publications": sum(e["published"] for e in events),
              "publish_adopt": sum(e["action"] == "publish_adopt" for e in events),
              "adopt": sum(e["action"] == "adopt" for e in events),
              "random_restart": sum(e["action"] == "random_restart" for e in events),
              "stopped": sum(e["action"] == "stopped" for e in events),
              "exchange_seconds_sum": sum(e["exchange_time"] for e in events),
              "meaningful_imports": 0, "imported_energy_gain_sum": 0.0,
              "followup": {}}
    groups = {action: [] for action in ("publish_adopt", "adopt", "random_restart")}
    for w in records:
        visits = w["home_visits"]
        for i, e in enumerate(visits):
            action = e["action"]
            if action not in groups:
                continue
            if action == "adopt":
                gain = e["personal_best_before"] - e["personal_best_after"]
                result["meaningful_imports"] += int(gain >= TOLERANCE)
                result["imported_energy_gain_sum"] += max(0.0, gain)
            following = visits[i + 1] if i + 1 < len(visits) else None
            attempts = (following["iteration"] if following else w["attempts"]) - e["iteration"]
            end = following["personal_best_before"] if following else w["best_energy"]
            gain = e["personal_best_after"] - end
            if attempts > 0:
                groups[action].append((attempts, gain, following is not None))
    for action, intervals in groups.items():
        result["followup"][action] = {
            "intervals": len(intervals),
            "intervals_ending_at_next_visit": sum(x[2] for x in intervals),
            "attempts": sum(x[0] for x in intervals),
            "meaningful_personal_best_improvements": sum(x[1] >= TOLERANCE for x in intervals),
            "median_attempts": median(x[0] for x in intervals) if intervals else None,
            "median_energy_gain": median(x[1] for x in intervals) if intervals else None,
        }
    return result


def run_team(parallel, BHConfig, campaign, n_atoms, run_id, workers, attempts_per_worker):
    """Run one cooperative team and validate aggregate work against workers."""
    seed = n_atoms * 100_000 + run_id - 1
    target = TARGETS[n_atoms]
    budget = workers * attempts_per_worker
    directory = campaign / f"LJ{n_atoms}" / f"team_{run_id:02d}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    diagnostics = {}
    coords, energy, attempts, accepted, time_to_best, elapsed = parallel.parallel_layered_basin_hopping(
        n_atoms=n_atoms, bh_config=BHConfig(max_iter=budget), timed=True,
        workers=workers, seed=seed, target_energy=target, tolerance=TOLERANCE,
        global_patience=GLOBAL_PATIENCE, diagnostics=diagnostics,
    )
    walkers = diagnostics["worker_summaries"]
    hit = energy <= target + TOLERANCE
    if (len(walkers) != workers or sum(w["budget"] for w in walkers) != budget
            or any(w["budget"] != attempts_per_worker or not 0 <= w["attempts"] <= w["budget"] for w in walkers)
            or sum(w["attempts"] for w in walkers) != attempts
            or sum(w["accepted"] for w in walkers) != accepted
            or diagnostics["total_attempts"] != attempts
            or diagnostics["total_accepted"] != accepted
            or diagnostics["total_local_relaxations"] != attempts + workers + diagnostics["total_random_restarts"]
            or min(w["best_energy"] for w in walkers) != energy
            or bool(diagnostics["target_reached"]) != hit
            or (not hit and attempts != budget)):
        raise RuntimeError("Team totals do not agree with the optimiser diagnostics")
    layers = layer_metrics(walkers)
    if sum(s["attempts"] for s in layers.values()) != attempts or sum(s["accepted"] for s in layers.values()) != accepted:
        raise RuntimeError("Layer totals do not match team totals")
    exchanges = exchange_metrics(walkers)
    if (exchanges["visits"] != diagnostics["total_home_visits"]
            or exchanges["random_restart"] != diagnostics["total_random_restarts"]
            or exchanges["adopt"] + exchanges["publish_adopt"] != diagnostics["total_adoptions"]):
        raise RuntimeError("Exchange totals do not match team totals")
    record = {
        "n_atoms": n_atoms, "team_id": run_id, "master_seed": seed,
        "status": "completed", "target_energy": target, "target_reached": hit,
        "best_energy": energy, "energy_gap": energy - target,
        "beats_historical_competitor": energy < COMPETITORS[n_atoms] - TOLERANCE,
        "at_or_better_than_competitor": energy <= COMPETITORS[n_atoms] + TOLERANCE,
        "workers": workers, "attempts_per_worker": attempts_per_worker,
        "budget": budget, "attempts": attempts, "accepted": accepted,
        "acceptance_rate": ratio(accepted, attempts),
        "local_relaxations": diagnostics["total_local_relaxations"],
        "random_restarts": diagnostics["total_random_restarts"],
        "adoptions": diagnostics["total_adoptions"], "home_visits": diagnostics["total_home_visits"],
        "home_versions": diagnostics["home_version"],
        "home_energy": diagnostics["home_energy"],
        "unpublished_better_final_best": diagnostics["home_energy"] is None or energy < diagnostics["home_energy"] - TOLERANCE,
        "best_source_worker_zero_based": diagnostics["best_source"],
        "time_to_best_seconds": time_to_best, "wall_seconds": elapsed,
        "attempts_per_second": ratio(attempts, elapsed),
        "proposal_relaxation_seconds_sum": sum(s["relaxation_time"] for s in layers.values()),
        "restart_relaxation_seconds_sum": sum(w["restart_relaxation_time"] for w in walkers),
        "restart_generation_seconds_sum": sum(w["restart_generation_time"] for w in walkers),
        "exchange_seconds_sum": exchanges["exchange_seconds_sum"],
        "run_directory": str(directory.relative_to(campaign)),
        "layer_metrics": layers, "exchange_metrics": exchanges,
        "diagnostics": diagnostics,
    }
    np.save(directory / "best_coords.npy", coords)
    write_json(directory / "team_summary.json", record)
    return record


def summarise_clusters(records, planned):
    """Produce cluster-level results with explicit budget and hit denominators."""
    summaries = []
    for n in CLUSTERS:
        teams = [r for r in records if r["n_atoms"] == n and r["status"] == "completed"]
        hits = [r for r in teams if r["target_reached"]]
        if not teams:
            continue
        workers = [w for r in teams for w in r["diagnostics"]["worker_summaries"]]
        attempts = sum(r["attempts"] for r in teams)
        wall = sum(r["wall_seconds"] for r in teams)
        summaries.append({
            "n_atoms": n, "target_energy": TARGETS[n], "planned_teams": planned,
            "completed_teams": len(teams), "target_hits": len(hits), "hit_rate": len(hits) / len(teams),
            "competitor_or_better": sum(r["at_or_better_than_competitor"] for r in teams),
            "strictly_beats_competitor": sum(r["beats_historical_competitor"] for r in teams),
            "best_energy": min(r["best_energy"] for r in teams),
            "mean_final_gap": mean(r["energy_gap"] for r in teams),
            "median_final_gap": median(r["energy_gap"] for r in teams),
            "total_attempts": attempts, "total_local_relaxations": sum(r["local_relaxations"] for r in teams),
            "total_random_restarts": sum(r["random_restarts"] for r in teams),
            "total_adoptions": sum(r["adoptions"] for r in teams),
            "total_home_visits": sum(r["home_visits"] for r in teams),
            "mean_team_wall_seconds": mean(r["wall_seconds"] for r in teams),
            "total_team_wall_seconds": wall, "attempts_per_second": ratio(attempts, wall),
            "median_attempts_successful_teams": median(r["attempts"] for r in hits) if hits else None,
            "median_wall_seconds_successful_teams": median(r["wall_seconds"] for r in hits) if hits else None,
            "layer_metrics": layer_metrics(workers), "exchange_metrics": exchange_metrics(workers),
            "historical": {version: data[str(n)] for version, data in HISTORICAL.items()},
        })
    return summaries


def scalar_fields(record):
    """Keep nested diagnostics in JSON and scalar summaries in CSV."""
    return {key: value for key, value in record.items() if not isinstance(value, (dict, list, tuple))}


def checkpoint(campaign, report, started):
    """Persist all results after each team; JSON is the single upload artifact."""
    report["cluster_summary"] = summarise_clusters(report["teams"], report["settings"]["teams_per_cluster"])
    report["campaign_wall_seconds"] = perf_counter() - started
    write_json(campaign / "campaign_analysis.json", report)
    write_csv(campaign / "runs.csv", [scalar_fields(r) for r in report["teams"]])
    write_csv(campaign / "cluster_summary.csv", [scalar_fields(r) for r in report["cluster_summary"]])
    completed = [r for r in report["teams"] if r["status"] == "completed"]
    write_csv(campaign / "workers.csv", [dict(n_atoms=r["n_atoms"], team_id=r["team_id"], **scalar_fields(w))
              for r in completed for w in r["diagnostics"]["worker_summaries"]])
    write_csv(campaign / "home_visits.csv", [dict(n_atoms=r["n_atoms"], team_id=r["team_id"], **e)
              for r in completed for w in r["diagnostics"]["worker_summaries"] for e in w["home_visits"]])
    write_csv(campaign / "by_layer.csv", [dict(n_atoms=r["n_atoms"], team_id=r["team_id"], layer=layer, **s)
              for r in completed for layer, s in r["layer_metrics"].items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive_int, default=DEFAULT_WORKERS)
    parser.add_argument("--attempts-per-worker", type=positive_int, default=DEFAULT_ATTEMPTS_PER_WORKER)
    parser.add_argument("--runs-per-cluster", type=positive_int, default=DEFAULT_RUNS)
    parser.add_argument("--dry-run", action="store_true", help="validate modules and print plan only")
    parser.add_argument("--output-root", type=Path, default=None, help="optional campaign parent directory")
    args = parser.parse_args()

    from . import LBH, parallel_LBH
    from .config import BHConfig
    sources = validate_modules(LBH, parallel_LBH)
    planned = len(CLUSTERS) * args.runs_per_cluster
    team_budget = args.workers * args.attempts_per_worker
    print(f"Cooperative V13 | {planned} teams | {args.workers} walkers/team | {args.attempts_per_worker:,} attempts/walker", flush=True)
    print(f"{team_budget:,} attempts/team | {planned * team_budget:,} maximum campaign attempts | one team at a time", flush=True)
    for n in CLUSTERS:
        print(f"  LJ{n}: target={TARGETS[n]:.6f}; {args.runs_per_cluster} teams; master seeds {n*100000}–{n*100000+args.runs_per_cluster-1}", flush=True)
    if args.attempts_per_worker <= GLOBAL_PATIENCE:
        print("Warning: budget per walker is too short for a normal home-base visit.", flush=True)
    if args.dry_run:
        return

    root = args.output_root or (Path(__file__).resolve().parents[4] / "basin_hopping_data" / "layered_basin_hopping" / "benchmarks")
    campaign = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_cooperative_v13_LJ75_76_77")
    campaign.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    report = {
        "schema_version": 1, "algorithm": parallel_LBH.ALGORITHM, "status": "running",
        "settings": {"clusters": list(CLUSTERS), "teams_per_cluster": args.runs_per_cluster,
                     "workers": args.workers, "attempts_per_worker": args.attempts_per_worker,
                     "team_budget": team_budget, "planned_teams": planned,
                     "campaign_max_attempts": planned * team_budget,
                     "global_patience": GLOBAL_PATIENCE, "target_tolerance": TOLERANCE,
                     "target_energies": TARGETS, "historical_competitor_energies": COMPETITORS,
                     "threads_per_worker": 1, "sequential_teams": True, **sources},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "logical_cpu_count": os.cpu_count(), "numpy": np.__version__},
        "historical_baselines": HISTORICAL,
        "analysis_notes": [
            "Historical V12/V13: five serial runs of 20,000 attempts per cluster; historical per-run times include contention from their benchmark workers.",
            "The cooperative teams use a larger total work budget and different child RNG streams. Do not interpret differences as fixed-work speedup or a causal estimate of cooperation.",
            "Worker IDs in diagnostics are zero-based. Home-base timestamps are relative to team start; sort events by elapsed for an approximate chronology.",
            "Time to best is discovery time of the returned best, not necessarily time of first target hit. Attempts include in-flight work during cooperative stopping.",
            "Summed worker relaxation/exchange times are not wall time. Exchange timing includes lock wait and copying; initial relaxation time is not separately available.",
            "No proposal trajectories are recorded by parallel_LBH.py: energy drift, exact recovery iterations, duplicate candidate minima, structural diversity and per-proposal neutral time cannot be recovered from these summaries.",
            "Follow-up gains concern personal historical best, not episode best. They exclude the immediate adoption/restart gain and do not establish causal benefit.",
        ], "teams": [],
    }
    print(f"Campaign: {campaign}", flush=True)
    checkpoint(campaign, report, started)
    for n in CLUSTERS:
        for run_id in range(1, args.runs_per_cluster + 1):
            print(f"START LJ{n} | team {run_id}/{args.runs_per_cluster} | {args.workers} walkers", flush=True)
            try:
                result = run_team(parallel_LBH, BHConfig, campaign, n, run_id, args.workers, args.attempts_per_worker)
            except BaseException as error:
                report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                report["teams"].append({"n_atoms": n, "team_id": run_id, "status": report["status"], "error": repr(error)})
                checkpoint(campaign, report, started)
                raise
            report["teams"].append(result)
            checkpoint(campaign, report, started)
            label = "HIT" if result["target_reached"] else "BUDGET"
            print(f"[{len(report['teams'])}/{planned}] LJ{n} team {run_id} | {label} | "
                  f"{result['attempts']:,} attempts | E={result['best_energy']:.8f} | "
                  f"{result['wall_seconds']:.2f}s | home visits={result['home_visits']} | "
                  f"adoptions={result['adoptions']} | random restarts={result['random_restarts']}", flush=True)
    report["status"] = "completed"
    checkpoint(campaign, report, started)
    print(f"Finished: {campaign}\nUpload campaign_analysis.json only.", flush=True)


if __name__ == "__main__":
    main()
