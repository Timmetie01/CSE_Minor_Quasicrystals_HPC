"""Five cooperative V20 teams per LJ75, LJ76 and LJ77 by default.

One spawned worker per detected logical CPU by default, 30,000 proposals/worker,
teams executed sequentially. Override worker count with --workers.
Uses the bundled frozen V13 helper module; no historical baseline file is needed. Results are checkpointed
in campaign_analysis.json and CSV summaries; target windows saved as NPZ.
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

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from . import LBH_v20_base as LBH

CLUSTERS = (75, 76, 77)
TARGETS = {75: -397.492331, 76: -402.894866, 77: -409.083517, 98: -543.665361}
COMPETITORS = {75: -396.282249, 76: -402.384580, 77: -408.518265, 98: -543.642957}
LAYERS = LBH.LAYERS
TOLERANCE = 1e-5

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


VARIANTS = {"V20": (2000, dict(zip(LAYERS, (1.5, 2, 1.5))))}
ADOPTION_PATIENCE = 1000
EPISODE_PATIENCE = {"initial": 2000, "random_restart": 2000, "adoption": ADOPTION_PATIENCE}
INITIAL = VARIANTS["V20"][1]
SEED_OFFSET = 18_000

def team_seed(n_atoms, run_id):
    """Reuse the V18 master seeds for a matched-seed comparison."""
    return n_atoms * 100_000 + SEED_OFFSET + run_id - 1


def run_team(parallel, BHConfig, campaign, n_atoms, run_id, workers, attempts_per_worker, variant):
    """Run one cooperative team and validate aggregate work against workers."""
    seed = team_seed(n_atoms, run_id)
    target = TARGETS[n_atoms]
    budget = workers * attempts_per_worker
    directory = campaign / f"LJ{n_atoms}" / f"team_{run_id:02d}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    diagnostics = {}
    coordinate_windows = {}
    coords, energy, attempts, accepted, time_to_best, elapsed = parallel.parallel_layered_basin_hopping(
        n_atoms=n_atoms, bh_config=BHConfig(max_iter=budget), timed=True,
        workers=workers, seed=seed, target_energy=target, tolerance=TOLERANCE,
        global_patience=VARIANTS[variant][0], adoption_patience=ADOPTION_PATIENCE,
        patience_multipliers=INITIAL,
        diagnostics=diagnostics,
        coordinate_windows=coordinate_windows,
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
    for w in walkers:
        if not w["fixed_layer_patience"] or w["initial_patience_multipliers"] != INITIAL or w["post_stagnation_patience_multipliers"] != INITIAL:
            raise RuntimeError("V20 layer multipliers changed")
        episodes = w["episodes"]
        if sum(e["attempts"] for e in episodes) != w["attempts"]:
            raise RuntimeError("Episode counts do not reconcile")
        for e in episodes:
            if e["stagnation"] != e["end_iteration"]-e["last_meaningful_improvement_iteration"]:
                raise RuntimeError("Episode stagnation inconsistent with last improvement")
            if e["global_patience"] != EPISODE_PATIENCE[e["kind"]]:
                raise RuntimeError("Wrong episode patience")
            if e["reason"] == "home_visit" and e["stagnation"] != e["global_patience"]:
                raise RuntimeError("Incorrect episode visit trigger")
        for e in w["home_visits"]:
            if e["action"] != "stopped":
                surface, core = 3*n_atoms//10, n_atoms//5
                sizes = dict(surface=surface, intermediate=n_atoms-surface-core, core=core)
                expected = {layer: max(1, int(INITIAL[layer]*size)) for layer,size in sizes.items()}
                if e["episode_patience_after"] != EPISODE_PATIENCE[e["episode_kind_after"]]:
                    raise RuntimeError("Incorrect new episode patience")
                if e["post_visit_layer_patience"] != expected:
                    raise RuntimeError("Incorrect fixed layer patience after visit")
            if (e["episode_patience_before"] != EPISODE_PATIENCE[e["episode_kind_before"]]
                    or e["episode_stagnation_before"] != e["episode_patience_before"]):
                raise RuntimeError("Incorrect visit trigger")
            if e["action"] != "stopped" and (e["episode_best_after"] != e["energy_after"] or e["episode_stagnation_after"] != 0 or e["layer_stagnation_after"] != 0):
                raise RuntimeError("Episode reset failed")
        for layer in LAYERS:
            for k in ("attempts", "accepted", "neutral", "downhill", "accepted_uphill"):
                if sum(w["mode_layer_stats"][m][layer][k] for m in ("initial", "plateau")) != w["layer_stats"][layer][k]:
                    raise RuntimeError("Mode counts do not reconcile")
        if sum(e["meaningful_improvements"] for e in episodes) != len(w["episode_improvements"]):
            raise RuntimeError("Episode improvement count mismatch")
        if w["target_reached"] and w["target_transition"] is None:
            raise RuntimeError("Missing target transition")
    layers = layer_metrics(walkers)
    if sum(s["attempts"] for s in layers.values()) != attempts or sum(s["accepted"] for s in layers.values()) != accepted:
        raise RuntimeError("Layer totals do not match team totals")
    exchanges = exchange_metrics(walkers)
    if (exchanges["visits"] != diagnostics["total_home_visits"]
            or exchanges["random_restart"] != diagnostics["total_random_restarts"]
            or exchanges["adopt"] + exchanges["publish_adopt"] != diagnostics["total_adoptions"]):
        raise RuntimeError("Exchange totals do not match team totals")
    record = {
        "variant": variant, "global_patience": VARIANTS[variant][0],
        "adoption_patience": ADOPTION_PATIENCE, "episode_patience_by_kind": EPISODE_PATIENCE,
        "initial_patience_multipliers": INITIAL,
        "post_stagnation_patience_multipliers": VARIANTS[variant][1],
        "fixed_layer_patience": True,
        **{f"post_{layer}_multiplier": value for layer, value in VARIANTS[variant][1].items()},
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
    history = [(e, w["worker_id"]) for w in walkers for e in w["best_history"]]
    for name, threshold in (("competitor", COMPETITORS[n_atoms]), ("final_best", energy)):
        qualifying = [(e, wid) for e, wid in history if e["energy"] <= threshold + TOLERANCE]
        if qualifying:
            e, wid = min(qualifying, key=lambda x: x[0]["elapsed"])
            record[f"first_{name}_seconds"] = e["elapsed"]
            record[f"first_{name}_worker_iteration"] = e["iteration"]
            record[f"first_{name}_worker_id"] = wid
        else:
            record[f"first_{name}_seconds"] = None
            record[f"first_{name}_worker_iteration"] = None
            record[f"first_{name}_worker_id"] = None
    record["mode_layer_metrics"] = mode_metrics(walkers)
    record["patience_reference"] = "episode_best"
    record["phase_switches"] = sum(m["phase_switches"] for w in walkers for layers in w["mode_layer_stats"].values() for m in layers.values())
    np.save(directory / "best_coords.npy", coords)
    record["target_coordinate_archives"] = []
    for worker_id, arrays in coordinate_windows.items():
        name = f"target_worker_{worker_id+1:02d}_window.npz"
        np.savez_compressed(directory / name, **arrays)
        record["target_coordinate_archives"].append(name)
    write_json(directory / "team_summary.json", record)
    return record



def mode_metrics(walkers):
    """Pool per-mode/layer counts and pre-proposal drift, not worker averages."""
    result = {}
    for mode in ('initial', 'plateau'):
        result[mode] = {}
        for layer in LAYERS:
            entries = [w['mode_layer_stats'][mode][layer] for w in walkers]
            if not entries:
                continue
            pooled = {k: (max(e[k] for e in entries) if k == 'drift_max' else sum(e[k] for e in entries))
                      for k in entries[0]}
            count = pooled['attempts']
            for k in ('accepted', 'neutral', 'downhill', 'accepted_uphill', 'meaningful_records',
                      'within_1', 'within_3', 'within_5', 'within_10', 'episode_records', 'phase_switches'):
                pooled[k + '_rate'] = ratio(pooled[k], count)
            pooled['episode_mean_drift'] = ratio(pooled['episode_drift_sum'], count)
            pooled['mean_drift'] = ratio(pooled['drift_sum'], count)
            pooled['relaxation_seconds_per_attempt'] = ratio(pooled['relaxation_time'], count)
            result[mode][layer] = pooled
    return result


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
            "mode_layer_metrics": mode_metrics(workers),
        })
    return summaries


def scalar_fields(record):
    """Keep nested diagnostics in JSON and scalar summaries in CSV."""
    return {key: value for key, value in record.items() if not isinstance(value, (dict, list, tuple))}


def checkpoint(campaign, report, started):
    completed = [r for r in report['teams'] if r['status'] == 'completed']
    report['cluster_summary'] = summarise_clusters(completed, report['settings']['teams_per_cluster'])
    report['campaign_wall_seconds'] = perf_counter()-started
    write_json(campaign/'campaign_analysis.json', report)
    write_csv(campaign/'runs.csv', [scalar_fields(r) for r in report['teams']])
    write_csv(campaign/'cluster_summary.csv', [scalar_fields(r) for r in report['cluster_summary']])
    def workers():
        for r in completed:
            for w in r['diagnostics']['worker_summaries']:
                yield dict(n_atoms=r['n_atoms'], team_id=r['team_id'], worker_id=w['worker_id']), w
    write_csv(campaign/'workers.csv', [dict(meta, **{k:v for k,v in scalar_fields(w).items() if k != 'worker_id'}) for meta,w in workers()])
    write_csv(campaign/'home_visits.csv', [dict(meta, **{k:v for k,v in scalar_fields(e).items() if k != 'worker_id'}) for meta,w in workers() for e in w['home_visits']])
    write_csv(campaign/'episodes.csv', [dict(meta, **e) for meta,w in workers() for e in w['episodes']])
    write_csv(campaign/'by_mode_and_layer.csv', [dict(n_atoms=s['n_atoms'], mode=k, layer=l, **v)
        for s in report['cluster_summary'] for k,layers in s['mode_layer_metrics'].items() for l,v in layers.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=positive_int, default=os.cpu_count() or 1)
    parser.add_argument('--attempts-per-worker', type=positive_int, default=30000)
    parser.add_argument('--runs-per-cluster', type=positive_int, default=5)
    parser.add_argument('--clusters', nargs='+', type=int, choices=CLUSTERS, default=list(CLUSTERS))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output-root', type=Path, default=None)
    args = parser.parse_args()
    if len(set(args.clusters)) != len(args.clusters):
        parser.error('clusters must be unique')
    from . import parallel_LBH_v20 as parallel
    from .config import BHConfig
    helper_hash = hashlib.sha256(Path(LBH.__file__).read_bytes()).hexdigest()
    if helper_hash != '714e499eb6257958c0775e4247d542f08bdae9719d24004fcde7c0c2ad46528a':
        raise RuntimeError('Bundled frozen V13 helper differs from the original; reinstall LBH_v20_base.py')
    if parallel.ALGORITHM != 'asynchronous_cooperative_lbh_v20':
        raise RuntimeError('Wrong optimiser version')
    team_budget = args.workers * args.attempts_per_worker
    plan = [(n,i+1) for n in args.clusters for i in range(args.runs_per_cluster)]
    seeds = [team_seed(n,i) for n,i in plan]
    if len(set(seeds)) != len(seeds):
        parser.error('Seed ranges overlap')
    print(f'{len(plan)} teams | {args.workers} workers/team | {args.attempts_per_worker:,} attempts/worker | {len(plan)*team_budget:,} maximum attempts', flush=True)
    print('V20: initial/restart patience=2000, adoption patience=1000 (episode best), fixed multipliers=(1.5, 2, 1.5), all layers collective', flush=True)
    print('Master seeds:', {n:[team_seed(n,i+1) for i in range(args.runs_per_cluster)] for n in args.clusters}, flush=True)
    if args.dry_run:
        return
    root = args.output_root or Path(__file__).resolve().parents[4]/'basin_hopping_data'/'layered_basin_hopping'/'benchmarks'
    campaign = root/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_cooperative_v20_episode_patience')
    campaign.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    report = dict(schema_version=4, algorithm=parallel.ALGORITHM, status='running',
        settings=dict(clusters=args.clusters, workers=args.workers, attempts_per_worker=args.attempts_per_worker,
            teams_per_cluster=args.runs_per_cluster, team_budget=team_budget, planned_teams=len(plan),
            campaign_max_attempts=len(plan)*team_budget, global_patience=2000,
            adoption_patience=ADOPTION_PATIENCE, episode_patience_by_kind=EPISODE_PATIENCE, patience_reference='episode_best',
            initial_patience_multipliers=INITIAL, post_stagnation_patience_multipliers=VARIANTS['V20'][1],
            fixed_layer_patience=True,
            displacement_bounds=LBH.COLLECTIVE_DISPLACEMENT_BOUNDS, beta_shapes=LBH.COLLECTIVE_BETA_SHAPES,
            layer_betas=LBH.DEFAULT_LAYER_BETAS, min_improvement=LBH.MIN_IMPROVEMENT,
            restart_density=LBH.RESTART_DENSITY, restart_min_separation=LBH.RESTART_MIN_SEPARATION,
            surface_max_radial_cosine=LBH.SURFACE_MAX_RADIAL_COSINE,
            target_energies=TARGETS, target_tolerance=TOLERANCE, threads_per_worker=1,
            seed_offset=SEED_OFFSET, helper_sha256=helper_hash,
            parallel_sha256=hashlib.sha256(Path(parallel.__file__).read_bytes()).hexdigest(),
            execution_order=[dict(n_atoms=n, team_id=i, master_seed=team_seed(n,i)) for n,i in plan]),
        environment=dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, logical_cpu_count=os.cpu_count()),
        analysis_notes=['V19 collective search retained; initial/restart patience 2000, adoption patience 1000.',
            'Episode best resets on adoption and fresh restart; layer best resets at ordinary switches too.',
            'Fixed multipliers (1.5,2,1.5) throughout; initial/plateau labels are diagnostic only.',
            'Historical best is used for sharing, target detection and returning the solution.',
            'First three master seeds match V18/V19; two additional seeds per cluster. Changing worker count changes team budget and cooperation; not a controlled fixed-budget comparison.',
            'Best history records exact historical updates; first competitor/final-best milestones use 1e-5 tolerance.',
            'Target windows contain at most 100 proposals. Initial/restart relaxations are extra work; exchange order is schedule-dependent.'], teams=[])
    print(f'Campaign: {campaign}', flush=True)
    checkpoint(campaign, report, started)
    for n,i in plan:
        print(f'START V20 LJ{n} | team {i}/{args.runs_per_cluster}', flush=True)
        try:
            r = run_team(parallel, BHConfig, campaign, n, i, args.workers, args.attempts_per_worker, 'V20')
        except BaseException as error:
            report['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            report['teams'].append(dict(n_atoms=n,team_id=i,master_seed=team_seed(n,i),status=report['status'],error=repr(error)))
            checkpoint(campaign, report, started)
            raise
        report['teams'].append(r)
        checkpoint(campaign, report, started)
        print(f"[{len(report['teams'])}/{len(plan)}] V20 LJ{n} team {i} | {'HIT' if r['target_reached'] else 'BUDGET'} | "
              f"{r['attempts']:,} attempts | E={r['best_energy']:.8f} | {r['wall_seconds']:.2f}s | "
              f"visits={r['home_visits']} | adoptions={r['adoptions']} | restarts={r['random_restarts']}", flush=True)
    report['status'] = 'completed'
    checkpoint(campaign, report, started)
    print(f'Finished: {campaign}\nUpload campaign_analysis.json and any successful target_worker_*_window.npz archives.', flush=True)

if __name__ == '__main__':
    main()
