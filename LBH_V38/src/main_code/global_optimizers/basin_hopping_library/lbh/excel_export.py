"""Consolidate completed LBH runs into one analysis-ready, local Excel CSV.

Usage: python -m ...lbh.excel_export PATH_TO_CAMPAIGN
No optimisation is run. Existing independent campaign folders with full raw
proposal CSVs are supported. Coordinate-dependent fields are blank if absent.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import islice
from pathlib import Path
import math
import numpy as np

SCHEMA = 1
EXCEL_ROWS = 1_048_575  # Header consumes one worksheet row.
RETURN_TOL = .1  # Reduced length units; after rigid alignment.
GAP_LIMITS = (.01, .1, .5, 1, 2, 3, 5, 10, 20, 50)
META = """schema_version campaign_id experiment n_atoms run_kind communication team_id worker_id run_id seed master_seed initial_seed seed_spawn_key
budget_per_run run_attempts run_elapsed_seconds team_wall_seconds campaign_search_wall_seconds run_final_best_energy team_final_best_energy
target_energy reference_energy min_improvement layer_count surface_fraction split_intermediate neighbor_cutoff core_radius
surface_max_radial_cosine configured_global_patience layer_multiplier magnitude_lower magnitude_upper magnitude_alpha magnitude_beta
magnitude_config_mean stop_at_target run_stop_reason""".split()
RAW = """iteration episode episode_kind phase layer beta phase_patience global_patience phase_age episode_age n_perturbed_atoms
n_surface n_outer_intermediate n_inner_intermediate n_intermediate n_core
energy_before candidate_energy energy_after delta_energy accepted energy_direction acceptance_probability acceptance_uniform
phase_best_before phase_best_after phase_anchor_before phase_anchor_after episode_best_before episode_best_after
episode_anchor_before episode_anchor_after best_before best_after phase_improved episode_improved historical_improved
phase_stagnation_before phase_stagnation_after global_stagnation_before global_stagnation_after
gap_to_historical_best_before gap_to_episode_best_before magnitude_mean magnitude_std magnitude_min magnitude_max magnitude_rms
radial_cosine_mean inward_fraction radial_cosine_count perturbation_seconds local_optimizer_seconds energy_evaluation_seconds
classification_seconds elapsed_seconds action_after mode home_visits""".split()
DERIVED = """record_type is_proposal is_run_start is_run_end is_episode_start is_episode_end
is_random_restart is_adoption episode_start_iteration episode_start_seconds episode_elapsed_seconds
iteration_seconds event_seconds generation_seconds exchange_seconds
gap_to_global_min_before gap_to_global_min_after gap_to_reference_before gap_to_reference_after
gap_to_final_best_before gap_to_final_best_after global_min_gap_bucket episode_gap_bucket final_best_gap_bucket
phase_stagnation_fraction episode_stagnation_fraction repeated_trial_energy new_accepted_energy accepted_uphill accepted_downhill
accepted_neutral nonneutral_accepted phase_improvement_size episode_improvement_size historical_improvement_size
run_first_target run_first_reference run_first_final_best episode_first_target episode_first_reference episode_first_final_best
collective_displacement cluster_perturbation_rms candidate_relaxed_rmsd accepted_relaxed_rmsd
moved_atoms_return_fraction contact_changed_atom_fraction accepted_contact_changed_atom_fraction
rmsd_to_episode_best_before layer_changes layer_change_fraction structural_data_available""".split()
FIELDS = META + RAW + DERIVED
assert len(FIELDS) == len(set(FIELDS))


def read_json(path):
    return json.loads(path.read_text())


def f(row, key, default=None):
    value = row.get(key)
    return default if value in ("", None) else float(value)


def integer(row, key, default=0):
    value = row.get(key)
    if value in ("", None):
        return default
    if isinstance(value, bool) or value in ("True", "False"):
        return int(value is True or value == "True")
    return int(value)


def gap(energy, reference):
    return None if energy is None or reference is None else energy-reference


def bucket(value):
    if value is None:
        return None
    return next((f"<= {x:g}" for x in GAP_LIMITS if max(0., value) <= x), "> 50")


class EnergyHistory:
    """Exact tolerance-based recurrence test using extrema of adjacent bins."""
    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.seen = {}

    def add(self, energy):
        k = int(energy//self.tolerance)
        repeated = any(abs(energy-e) <= self.tolerance
                       for j in (k-1, k, k+1) for e in self.seen.get(j, ()))
        if k not in self.seen:
            self.seen[k] = (energy, energy)
        else:
            lo, hi = self.seen[k]
            self.seen[k] = (min(lo, energy), max(hi, energy))
        return int(repeated)


def aligned_displacements(reference, trial):
    """Batched proper-rotation Kabsch alignment, retaining atom identities."""
    x = reference - reference.mean(axis=1, keepdims=True)
    y = trial - trial.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.swapaxes(y,1,2) @ x)
    u[:,:,-1] *= np.linalg.det(u @ vt)[:,None]
    return np.linalg.norm(y @ (u @ vt) - x, axis=2)


def coordinates_metrics(before, perturbed, relaxed, membership, after_membership, rows, order, cutoff, episode_refs):
    """Vectorised over small batches, bounded pair-distance memory."""
    n = before.shape[1]
    i, j = np.triu_indices(n,1)
    results = []
    for lo in range(0,len(rows),32):
        hi = min(lo+32,len(rows))
        x, y, z = before[lo:hi], perturbed[lo:hi], relaxed[lo:hi]
        accepted = np.array([integer(r,"accepted") for r in rows[lo:hi]], dtype=bool)
        moved = membership[lo:hi] == np.array([order.index(r["layer"]) for r in rows[lo:hi]])[:,None]
        disp = aligned_displacements(x,z)
        rms = np.sqrt(np.mean(disp**2,axis=1))
        perturb = np.sqrt(np.sum((y-x)**2,axis=(1,2)))
        compare = aligned_displacements(episode_refs[lo:hi],x)
        d1, d2 = x[:,i]-x[:,j], z[:,i]-z[:,j]
        changed = (np.einsum("...i,...i->...",d1,d1)<cutoff**2) != (np.einsum("...i,...i->...",d2,d2)<cutoff**2)
        for k,r in enumerate(rows[lo:hi]):
            changed_atoms = np.unique(np.r_[i[changed[k]],j[changed[k]]])
            contact = len(changed_atoms)/n
            layer_changes = None if after_membership is None else int(np.count_nonzero(membership[lo+k]!=after_membership[lo+k]))
            results.append(dict(collective_displacement=float(perturb[k]), cluster_perturbation_rms=float(perturb[k]/np.sqrt(n)),
                candidate_relaxed_rmsd=float(rms[k]), accepted_relaxed_rmsd=float(rms[k]) if accepted[k] else 0.,
                moved_atoms_return_fraction=float(np.mean(disp[k,moved[k]]<=RETURN_TOL)),
                contact_changed_atom_fraction=contact, accepted_contact_changed_atom_fraction=contact if accepted[k] else 0.,
                rmsd_to_episode_best_before=float(np.sqrt(np.mean(compare[k]**2))),
                layer_changes=layer_changes, layer_change_fraction=None if layer_changes is None else layer_changes/n,
                structural_data_available=1))
    return results


def proposals(directory, config, order, expected):
    """Join raw rows to chunks in recorded iteration order. No trajectories loaded in full."""
    path = directory/"perturbations.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Full proposal log missing: {path}. Export from the original local campaign folder.")
    chunks = sorted(directory.glob("trace_*.npz"))
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not chunks:
            for count,row in enumerate(reader,1):
                if int(row["iteration"]) != count:
                    raise ValueError(f"{path}: nonconsecutive proposal iterations")
                yield dict(row,structural_data_available=0)
            if locals().get("count",0) != expected:
                raise ValueError(f"{path}: proposal count differs from summary")
            return
        count, episode, episode_coords = 0, None, None
        for file in chunks:
            with np.load(file) as trace:
                before, perturbed, relaxed = (trace[k] for k in ("before","perturbed","relaxed"))
                membership, iterations = trace["membership"], trace["iteration"]
                rows = list(islice(reader,len(iterations)))
                if len(rows)!=len(iterations) or any(int(r["iteration"])!=count+k+1 or int(r["iteration"])!=it for k,(r,it) in enumerate(zip(rows,iterations))):
                    raise ValueError(f"{file}: trace and proposal CSV disagree")
                refs = np.empty_like(before)
                after = trace["membership_after"] if "membership_after" in trace else membership.copy()
                for k,r in enumerate(rows):
                    if r["episode"]!=episode:
                        episode, episode_coords = r["episode"], before[k].copy()
                    refs[k] = episode_coords
                    if integer(r,"accepted") and f(r,"episode_best_after") < f(r,"episode_best_before"):
                        episode_coords = relaxed[k].copy()
                    if "membership_after" not in trace and integer(r,"accepted"):
                        # Earlier versions did not store the after-labels. The next
                        # pre-labels are exact except at chunk/episode boundaries.
                        if k+1<len(rows) and rows[k+1]["episode"]==episode:
                            after[k] = membership[k+1]
                        else:
                            from .layers import classify_layers
                            _,layers=classify_layers(relaxed[k],config["neighbor_cutoff"],config["core_radius"],
                                config["surface_cn_less_than"],surface_fraction=config.get("surface_fraction"),
                                split_intermediate=config.get("split_intermediate",False))
                            for idx,name in enumerate(order):
                                after[k,layers[name]]=idx
                for r,metric in zip(rows,coordinates_metrics(before,perturbed,relaxed,membership,after,rows,order,config["neighbor_cutoff"],refs)):
                    yield dict(r,**metric)
                count += len(rows)
        if next(reader,None) is not None or count!=expected:
            raise ValueError(f"{path}: coordinate trace is incomplete")


def independent_sources(campaign):
    config=read_json(campaign/"preset.json")
    wall=read_json(campaign/"campaign_runtime.json")["search_wall_seconds"]
    for k,d in enumerate(sorted(campaign.glob("run_*"))):
        if not (d/"run_summary.json").is_file():
            raise ValueError(f"Incomplete run {d}")
        s=read_json(d/"run_summary.json")
        with (d/"restarts.csv").open(newline="") as file:
            events=[dict(record_type=r["kind"],iteration=int(r["iteration"]),elapsed_seconds=float(r["elapsed"]),
                         energy_after=float(r["energy"]),generation_seconds=f(r,"generation_seconds"),
                         local_optimizer_seconds=f(r,"relaxation_seconds"),energy_evaluation_seconds=f(r,"energy_seconds"))
                    for r in csv.DictReader(file)]
        meta=dict(run_kind="standalone",communication="independent",team_id=None,worker_id=k,seed=s["seed"],master_seed=None,team_final_best_energy=None,
                  initial_seed=None,seed_spawn_key=None,budget_per_run=s["budget"],run_attempts=s["attempts"],
                  run_elapsed_seconds=s["elapsed_seconds"],team_wall_seconds=None,campaign_search_wall_seconds=wall,
                  run_final_best_energy=s["best_energy"],run_stop_reason=s["stop_reason"])
        yield d,config,meta,events


def team_sources(campaign):
    report=read_json(campaign/"campaign_analysis.json")
    settings=report["settings"]
    if report["status"]!="completed":
        raise ValueError("Team campaign must be completed before export.")
    for t in report["teams"]:
        n,i,seed=t["n_atoms"],t["team_id"],t["master_seed"]
        config=dict(settings["base_snapshot"],experiment=settings["experiment"],n_atoms=n,
                    target=settings["target_energies"][str(n)],reference_energy=settings["competitor_energies"][str(n)],stop_at_target=True)
        for w in t["diagnostics"]["worker_summaries"]:
            k=w["worker_id"]
            d=campaign/f"LJ{n}"/f"team_{i:02d}_seed_{seed}"/f"worker_{k:02d}"
            if not (d/"perturbations.csv").is_file():
                raise FileNotFoundError(f"Full worker proposal log missing: {d}. Older team campaigns did not save full traces.")
            start=w["best_history"][0]
            events=[dict(record_type="initial",iteration=0,elapsed_seconds=start["elapsed"],energy_after=w["initial_energy"])]
            for event in w["home_visits"]:
                if event["action"]=="stopped":
                    continue
                events.append(dict(record_type="random_restart" if event["action"]=="random_restart" else "adoption",
                    iteration=event["iteration"], elapsed_seconds=event["elapsed_after"],energy_after=event["energy_after"],
                    generation_seconds=event["restart_generation_time"],local_optimizer_seconds=event["restart_relaxation_time"],
                    exchange_seconds=event["exchange_time"]))
            meta=dict(run_kind="team",communication=settings["communication"],team_final_best_energy=t["best_energy"],team_id=i,worker_id=k,seed=w["initial_seed"],master_seed=seed,
                      initial_seed=w["initial_seed"],seed_spawn_key=".".join(map(str,w["seed_spawn_key"])),
                      budget_per_run=w["budget"],run_attempts=w["attempts"],run_elapsed_seconds=w["elapsed"],
                      team_wall_seconds=t["wall_seconds"],campaign_search_wall_seconds=report["campaign_wall_seconds"],
                      run_final_best_energy=w["best_energy"],run_stop_reason=w["episodes"][-1]["reason"])
            yield d,config,meta,events


def export_rows(campaign, directory, config, meta, events):
    from .layers import layer_order
    order=layer_order(config.get("split_intermediate",False))
    tolerance=config["min_improvement"]
    target,reference,final=config["target"],config.get("reference_energy"),meta["run_final_best_energy"]
    meta=dict(meta, schema_version=SCHEMA,campaign_id=campaign.name,experiment=config["experiment"],
              n_atoms=config["n_atoms"],run_id=f"{campaign.name}/LJ{config['n_atoms']}/T{meta['team_id']}/W{meta['worker_id']}",
              target_energy=target,reference_energy=reference,min_improvement=tolerance,layer_count=len(order),
              surface_fraction=config.get("surface_fraction"),split_intermediate=int(config.get("split_intermediate",False)),
              neighbor_cutoff=config["neighbor_cutoff"],core_radius=config["core_radius"],
              surface_max_radial_cosine=config["surface_max_radial_cosine"],
              configured_global_patience=config["global_patience"],stop_at_target=int(config["stop_at_target"]))
    if not events or events[0]["record_type"]!="initial":
        raise ValueError(f"{directory}: missing initialization record")
    trial_seen,accepted_seen=EnergyHistory(tolerance),EnergyHistory(tolerance)
    hit_run,hit_episode={},{}
    thresholds={"target":target,"reference":reference,"final_best":final}
    ep=0;ep_start_it=0;ep_start_time=0.;ep_kind=None;prev_time=None;previous_energy=None;historical=None

    def enrich(r,is_proposal):
        nonlocal ep,ep_start_it,ep_start_time,ep_kind,prev_time,previous_energy,historical,hit_episode
        r=dict(r);r.update(meta)
        it=integer(r,"iteration")
        elapsed=f(r,"elapsed_seconds")
        if elapsed is None or prev_time is not None and elapsed < prev_time-1e-8:
            raise ValueError(f"{directory}: invalid elapsed time at iteration {it}")
        kind="proposal" if is_proposal else r["record_type"]
        energy=f(r,"energy_after")
        dt=None if prev_time is None else max(0.,elapsed-prev_time)
        if not is_proposal:
            ep+=1;ep_start_it=it;ep_start_time=elapsed;ep_kind=kind;hit_episode={}
            old=historical
            historical=energy if old is None else min(old,energy)
            accepted_seen.add(energy)
            r.update(episode=ep,energy_before=previous_energy,best_before=old,best_after=historical,
                     episode_best_after=energy,episode_age=0)
        else:
            if int(r["episode"])!=ep:
                raise ValueError(f"{directory}: episode numbering differs at {it}")
            historical=f(r,"best_after")
            layer=r["layer"];m=config["magnitude_distributions"][layer]
            accepted=integer(r,"accepted")
            direction=r["energy_direction"]
            r.update(layer_multiplier=config["layer_multipliers"][layer],magnitude_lower=m["lower"],magnitude_upper=m["upper"],
                magnitude_alpha=m["alpha"],magnitude_beta=m["beta"],
                magnitude_config_mean=m["lower"]+(m["upper"]-m["lower"])*m["alpha"]/(m["alpha"]+m["beta"]),
                repeated_trial_energy=trial_seen.add(f(r,"candidate_energy")),
                new_accepted_energy=(1-accepted_seen.add(energy)) if accepted else 0,
                accepted_uphill=int(accepted and direction=="uphill"),accepted_downhill=int(accepted and direction=="downhill"),
                accepted_neutral=int(accepted and direction=="neutral"),nonneutral_accepted=int(accepted and direction!="neutral"),
                phase_stagnation_fraction=f(r,"phase_stagnation_before")/f(r,"phase_patience"),
                episode_stagnation_fraction=f(r,"global_stagnation_before")/f(r,"global_patience"))
            if not r.get("structural_data_available"):
                collective=f(r,"magnitude_rms")
                if collective is not None:
                    r["collective_displacement"]=collective*math.sqrt(int(r["n_perturbed_atoms"]))
                    r["cluster_perturbation_rms"]=r["collective_displacement"]/math.sqrt(config["n_atoms"])
        r.update(record_type=kind,is_proposal=int(is_proposal),is_run_start=int(kind=="initial"),is_run_end=0,
                 is_episode_start=int(not is_proposal),is_episode_end=0,is_random_restart=int(kind=="random_restart"),
                 is_adoption=int(kind=="adoption"),episode_kind=ep_kind,episode_start_iteration=ep_start_it,episode_start_seconds=ep_start_time,
                 episode_elapsed_seconds=elapsed-ep_start_time,iteration_seconds=dt if is_proposal else None,
                 event_seconds=(elapsed if prev_time is None else dt) if not is_proposal else None)
        for label,ref in (("global_min",target),("reference",reference),("final_best",final)):
            for position in ("before","after"):
                r[f"gap_to_{label}_{position}"]=gap(f(r,"energy_"+position),ref)
        r.update(global_min_gap_bucket=bucket(r["gap_to_global_min_before"]),
                 episode_gap_bucket=bucket(f(r,"gap_to_episode_best_before")),final_best_gap_bucket=bucket(r["gap_to_final_best_before"]))
        for label,stem in (("phase","phase_best"),("episode","episode_best"),("historical","best")):
            before,after=f(r,stem+"_before"),f(r,stem+"_after")
            r[label+"_improvement_size"]=None if before is None or after is None else max(0.,before-after)
        for label,ref in thresholds.items():
            for kind2,seen in (("run",hit_run),("episode",hit_episode)):
                reached=ref is not None and energy<=ref+tolerance
                r[f"{kind2}_first_{label}"]=None if ref is None else int(reached and not seen.get(label,False))
                seen[label]=bool(reached or seen.get(label,False))
        prev_time=elapsed;previous_energy=energy
        return r

    # A one-row delay marks phase boundaries and run/episode end without extra rows or scans.
    def raw_rows():
        idx=1
        yield enrich(events[0],False)
        for row in proposals(directory,config,order,meta["run_attempts"]):
            yield enrich(row,True)
            while idx<len(events) and events[idx]["iteration"]==int(row["iteration"]):
                yield enrich(events[idx],False)
                idx+=1
        if idx!=len(events):
            raise ValueError(f"{directory}: restart/adoption record does not match proposals")
    prev=None
    for row in raw_rows():
        if prev is not None:
            if row["is_episode_start"]:
                prev["is_episode_end"]=1
                if prev["is_proposal"]:prev["action_after"]=row["record_type"]
            elif prev["is_proposal"] and not prev.get("action_after"):
                prev["action_after"]="layer_switch" if prev["phase"]!=row["phase"] else "continue"
            yield prev
        prev=row
    prev.update(is_episode_end=1,is_run_end=1)
    if prev["is_proposal"] and not prev.get("action_after"):
        prev["action_after"]=meta["run_stop_reason"]
    yield prev


def split_excel_csv(dest, groups):
    """Make Excel-sized files without separating any team's workers."""
    if max(groups.values()) > EXCEL_ROWS:
        print("A single team/run exceeds Excel's row limit. Use a tool that supports more rows.",flush=True)
        return
    parts=[]
    with dest.open(newline="", encoding="utf-8-sig") as file:
        reader=csv.reader(file);header=next(reader)
        out=None
        used=0
        try:
            for count in groups.values():
                if out is None or used+count>EXCEL_ROWS:
                    if out is not None:out.close()
                    part=dest.with_name(f"excel_input_part_{len(parts)+1:03d}.csv")
                    out=part.open("w",newline="",encoding="utf-8-sig")
                    writer=csv.writer(out);writer.writerow(header)
                    parts.append(part);used=0
                writer.writerows(islice(reader,count))
                used+=count
        finally:
            if out is not None:out.close()
    print(f"Created {len(parts)} Excel-sized CSV parts; each contains complete teams/runs.",flush=True)


def export_campaign(campaign):
    campaign=Path(campaign).resolve()
    sources=independent_sources(campaign) if (campaign/"preset.json").is_file() else team_sources(campaign)
    dest=campaign/"excel_input.csv";tmp=dest.with_suffix(".tmp")
    nrows=nproposals=nruns=0
    groups={}
    try:
        with tmp.open("w",newline="",encoding="utf-8-sig") as file:
            writer=csv.DictWriter(file,fieldnames=FIELDS,extrasaction="ignore")
            writer.writeheader()
            for directory,config,meta,events in sources:
                nruns+=1
                group=(config["n_atoms"],meta["team_id"]) if meta["team_id"] is not None else (config["n_atoms"],None,meta["worker_id"])
                for row in export_rows(campaign,directory,config,meta,events):
                    writer.writerow(row);nrows+=1;nproposals+=row["is_proposal"]
                    groups[group]=groups.get(group,0)+1
        if not nruns:raise ValueError("No completed runs found.")
        tmp.replace(dest)
    finally:
        if tmp.exists():tmp.unlink()
    print(f"Excel input: {dest} ({nproposals:,} proposals, {nrows:,} rows including events)",flush=True)
    for part in campaign.glob("excel_input_part_*.csv"):
        part.unlink()
    if nrows>EXCEL_ROWS:
        print("WARNING: exceeds one Excel worksheet; the full CSV is retained.",flush=True)
        split_excel_csv(dest,groups)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    export_campaign(parser.parse_args().campaign)
