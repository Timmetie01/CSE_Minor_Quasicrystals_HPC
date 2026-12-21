"""Summarise independent LBH runs from their on-disk proposal and event logs.

A run contributes at most one target hit. An episode is one interval between
random starts. A phase is one visit to a layer. Rows labelled ALL pool
proposals across runs and should be excluded when summing per-run rows.

Analysis reads completed walker outputs after the search timer has stopped.
It can be repeated from the original directory without running the optimiser.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import zipfile

import numpy as np

from .engine import write_json

GAPS = (0.01,0.1,0.5,1.,2.,3.,5.,10.,20.,50.)


def gap_bin(gap):
    """Return the first inclusive upper-bound label for a nonnegative energy gap.

    Values below zero are assigned to the smallest bin. Values over 50 share
    an overflow bin. The labels describe disjoint intervals.
    """
    gap=max(0.,gap)
    for bound in GAPS:
        if gap <= bound:
            return f"<= {bound:g}"
    return "> 50"


def fraction_bin(value):
    """Map a stagnation-to-patience ratio to a zero-based quintile, clamped to 0–4."""
    return min(4,max(0,int(value*5)))


def empty():
    """Create independent counters and sums for one diagnostic group."""
    return dict(attempts=0,accepted=0,downhill=0,uphill=0,neutral=0,
                accepted_downhill=0,accepted_uphill=0,accepted_neutral=0,
                phase_records=0,episode_records=0,historical_records=0,
                repeated_trial_energy=0,perturbation_seconds=0.,optimizer_seconds=0.,
                energy_seconds=0.,classification_seconds=0.,delta_energy_sum=0.,
                magnitude_mean_sum=0.)


def update(cell,r,revisit):
    """Accumulate a single proposal in a diagnostic group in place.

    :param cell: Mutable counters from empty().
    :param r: One row read from perturbations.csv.
    :param revisit: One if the candidate energy matches an earlier trial within
        tolerance in the same run, otherwise zero. Rejected trials count too.
    """
    accepted=int(r["accepted"])
    direction=r["energy_direction"]
    cell["attempts"] += 1
    cell["accepted"] += accepted
    cell[direction] += 1
    cell["accepted_"+direction] += accepted
    cell["phase_records"] += int(r["phase_improved"])
    cell["episode_records"] += int(r["episode_improved"])
    cell["historical_records"] += int(r["historical_improved"])
    cell["repeated_trial_energy"] += revisit
    for field,col in [("perturbation_seconds","perturbation_seconds"),("optimizer_seconds","local_optimizer_seconds"),
                      ("energy_seconds","energy_evaluation_seconds"),("classification_seconds","classification_seconds"),
                      ("delta_energy_sum","delta_energy"),("magnitude_mean_sum","magnitude_mean")]:
        cell[field] += float(r[col])


def finish(cell):
    """Return totals, rates and timing for a group with at least one proposal.

    :param cell: Counters accumulated by update().
    :return: A new mapping. Acceptance and repeat rates divide by attempts.
        Record rates use 1,000 attempts. Measured seconds sum perturbation,
        optimisation, energy evaluation and classification time across workers.
    """
    n=cell["attempts"]
    return dict(cell,acceptance_rate=cell["accepted"]/n,repeat_energy_rate=cell["repeated_trial_energy"]/n,
                mean_delta_energy=cell["delta_energy_sum"]/n,
                mean_proposal_magnitude=cell["magnitude_mean_sum"]/n,
                episode_records_per_1000=1000*cell["episode_records"]/n,
                historical_records_per_1000=1000*cell["historical_records"]/n,
                measured_seconds=sum(cell[k] for k in ("perturbation_seconds","optimizer_seconds","energy_seconds","classification_seconds")))


def save_csv(path, rows):
    """Write homogeneous row dictionaries to path, deriving columns from the first row.

    If rows is empty, leave the destination untouched.
    """
    if not rows:
        return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def review(campaign, bundle=True, full_bundle=False):
    """Build diagnostic tables, first-passage statistics and optional archives.

    :param campaign: Directory containing independent run folders and raw logs.
    :param bundle: Write analysis_bundle.zip with summaries, best coordinates,
        histories and tables. Raw proposal CSVs and trace chunks are excluded.
    :param full_bundle: Also request full_analysis_bundle.zip with proposal
        CSVs. Coordinate chunks remain in the original run folders.
    :return: Dictionary saved as campaign_analysis.json. The success fraction
        uses completed walkers. Target timing statistics include successful
        walkers only and are None when there are no hits.
    :raises ValueError: If no complete run exists or row counts disagree with
        a summary or coordinate trace.
    :raises FileNotFoundError: If required raw logs are missing.

    Convergence rows use the best energy available at each checkpoint.
    record_elapsed_seconds is the timestamp of that record. Random starts
    can also set records. Episode diagnostics compare each episode with the
    walker's final best and the optional reference energy.
    """
    campaign=Path(campaign)
    preset_path=campaign/"preset.json"
    config=json.loads(preset_path.read_text()) if preset_path.is_file() else {}
    convergence_every=config.get("convergence_every",1000)
    reference_energy=config.get("reference_energy")
    convergence=[]
    episode_diagnostics=[]
    summaries=[]
    tables={key:defaultdict(empty) for key in ("layer","gap","phase_progress","episode_progress","magnitude","episode_layer")}
    all_runs=[]
    atom_hist=defaultdict(int)
    for run in sorted(campaign.glob("run_*")):
        if not (run/"run_summary.json").is_file():
            continue
        summary=json.loads((run/"run_summary.json").read_text())
        summaries.append(summary)
        order=tuple(summary.get("layer_order", ("surface","intermediate","core")))
        final=summary["best_energy"]
        tolerance=summary["min_improvement"]
        # Fixed-width index, checking adjacent bins to avoid boundary artifacts.
        # Only a recurrence in candidate energy, not a proof of same geometry.
        seen=defaultdict(list)
        count=0
        proposal_types=[]
        with (run/"perturbations.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                count+=1
                layer=r["layer"]
                proposal_types.append((layer, int(r["accepted"]), r["energy_direction"], int(r["episode_improved"]), int(r["historical_improved"])))
                energy=float(r["candidate_energy"])
                key=int(energy//tolerance)
                revisit=int(any(abs(energy-e)<=tolerance for k in (key-1,key,key+1) for e in seen.get(k,())))
                # Store all observed extrema within a bin. Same-bin values differ by <=tol;
                # extrema suffice to answer a tolerance query in adjacent bins.
                if not seen[key]:
                    seen[key]=[energy,energy]
                else:
                    seen[key][0]=min(seen[key][0],energy)
                    seen[key][1]=max(seen[key][1],energy)
                for rid in (run.name,"ALL"):
                    keys={
                        "layer": [(rid,layer)],
                        "gap": [(rid,layer,reference,gap_bin(value)) for reference,value in (
                            ("historical_best_at_time",float(r["gap_to_historical_best_before"])),
                            ("episode_best_at_time",float(r["gap_to_episode_best_before"])),
                            ("final_best",float(r["energy_before"])-final))],
                        "phase_progress": [(rid,layer,fraction_bin(int(r["phase_stagnation_before"])/int(r["phase_patience"])))],
                        "episode_progress": [(rid,layer,fraction_bin(int(r["global_stagnation_before"])/int(r["global_patience"])))],
                        "magnitude": [(rid,layer,int(float(r["magnitude_mean"])/.05))],
                        "episode_layer": [(rid,r["episode"],layer)],
                    }
                    # Keep episode numbers local to a walker to avoid merging unrelated starts.
                    if rid=="ALL":
                        keys.pop("episode_layer")
                    for table,values in keys.items():
                        for k in values:
                            update(tables[table][k],r,revisit)
        if count!=summary["attempts"]:
            raise ValueError(f"{run.name}: CSV count does not match summary")
        # Exact record history includes initialization and restart relaxations.
        # At a checkpoint, include all records at that iteration, including a restart.
        with (run/"best_history.csv").open(newline="") as stream:
            history=list(csv.DictReader(stream))
        checkpoints=sorted(set(range(0,count+1,convergence_every)) | {count})
        first_final=next(r for r in history if float(r["energy"]) <= final+tolerance)
        first_reference=next((r for r in history if reference_energy is not None
                              and float(r["energy"]) <= reference_energy+tolerance),None)
        index=0
        for checkpoint in checkpoints:
            while index+1<len(history) and int(history[index+1]["iteration"])<=checkpoint:
                index+=1
            r=history[index]
            convergence.append(dict(run=run.name,seed=summary["seed"],iteration=checkpoint,
                                    best_energy=float(r["energy"]),record_elapsed_seconds=float(r["elapsed"])))
        with (run/"episodes.csv").open(newline="") as stream:
            episodes=list(csv.DictReader(stream))
        for ep in episodes:
            episode_diagnostics.append(dict(run=run.name, **ep,
                improvement=float(ep["start_energy"])-float(ep["best_energy"]),
                reached_final_within_tolerance=int(float(ep["best_energy"])<=final+tolerance),
                reached_reference=(None if reference_energy is None else
                                   int(float(ep["best_energy"])<=reference_energy+tolerance))))
        # Histograms of every individual moved atom, conditional on the
        # whole proposal outcome. Use full-precision chunks already captured
        # during the search; this work runs AFTER search timing.
        if summary["coordinates"]:
            seen_iterations=0
            for path in sorted(run.glob("trace_*.npz")):
                with np.load(path) as trace:
                    iteration=trace["iteration"]
                    before=trace["before"]
                    displacement=trace["perturbed"]-before
                    radial=before-before.mean(axis=1,keepdims=True)
                    membership=trace["membership"]
                    for j,it in enumerate(iteration):
                        if int(it)!=seen_iterations+1:
                            raise ValueError(f"{run.name}: coordinate iterations out of sequence")
                        layer,accepted,direction,episode_record,historical_record=proposal_types[int(it)-1]
                        mask=membership[j]==order.index(layer)
                        v=displacement[j,mask]
                        r=radial[j,mask]
                        m=np.linalg.norm(v,axis=1)
                        denominator=m*np.linalg.norm(r,axis=1)
                        valid=denominator>0
                        cos=np.clip(np.sum(v[valid]*r[valid],axis=1)/denominator[valid],-1,1)
                        for metric,bins in (("magnitude",np.floor(m/.05).astype(int)),
                                            ("radial_cosine",np.minimum(19,np.floor((cos+1)/.1).astype(int)))):
                            distinct,counts=np.unique(bins,return_counts=True)
                            for b,n in zip(distinct,counts):
                                for rid in (run.name,"ALL"):
                                    atom_hist[(rid,layer,accepted,direction,episode_record,historical_record,metric,int(b))]+=int(n)
                        seen_iterations+=1
            if seen_iterations!=summary["attempts"]:
                raise ValueError(f"{run.name}: coordinate trace count does not match CSV")
        row={k:summary[k] for k in ("seed","budget","attempts","accepted","success","best_energy",
              "best_iteration","best_seconds","elapsed_seconds","random_restarts","local_relaxations")}
        row["run"]=run.name
        row["first_final_best_iteration"]=int(first_final["iteration"])
        row["first_final_best_seconds"]=float(first_final["elapsed"])
        row["first_reference_iteration"]=int(first_reference["iteration"]) if first_reference else None
        row["first_reference_seconds"]=float(first_reference["elapsed"]) if first_reference else None
        row["target_energy"]=summary["target"]
        row["target_gap"]=final-summary["target"] if summary["target"] is not None else None
        row["proposals_after_first_final_best"]=count-int(first_final["iteration"])
        row["first_target_iteration"]=summary["first_target"]["iteration"] if summary["first_target"] else None
        row["first_target_seconds"]=summary["first_target"]["elapsed"] if summary["first_target"] else None
        row.update({f"time_{k}":v for k,v in summary["timing_seconds"].items()})
        all_runs.append(row)
    if not summaries:
        raise ValueError("No complete runs")
    columns={"layer":("run","layer"),"gap":("run","layer","reference","gap_bin"),
             "phase_progress":("run","layer","stagnation_quintile"),"episode_progress":("run","layer","stagnation_quintile"),
             "magnitude":("run","layer","mean_magnitude_bin_0p05"),"episode_layer":("run","episode","layer")}
    for name,table in tables.items():
        save_csv(campaign/f"by_{name}.csv",[dict(zip(columns[name],k),**finish(v)) for k,v in sorted(table.items())])
    save_csv(campaign/"runs.csv",all_runs)
    save_csv(campaign/"convergence.csv",convergence)
    save_csv(campaign/"episode_diagnostics.csv",episode_diagnostics)
    save_csv(campaign/"by_atom_draw.csv",[
        dict(zip(("run","layer","proposal_accepted","proposal_direction","episode_record","historical_record","metric","bin"),key),count=count)
        for key,count in sorted(atom_hist.items())])
    # Use one first passage per successful walker. Repeated visits to the
    # same minimum cannot increase the success count.
    times=[s["first_target"]["elapsed"] for s in summaries if s["success"]]
    runtime_path=campaign/"campaign_runtime.json"
    wall=json.loads(runtime_path.read_text())["search_wall_seconds"] if runtime_path.is_file() else None
    total=sum(s["attempts"] for s in summaries)
    reference_hits=[r["first_reference_iteration"] for r in all_runs if r["first_reference_iteration"] is not None]
    report=dict(reference_energy=reference_energy,reference_hits=len(reference_hits),
                median_proposals_to_reference_on_hit=median(reference_hits) if reference_hits else None,
                median_first_final_best_iteration=median(r["first_final_best_iteration"] for r in all_runs),
                proposals_after_first_final_best=sum(r["proposals_after_first_final_best"] for r in all_runs),
                campaign_success=bool(times),search_wall_seconds=wall,
                aggregate_proposals_per_second=total/wall if wall else None,
                completed=len(summaries),successes=len(times),success_rate=len(times)/len(summaries),
                median_seconds_to_target_on_success=median(times) if times else None,
                best_energy=min(s["best_energy"] for s in summaries),total_attempts=sum(s["attempts"] for s in summaries),
                total_local_relaxations=sum(s["local_relaxations"] for s in summaries),
                total_random_restarts=sum(s["random_restarts"] for s in summaries),
                runs=summaries,notes={"repeat_energy":"Candidate energies within the run's min_improvement tolerance of an earlier candidate in the same run; not structural equality.",
                "gap_bins":"Upper-inclusive bins; count proposals and measured compute seconds using pre-proposal current energy.",
                "stagnation_quintile":"0 through 4, using pre-proposal stagnation / patience.",
                "mean_magnitude_bin_0p05":"bin k spans [0.05*k, 0.05*(k+1))",
                "atom_draw_bins":"Magnitude: [0.05*k, 0.05*(k+1)); radial cosine: [-1+0.1*k, -1+0.1*(k+1)), final bin includes 1. Counts conditioned on whole-proposal outcomes, not individual atom acceptance.",
                "time":"Sum of process-specific times, not parallel wall-clock time; logging and initialization separate."})
    write_json(campaign/"campaign_analysis.json",report)
    # Compact bundle: retain config, exact record histories, run summaries and
    # diagnostic tables. Raw proposal CSVs and NPZ chunks always stay local.
    for enabled,name,include_raw in ((bundle,"analysis_bundle.zip",False),
                                      (full_bundle,"full_analysis_bundle.zip",True)):
        if not enabled:
            continue
        with zipfile.ZipFile(campaign/name,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in sorted(campaign.glob("*")):
                if p.suffix in (".csv",".json") and not p.name.startswith("excel_input"):
                    z.write(p,p.relative_to(campaign))
            for run in sorted(campaign.glob("run_*")):
                if not (run/"run_summary.json").is_file():
                    continue
                for p in sorted(run.glob("*")):
                    if p.suffix in (".csv",".json",".npy") and (include_raw or p.name!="perturbations.csv"):
                        z.write(p,p.relative_to(campaign))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    parser.add_argument("--full-bundle",action="store_true")
    args=parser.parse_args()
    print(json.dumps({k:v for k,v in review(args.campaign,full_bundle=args.full_bundle).items() if k!="runs"},indent=2))
