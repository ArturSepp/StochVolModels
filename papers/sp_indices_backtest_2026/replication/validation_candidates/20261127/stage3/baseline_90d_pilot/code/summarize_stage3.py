"""Audit the paired pilot outputs and write portable date-, group- and seed-level summaries."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean,stdev
import math

import numpy as np
import pandas as pd
from stage3_paired_pilot import CHECKS, LEGS, TIERS, read, write
from svm_brc_inputs import file_hash


def summarize(run):
    manifest=read(run/"inputs_manifest.json");rows=[];extra=[]
    baseline_errors={"brc":[],"accrual":[]}
    timings={}
    for side in ("brc","accrual"):
        for leg in LEGS:
            rec=read(run/(side+"_"+leg)/"receipt.json")
            assert rec["completed"]==len(manifest["dates"]) and rec["inputs_sha256"]==file_hash(run/"inputs_manifest.json")
            timings[side+"_"+leg]=dict(wall_sec=rec["wall_seconds"],workers=rec["workers"],dates=rec["new_dates"])
    for day in manifest["dates"]:
        inp=read(run/"inputs"/(day+".json"))
        assert file_hash(run/"inputs"/(day+".json"))==manifest["inputs"][day]
        for side in ("brc","accrual"):
            pair=[read(run/(side+"_"+leg)/(day+".json"))["values"] for leg in LEGS]
            for k,b in pair[0].items():
                frozen=inp["frozen_brc"][k] if side=="brc" else inp["frozen_accrual"][k.split("_")[0]][k.split("_")[1]]
                basefield,archivefield=("coupon","coupon") if side=="brc" else ("strike","strike_ratio")
                assert b["status"]==frozen.get("quote_status",frozen.get("status")),(day,k,b,frozen)
                diff=None
                if b["status"]=="ok":
                    diff=1e4*(b[basefield]-frozen[archivefield])
                    baseline_errors[side].append(abs(diff))
                    assert abs(diff)<1e-7,(day,k,diff)
                if k not in pair[1]:
                    extra.append(dict(day=day,control=k,baseline_status=b["status"],baseline_difference_bp=diff))
                    continue
                v=pair[1][k]
                rec=dict(day=day,cohort=inp["cohort"],maturity=inp["maturity"],product=k,
                         same_nky_nodes=inp["raw_90"]==inp["used_180"],risk_date=inp["risk_date"],
                         baseline_status=b["status"],substitution_status=v["status"],
                         baseline_reason=b.get("reason"),substitution_reason=v.get("reason"),
                         baseline_quote=b.get(basefield),substitution_quote=v.get(basefield),baseline_error_bp=diff,
                         baseline_fit=inp["baseline_fits"]["NKY"]["status"],substitution_fit=inp["substitution_fit"]["status"],
                         delta_bp=None,absolute_delta_bp=None,paired_se_bp=None)
                for leg,q in zip(LEGS,(b,v)):
                    if q["status"]!="ok":
                        continue
                    if side=="brc":
                        rec[leg+"_dependence_width_bp"]=q["width_bp"]
                        assert q["width_bp"]<=1.
                    else:
                        for tag,bound in (("pv_change_bp",.25),("strike_change_bp",.5)):
                            rec[leg+"_"+tag]=q[tag]
                            assert abs(q[tag])<=bound+1e-12
                        rec[leg+"_native_fixings"]=q["nfix"];rec[leg+"_payment_dates"]=q["npay"]
                        assert q["nfix"]==frozen["scheduled_fixings"]
                if b["status"]==v["status"]=="ok":
                    if side=="brc":
                        labels=list(LEGS)
                        if b["refinement"]!=v["refinement"]:
                            level=max(b["refinement"],v["refinement"])
                            labels=[l+"_paired"+str(level) for l in LEGS]
                            b,v=[read(run/"groups"/f"{day}_{label}.json")[k] for label in labels]
                        assert b["status"]==v["status"]=="ok" and b["stream"]==v["stream"] and b["discount"]==v["discount"]
                        pieces=[]
                        for q,label in zip((b,v),labels):
                            with np.load(run/"groups"/f"{day}_{label}_{k}.npz") as g:
                                assert np.array_equal(g["group"],np.arange(2048))
                                pieces.append(g["pv"].copy())
                                assert abs(fmean(g["loss"])+1/q["discount"]-1-q["coupon"])<1e-12
                        differences=(pieces[0]-pieces[1])/b["discount"]*1e4
                        rec["paired_se_bp"]=stdev(differences)/math.sqrt(len(differences))
                        rec["delta_bp"]=fmean(differences)
                        assert abs(rec["delta_bp"]-1e4*(v["coupon"]-b["coupon"]))<1e-8
                        rec["paired_refinement"]=b["refinement"]
                    else:
                        rec["delta_bp"]=1e4*(v["strike"]-b["strike"])
                    rec["absolute_delta_bp"]=abs(rec["delta_bp"])
                rows.append(rec)
    frame=pd.DataFrame(rows)
    frame.to_csv(run/"paired_issues.csv",index=False)
    pd.DataFrame(extra).to_csv(run/"baseline_regional_controls.csv",index=False)
    summaries=[]
    for group,data in [("all_21",frame),*list(frame.groupby("cohort"))]:
        for product,r in data.groupby("product",sort=False):
            x=r.delta_bp.dropna()
            summaries.append(dict(cohort=group,product=product,attempts=len(r),baseline_ok=int(r.baseline_status.eq("ok").sum()),
                substitution_ok=int(r.substitution_status.eq("ok").sum()),pairs=len(x),median_delta_bp=x.median(),
                median_abs_delta_bp=x.abs().median(),minimum_bp=x.min(),maximum_bp=x.max(),
                median_paired_se_bp=r.paired_se_bp.median(),positive=int((x>1e-8).sum()),
                zero_at_numerical_precision=int((x.abs()<=1e-8).sum())))
    pd.DataFrame(summaries).to_csv(run/"paired_summary.csv",index=False)
    mc=pd.DataFrame([row for f in sorted((run/"mc").glob("????-??-??_*.json")) for row in read(f)])
    assert len(mc)==64 and mc.strike_within_mc_allowance.all() and mc.pv_within_mc_allowance.all()
    mc.to_csv(run/"mc_seed_checks.csv",index=False)
    fine=mc[mc.refinement.eq(1)]
    combined=[]
    for (day,n,side,leg),r in fine.groupby(["day","name","side","leg"]):
        assert len(r)==2 and len(set(r.seed))==2
        # Equal independent seed sample sizes. Propagate both estimated variances.
        gap=r.pde_minus_mc_strike_bp.mean()
        se=np.sqrt((r.mc_strike_se_bp**2).sum())/2
        pv=r.mc_pv_at_pde_bp.mean();pvse=np.sqrt((r.mc_pv_se_bp**2).sum())/2
        combined.append(dict(day=day,name=n,side=side,leg=leg,pde_minus_mc_bp=gap,strike_se_bp=se,
                             strike_z=gap/se,pv_bp=pv,pv_se_bp=pvse,pv_z=pv/pvse,
                             both_seeds_same_sign=r.pde_minus_mc_strike_bp.prod()>0,
                             refined_minus_base_strike_bp=r.refined_minus_base_strike_bp.mean(),
                             paired_grid_strike_se_bp=np.sqrt((r.paired_grid_strike_se_bp**2).sum())/2))
    pooled=pd.DataFrame(combined);pooled.to_csv(run/"mc_pooled_checks.csv",index=False)
    original=pd.read_csv(run/"mc_original_design.csv")
    published=original[original.seed==481]
    assert len(original)==36 and set(original.seed)=={481,1481,2481} and original.within_allowance.all()
    checks={}
    for side in ("brc","accrual"):
        d=read(run/("independent_"+side+".json"));assert set(d)==set(CHECKS)
        checks[side]=max(abs(row["delta_difference_bp"]) for v in d.values() for row in v["paired_checks"].values())
    checksum_paths=[f for f in run.rglob("*") if f.is_file() and f.name not in ("REPORT.md","audit.json")
                    and "__pycache__" not in f.parts]
    stats=dict(historical_issue_dates=len(manifest["dates"]),paired_attempts=len(frame),accepted_pairs=int(frame.delta_bp.count()),
               baseline_max_abs_error_bp={k:max(v) for k,v in baseline_errors.items()},
               independent_delta_max_abs_error_bp=checks,peak_brc_width_bp=max(frame.baseline_dependence_width_bp.max(),frame.substitution_dependence_width_bp.max()),
               peak_pde_strike_mesh_bp=max(frame.baseline_strike_change_bp.max(),frame.substitution_strike_change_bp.max()),
               peak_pde_pv_mesh_bp=max(frame.baseline_pv_change_bp.max(),frame.substitution_pv_change_bp.max()),
               seed_checks=len(mc),max_abs_seed_strike_z=(mc.pde_minus_mc_strike_bp/mc.mc_strike_se_bp).abs().max(),
               max_abs_seed_pv_z=(mc.mc_pv_at_pde_bp/mc.mc_pv_se_bp).abs().max(),
               original_design_checks=len(original),original_design_max_abs_z=original.z.abs().max(),
               original_printed_gap_discrepancies=int(published.gap_matches_printed_precision.eq(False).sum()),
               original_printed_se_discrepancies=int(published.se_matches_printed_precision.eq(False).sum()),
               all_seed_comparisons_passed=True,pricing_wall_seconds=timings,mc_timing=read(run/"mc/receipt.json"),
               qualified_6m_status="pending",qualified_6m_attempts=0,sha256={str(f.relative_to(run)):file_hash(f) for f in sorted(checksum_paths)})
    write(run/"audit.json",stats)
    print(pd.DataFrame(summaries).query("cohort=='review_15'").round(2).to_string(index=False))
    print(json.dumps({k:v for k,v in stats.items() if k not in ("sha256","pricing_wall_seconds","mc_timing")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    summarize(p.parse_args().out)
