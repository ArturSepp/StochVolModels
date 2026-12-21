"""Summarize all fitted, held-out, and unavailable observations with their denominators."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def run(p,folder):
    dest=folder/"analysis";dest.mkdir(exist_ok=True)
    jobs=json.loads((folder/"jobs.json").read_bytes())
    fits=[];errors=[];precision=[];corr=[];noise=[];checks=[]
    for j in jobs:
        day=j["day"]
        for n in ("SPX","SX5E","NKY"):
            obj=json.loads((folder/"fits"/(day+"_"+n+".json")).read_bytes())
            for sc,f in obj.items():
                common=dict(date=day,asset=n,regime=j["regime"],scenario=sc,terminal=j["terminal"])
                fits.append(dict(**common,status=f["status"]))
                if f["status"]=="ok":errors.extend(dict(**common,**err) for err in f["errors"])
        if j["terminal"]:continue
        precision.extend(dict(date=day,**r) for r in json.loads((folder/"precision"/(day+".json")).read_bytes())["rows"])
        pilot=folder/"pilot"/(day+".json")
        if pilot.is_file():
            data=json.loads(pilot.read_bytes())
            checks += [data[k] for k in data if k.endswith("_wheel_max_group_error")]
            corr.extend(dict(date=day,**r) for r in data["rows"])
            n=json.loads((folder/"marks"/(day+".json")).read_bytes())["noise"]
            if n:
                assert len(n)==2
                delta=(n[1]["pv_mean"]-n[0]["pv_mean"])/n[0]["archived_nav"]*1e4
                noise.append(dict(date=day,lines=n[0]["lines"],older_marks=n[0]["older_marks"],cash_pct=n[0]["cash_pct"],
                            seed_difference_nav_bp=delta,seed481_se_nav_bp=n[0]["nav_se_bp"],seed482_se_nav_bp=n[1]["nav_se_bp"],
                            independent_difference_se_nav_bp=np.hypot(n[0]["nav_se_bp"],n[1]["nav_se_bp"])))
    f=pd.DataFrame(fits);f.to_csv(dest/"calibration_status.csv",index=False)
    e=pd.DataFrame(errors).query("not terminal")
    err=e.groupby(["asset","scenario","regime","tenor","strike","role"]).error_iv_bp
    err.agg(evaluated="size",finite="count",mean_signed_iv_bp="mean",median_signed_iv_bp="median",
        mean_absolute_iv_bp=lambda x:x.abs().mean()).to_csv(dest/"calibration_error_by_strike.csv")
    roll=f[~f.terminal];pivot=roll.assign(ok=roll.status.eq("ok")).pivot(index=["scenario","date"],columns="asset",values="ok")
    counts=pivot.groupby(level="scenario").sum();counts["all_three"]=pivot.all(axis=1).groupby(level="scenario").sum()
    counts.to_csv(dest/"calibration_coverage.csv")
    # Common dates and common validation nodes isolate the effect of adding a fitted input.
    unused=e[e.role.eq("held_out")].pivot(index=["asset","regime","date","tenor","strike"],columns="scenario",values="error_iv_bp")
    unused=unused.replace([np.inf,-np.inf],np.nan).dropna(subset=["one5","two5","two6"])
    paired=unused.reset_index().melt(id_vars=["asset","regime","date","tenor","strike"],value_vars=["one5","two5","two6"],value_name="error_bp")
    paired.groupby(["asset","regime","tenor","strike","scenario"]).error_bp.agg(count="size",mean_signed_bp="mean",mean_abs_bp=lambda s:s.abs().mean()).to_csv(dest/"matched_heldout_errors.csv")
    paired.groupby(["asset","tenor","strike","scenario"]).error_bp.agg(count="size",mean_signed_bp="mean",mean_abs_bp=lambda s:s.abs().mean()).to_csv(dest/"matched_heldout_all_regimes.csv")
    pr=pd.DataFrame(precision);pr.to_csv(dest/"precision_detail.csv",index=False)
    pr["se_bp"]=1e4*pr.coupon_se
    pr["bridge_pass"]=pr.status.eq("ok")
    ag=pr.groupby(["paths","seed","label"]).agg(priced=("status","size"),bridge_pass=("bridge_pass","sum"),
                       median_se_bp=("se_bp","median"),p95_se_bp=("se_bp",lambda x:x.quantile(.95)),
                       max_bridge_bp=("bridge_upper_bp","max"))
    ag.to_csv(dest/"precision_by_sleeve.csv")
    cohort=pr.set_index(["date","label","paths","seed"]).sort_index()
    def block(paths,seed): return cohort.xs((paths,seed),level=("paths","seed"))
    small=block(4096,481);large=block(65536,481);ind=block(65536,482)
    cmp=pd.DataFrame({"nested_coupon_difference_bp":1e4*(large.coupon-small.coupon),
        "nested_difference_se_bp":large.nested_se_bp,"independent_coupon_difference_bp":1e4*(ind.coupon-large.coupon),
        "independent_difference_se_bp":1e4*np.hypot(ind.coupon_se,large.coupon_se),
        "small_bridge_pass":small.bridge_pass,"large_bridge_pass":large.bridge_pass,"other_bridge_pass":ind.bridge_pass})
    cmp.to_csv(dest/"precision_pairs.csv")
    c=pd.DataFrame(corr);c.to_csv(dest/"correlation_pilot.csv",index=False)
    pd.DataFrame(noise).to_csv(dest/"invested_seed_noise.csv",index=False)
    # Equal-weighted common-date coupon differences identify the incremental wing effect.
    qs=pd.read_csv(dest/"issue_decisions.csv")
    q=qs.query("funded").pivot(index=["date","series"],columns="scenario",values="coupon")
    qual=pivot.all(axis=1).unstack("scenario")
    both=qual.index[qual.two5&qual.two6]
    inc=q.loc[q.index.get_level_values("date").isin(both)]
    avail=qs.query("funded and applied").groupby(["date","series"]).scenario.agg(set)
    matched=avail.map(lambda sc:{"two5_all","two6_all"}.issubset(sc))
    inc=inc.loc[inc.index.intersection(matched.index[matched])]
    wing=pd.DataFrame({"tenor_bp":1e4*(inc.two5_all-inc.main),"incremental_wing_bp":1e4*(inc.two6_all-inc.two5_all)})
    wing.groupby(level="series").agg(["size","mean"]).to_csv(dest/"matched_wing_effect.csv")
    manifest=json.loads((p/"replication/validation_candidates/20261203/embedded_fee_2pct/manifest.json").read_bytes())
    t=pr.drop_duplicates(["date","paths","seed"]).dropna(subset=["batch_seconds"])
    clocks=t[(t.paths==65536)|(t.batch_seconds>0)].groupby(["paths","seed"]).batch_seconds.median()
    info=dict(rolls=193,attempts=772,funded=int(qs.query("scenario=='main'").funded.sum()),wheel_max_unit_error=max(checks),
              se_4096=small.se_bp.median(),se_65536=large.se_bp.median(),nested_median_abs_bp=cmp.nested_coupon_difference_bp.abs().median(),
              independent_median_abs_bp=cmp.independent_coupon_difference_bp.abs().median(),
              median_seconds_4096=clocks.loc[4096,481],median_seconds_65536=clocks.loc[65536,481],
              bridge_pass_4096=int(small.bridge_pass.sum()),bridge_pass_65536=int(large.bridge_pass.sum()),
              bridge_pass_independent_65536=int(ind.bridge_pass.sum()),min_corr_eigenvalue=c.min_correlation_eigenvalue.min(),
              accrual_max_quote_pv_bp=manifest["max_quote_pv_refinement_bp"],accrual_max_mark_pv_bp=manifest["max_mark_pv_refinement_bp"])
    assert info["funded"]==760 and len(small)==760 and len(large)==760 and len(ind)==760 and info["min_corr_eigenvalue"]>0
    assert info["accrual_max_mark_pv_bp"]<=.25 and info["accrual_max_quote_pv_bp"]<=.25
    (dest/"numerical_checks.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(counts);print(info);print(pd.DataFrame(noise));print(c.query("label=='medium_70'")[["date","scenario","paired_coupon_bp","paired_hit"]])
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

