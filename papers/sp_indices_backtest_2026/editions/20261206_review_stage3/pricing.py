"""Run the BRC common-input study, preserving all original issue slots and source flags."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paths import resolve
from calibrate import unpack,PILOT,NAMES,T

BARRIERS={"low_60":.6,"medium_70":.7,"high_80":.8,"maturity_70":.7}

def setup(j,laws,weight):
    corr=np.array(j["correlation"])
    if weight!=.4:
        corr=(1-weight)*(corr-.4)/.6+weight
    np.testing.assert_allclose(np.diag(corr),1,atol=1e-12)
    assert np.linalg.eigvalsh(corr).min()>-1e-10
    model=CorrelatedLocalVolModel(asof=j["day"],asset_ids=NAMES,currencies=("USD","EUR","JPY"),settlement_currency="USD",
               surfaces=tuple(laws),curve_times=np.array(j["times"]),forward_levels=np.array(j["forwards"]),
               correlation=corr,fx_vols=np.array(j["fx"]),equity_fx_correlations=np.array(j["quanto"]))
    requests=[dict(r,time=(pd.Timestamp(r["fixing"])-pd.Timestamp(j["day"])).days/365,barrier=BARRIERS[r["label"]]) for r in j["live"]]
    return model,requests,sorted(set(r["time"] for r in requests))

def verify_wheel(model,reqs,times,group,levels,uppers):
    from stochvolmodels.pricers.barrier_reverse_convertible import BrcConfig,BrcRequest,_price_resolution
    from stochvolmodels.models.basket.simulation import monitoring_grid
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
    from stochvolmodels.products.barrier_reverse_convertible import BrcTerms,BrcState,TouchState,Monitoring
    grid=monitoring_grid(model,times,252)
    cfg=BrcConfig(mc=LSVMonteCarloConfig(paths=4096,seed=481,steps_per_year=252),groups_per_block=2048,keep_groups=True)
    requests=[]
    for r in reqs:
        t=BrcTerms(asset_ids=NAMES,fixings=np.array(r["original"]),barriers=r["barrier"]*np.array(r["original"]),
                   fixing_time=r["time"],payment_time=(pd.Timestamp(r["payment"])-pd.Timestamp(model.asof)).days/365,
                   face=1.,currency="USD",monitoring=Monitoring.MATURITY if r["label"]=="maturity_70" else Monitoring.SYNCHRONIZED)
        requests.append(BrcRequest(terms=t,state=BrcState(asof=model.asof,touch=TouchState(r["touch"])),
                                   discount_factor=r["df"],discount_currency="USD",coupon=0.))
    maximum=0.
    for lev in set(levels):
        selected=np.flatnonzero(levels==lev)
        results=_price_resolution([requests[i] for i in selected],model,cfg,grid,int(lev))
        for i,v in zip(selected,results):
            pv=(1-group[:,i,0])*reqs[i]["df"]
            maximum=max(maximum,np.max(np.abs(v.pv_groups.group_values-pv)))
            np.testing.assert_allclose(v.pv_groups.group_values,pv,atol=3e-12,rtol=0)
            np.testing.assert_allclose([v.hit_probability,v.width_upper_bp],[group[:,i,1].mean(),uppers[i]],atol=2e-9,rtol=1e-9)
    return maximum

def stats(group):
    return group.std(ddof=1)/np.sqrt(len(group))

def task(args):
    run,j,mode=args
    day=j["day"];file=run/mode/(day+".json")
    if file.exists():return
    pilot=day in PILOT
    valid=all(v["status"]=="ok" for v in j["fits"].values())
    result={"day":day,"eligible":valid,"rows":[],"noise":[]}
    if valid:
        base=[LocalVolSurface([T],Grid1D(np.array(j["fits"][n]["x"])),[j["fits"][n]["vol"]]) for n in NAMES]
        configs={}
        if mode=="precision":
            configs={"seed481":(base,.4,65536,481),"seed482":(base,.4,65536,482)}
        elif mode=="pilot":
            configs={"main":(base,.4,4096,481),"corr20":(base,.2,4096,481),"corr60":(base,.6,4096,481)}
        elif mode=="allname":
            configs["main"]=(base,.4,4096,481)
            for scen in ("two5","two6"):
                fs=[json.loads((run/"fits"/(day+"_"+n+".json")).read_bytes())[scen] for n in NAMES]
                if all(f["status"]=="ok" for f in fs):
                    configs[scen+"_all"]=([unpack(f["law"]) for f in fs],.4,4096,481)
        elif mode=="marks":
            configs=dict(main=(base,.4,4096,481),tail10=([LocalVolSurface([T,1.1],s.grid,np.vstack([s.values[0],1.1*s.values[0]])) for s in base],.4,4096,481))
            for scen in ("two5","two6"):
                fs=[json.loads((run/"fits"/(day+"_"+n+".json")).read_bytes())[scen] for n in NAMES]
                # Report the pure three-asset experiment only where all three pass. The
                # regional overlay keeps the main Nikkei law and uses each accepted regional fit.
                regional=[unpack(f["law"]) if i<2 and f["status"]=="ok" else base[i] for i,f in enumerate(fs)]
                result[scen+"_regions"]=[NAMES[i] for i in range(2) if fs[i]["status"]=="ok"]
                configs[scen+"_regional"]=(regional,.4,4096,481)
                if pilot and all(f["status"]=="ok" for f in fs):
                    configs[scen+"_all"]=([unpack(f["law"]) for f in fs],.4,4096,481)
            if pilot and j["lines"]>=10: configs["seed482_marks"]=(base,.4,4096,482)
        common=None
        for scenario,(laws,weight,paths,seed) in configs.items():
            model,requests,times=setup(j,laws,weight)
            if mode in ("precision","pilot") or (mode=="marks" and scenario.endswith("_all")): requests=[r for r in requests if r["issue"]==day]
            if not requests: continue
            st=time.perf_counter()
            g,level,upper=resolve(model,times,requests,paths,seed)
            elapsed=time.perf_counter()-st
            issue_index=[i for i,r in enumerate(requests) if r["issue"]==day]
            if pilot and mode=="pilot":
                result[scenario+"_wheel_max_group_error"]=float(verify_wheel(model,requests,times,g,level,upper))
            if scenario=="main": common={ (r["issue"],r["label"]):g[:,i].copy() for i,r in enumerate(requests)}
            batches=[(paths,g,level,upper)]
            if mode=="precision":
                # A short run can make a different refinement decision from the long one.
                small_start=time.perf_counter()
                small,sl,su=resolve(model,times,requests,4096,seed)
                small_elapsed=time.perf_counter()-small_start
                rowsame=sl==level
                if rowsame.any(): np.testing.assert_allclose(small[:,rowsame],g[:2048,rowsame],rtol=0,atol=2e-13)
                batches=[(4096,small,sl,su),*batches]
            for count,h,lev,bounds in batches:
                for i,r in enumerate(requests):
                    loss=h[:,i,0]
                    df=r["df"]
                    diff=loss-common[(r["issue"],r["label"])][:,0] if common is not None else None
                    hitdiff=h[:,i,1]-common[(r["issue"],r["label"])][:,1] if common is not None else None
                    if mode=="precision" and count==65536:
                        # Cov(mean_high,mean_low) uses the aligned low prefix even when
                        # the two sample sizes required different bridge refinements.
                        cov=np.cov(loss[:2048],small[:,i,0],ddof=1)[0,1]/len(loss)
                        inner=np.sqrt(max(0.,stats(loss)**2+stats(small[:,i,0])**2-2*cov))
                    else: inner=None
                    row=dict(issue=r["issue"],label=r["label"],scenario=scenario,paths=count,seed=seed,refinement=int(lev[i]),
                          status="ok" if bounds[i]<=1 else "bridge_failed",bridge_upper_bp=bounds[i],
                          redemption=df*(1-loss.mean()),hit=h[:,i,1].mean(),hit_se=stats(h[:,i,1]),
                          coupon=(.98/df-1+loss.mean()) if r["issue"]==day else None,coupon_se=stats(loss),
                          paired_coupon_bp=1e4*diff.mean() if diff is not None else None,
                          paired_coupon_se_bp=1e4*stats(diff) if diff is not None else None,
                          paired_hit=hitdiff.mean() if hitdiff is not None else None,paired_hit_se=stats(hitdiff) if hitdiff is not None else None,
                          nested_se_bp=1e4*inner if inner is not None else None,
                          min_correlation_eigenvalue=float(np.linalg.eigvalsh(model.correlation).min()),batch_seconds=elapsed if count==paths else small_elapsed)
                    if (scenario=="main" or (mode=="precision" and count==4096 and seed==481)) and np.isfinite(r["archive_redemption"]):
                        if abs(row["redemption"]-r["archive_redemption"])>2e-10:
                            raise ValueError(f"Archive grid/stream mismatch {day} {r['issue']} {r['label']}: {row['redemption']} vs {r['archive_redemption']}")
                    result["rows"].append(row)
            if scenario in ("main","seed482_marks") and mode=="marks" and pilot and j["lines"]>=10:
                # Same holdings and locked coupons. Newly issued notes open at par under the reporting convention.
                older=[(i,r) for i,r in enumerate(requests) if r["label"]=="medium_70" and r["issue"]!=day and r["issued"] and r["units"]>0]
                pv=sum(r["units"]*r["df"]*(1-g[:,i,0]) for i,r in older)
                result["noise"].append(dict(scenario=scenario,lines=j["lines"],older_marks=len(older),cash_pct=100*j["cash"]/j["nav"],
                    pv_mean=pv.mean(),nav_se_bp=1e4*stats(pv)/j["nav"],archived_nav=j["nav"]))
    tmp=file.with_suffix(".part");tmp.write_text(json.dumps(result),encoding="utf8");tmp.replace(file)

def run(folder,workers,mode,sample):
    (folder/mode).mkdir(exist_ok=True)
    jobs=json.loads((folder/"jobs.json").read_bytes())
    jobs=[j for j in jobs if (sample=="all" or j["day"] in PILOT) and (not j["terminal"] or mode in ("marks","allname"))]
    if mode in ("marks","allname"):
        jobs=[j for j in jobs if all((folder/"fits"/(j["day"]+"_"+n+".json")).exists() for n in NAMES)]
    args=[(folder,j,mode) for j in jobs if not (folder/mode/(j["day"]+".json")).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(task,args),1):
            if i%10==0 or i==len(args): print(mode,i,"/",len(args),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project",type=Path);p.add_argument("folder",type=Path);p.add_argument("workers",type=int)
    p.add_argument("mode",choices=["pilot","precision","marks","allname"]);p.add_argument("sample",choices=["pilot","all"])
    a=p.parse_args();run(a.folder,a.workers,a.mode,a.sample)

