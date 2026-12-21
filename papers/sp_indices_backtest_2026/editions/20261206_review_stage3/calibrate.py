"""Bootstrap two positive local-volatility buckets on native forwards and check unused quotes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
import vanilla_option_pricers as vop
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer

PILOT=("2010-10-29","2020-03-31","2026-10-30")
NAMES=("SPX","SX5E","NKY")
BASE=(80,90,100,110,120)
T=180/365

def unpack(value):
    return LocalVolSurface(np.array(value["t"]),Grid1D(np.array(value["x"])),np.array(value["v"]))

def pack(law):
    return dict(t=law.times.tolist(),x=law.grid.nodes.tolist(),v=law.values.tolist())

def native(job,name,tenor,nodes):
    idx=NAMES.index(name)
    levels=np.array(job["forwards"])[:,idx]
    f=np.exp(np.interp(tenor/365,job["times"],np.log(levels)))
    return (np.array(nodes)*levels[0]/(100*f),
            np.array([job["quotes"][name][str(tenor)][str(k)]/100 for k in nodes]))

def quotes(job,name,tenor,nodes):
    k,iv=native(job,name,tenor,nodes)
    if not np.all(np.isfinite(iv)&(iv>0)): raise ValueError("missing_implied_volatility")
    side=np.where(k<1,"P","C")
    prices=vop.compute_bsm_vanilla_slice_prices(tenor/365,1.,k,iv,side)
    calls=prices+np.where(k<1,1-k,0)
    slopes=np.diff(calls)/np.diff(k)
    if (np.any(slopes>1e-10) or np.any(slopes< -1-1e-10) or np.any(np.diff(slopes)<-1e-10)
        or np.any(calls<np.maximum(1-k,0)-1e-10) or np.any(calls>1+1e-10)):
        raise ValueError(f"strike_arbitrage_{tenor}d")
    vegas=vop.compute_bsm_slice_vegas(tenor/365,1.,k,iv)
    if np.min(vegas)<=1e-12: raise ValueError("insufficient_vega")
    return k,iv,prices,vegas,calls

def calibrate(job,name,width):
    from svm_brc_sensitivity import vanilla_chain,weekly_mesh
    fit=job["fits"][name]
    if fit["status"]!="ok": raise ValueError("one_row_"+fit["status"])
    nodes=BASE if width==5 else (70,*BASE)
    left,right=[quotes(job,name,d,nodes) for d in (180,360)]
    overlap=np.union1d(left[0],right[0])
    overlap=overlap[(overlap>=max(left[0][0],right[0][0]))&(overlap<=min(left[0][-1],right[0][-1]))]
    if np.any(np.interp(overlap,right[0],right[4])<np.interp(overlap,left[0],left[4])-1e-9):
        raise ValueError("calendar_arbitrage_on_forward_normalized_call_interpolant")
    grid=Grid1D(np.log(left[0]))
    lv1=np.array(fit["vol"])
    last=None
    for size in sorted(set([fit["grid"],801])):
        coarse=LocalVolPdePricer(grid=Grid1D.uniform(-2,2,size))
        fine=LocalVolPdePricer(grid=Grid1D.uniform(-2,2,2*size-1))
        first=lv1.copy()
        diagnostics=[]
        for tenor,source in ((180,left),(360,right)):
            k,iv,targets,vega,_=source
            t=tenor/365
            chain=vanilla_chain(t,k)
            def law(v):
                if tenor==180: return LocalVolSurface([T],grid,[v])
                return LocalVolSurface([T,2*T],grid,np.vstack([first,v]))
            if width==5 and tenor==180:
                s=law(lv1)
                condition=fit["condition"];active=False
            else:
                initial=np.clip(np.interp(grid.nodes,fit["x"],lv1) if tenor==180 else iv,.011,1.999)
                mesh=weekly_mesh(t)
                def objective(v):
                    return (coarse.price_chain(chain,law(v),time_grid=mesh)[0]-targets)/vega
                solver=least_squares(objective,initial,bounds=(.01,2.),ftol=1e-11,gtol=1e-11,xtol=1e-11,max_nfev=60)
                s=law(solver.x)
                condition=np.linalg.cond(solver.jac)
                active=bool(np.any(solver.active_mask) or not solver.success)
            if tenor==180: first=s.values[0].copy()
            a=coarse.price_chain_detailed(chain,s,time_grid=weekly_mesh(t))
            b=fine.price_chain_detailed(chain,s,time_grid=weekly_mesh(t,1.75))
            coarse_err=float(np.max(np.abs(a.implied_vols[0]-iv))*1e4)
            fine_err=float(np.max(np.abs(b.implied_vols[0]-iv))*1e4)
            info=b.expiries[0]
            diagnostics.append(dict(tenor=tenor,coarse_iv_bp=coarse_err,fine_iv_bp=fine_err,condition=condition,
                                normalized_forward=info.normalized_forward,mass=info.mass,negative_mass=b.peak_negative_mass,
                                min_local_variance=float(np.min(s.values**2))))
            if active or condition>1e8 or not np.isfinite(coarse_err) or coarse_err>1:
                raise ValueError(f"fit_failed_{tenor}d; coarse={coarse_err:.4g}; condition={condition:.4g}; bounds={active}")
        ok=all(np.isfinite(v["fine_iv_bp"]) and v["fine_iv_bp"]<=5 and abs(v["mass"]-1)<1e-6
               and abs(v["normalized_forward"]-1)<.001 and v["negative_mass"]<1e-8 for v in diagnostics)
        last=dict(status="ok" if ok else "refinement_or_moment_failed",law=pack(s),grid=size,diagnostics=diagnostics)
        if ok: break
    return last

def errors(job,name,scenario,law,size):
    from svm_brc_sensitivity import vanilla_chain,weekly_mesh
    result=[]
    pricer=LocalVolPdePricer(grid=Grid1D.uniform(-2,2,2*size-1))
    nodes=(50,60,70,80,90,100,110,120,140)
    for tenor in (90,180,360):
        k,iv=native(job,name,tenor,nodes)
        chain=vanilla_chain(tenor/365,k)
        detail=pricer.price_chain_detailed(chain,law,time_grid=weekly_mesh(tenor/365,1.75))
        for strike,target,implied in zip(nodes,iv,detail.implied_vols[0]):
            inside=tenor in ((180,) if scenario=="one5" else (180,360)) and (strike in BASE or (scenario=="two6" and strike==70))
            result.append(dict(tenor=tenor,strike=strike,role="in_fit" if inside else "held_out",market_iv_pct=100*target,
                model_iv_pct=100*implied,error_iv_bp=1e4*(implied-target)))
    return result

def work(args):
    project,out,j,name=args
    rep=project/"replication"
    sys.path.insert(0,str(rep))
    from svm_brc_fits import fit_one
    day=j["day"]; file=out/(day+"_"+name+".json")
    if file.exists(): return
    result={}
    base=j["fits"][name]
    if base["status"]=="ok":
        if day in PILOT:
            k,iv=native(j,name,180,BASE)
            i=NAMES.index(name);spot=j["forwards"][0][i]
            fresh=fit_one(spot,spot*.8/k[0],iv)
            assert fresh["status"]=="ok"
            np.testing.assert_allclose(fresh["vol"],base["vol"],atol=1e-7,rtol=1e-7)
        law=LocalVolSurface([T],Grid1D(np.array(base["x"])),[base["vol"]])
        result["one5"]=dict(status="ok",law=pack(law),grid=base["grid"])
    else: result["one5"]=dict(status=base["status"])
    for size,scen in ((5,"two5"),(6,"two6")):
        try: result[scen]=calibrate(j,name,size)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            result[scen]=dict(status=str(exc))
    for scen,v in result.items():
        if "law" in v:
            v["errors"]=errors(j,name,scen,unpack(v["law"]),v["grid"])
    tmp=file.with_suffix(".part")
    tmp.write_text(json.dumps(result),encoding="utf-8");tmp.replace(file)

def run(project,run,workers,mode):
    out=run/"fits";out.mkdir(exist_ok=True)
    jobs=json.loads((run/"jobs.json").read_bytes())
    jobs=[j for j in jobs if mode=="all" or j["day"] in PILOT]
    tasks=[(project,out,j,n) for j in jobs for n in NAMES if not (out/(j["day"]+"_"+n+".json")).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(work,tasks),1):
            if i%15==0 or i==len(tasks):print("Marginals",i,"/",len(tasks),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project",type=Path);p.add_argument("run",type=Path);p.add_argument("workers",type=int);p.add_argument("mode",choices=["pilot","all"])
    a=p.parse_args();run(a.project,a.run,a.workers,a.mode)

