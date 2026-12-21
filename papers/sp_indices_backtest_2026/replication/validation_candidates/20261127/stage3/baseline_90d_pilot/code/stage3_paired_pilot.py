"""Bounded Stage 3 paired pricing on frozen terms. Run under dev5 for BRC and dev6+stage6.1 for accruals."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from accumulator_inputs import verify_wheel
from svm_brc_fits import fit_one, surfaces
from svm_brc_inputs import NAMES, STRIKES, TIERS, file_hash, forward_curve, joint_days, load_market

EXTRA = ("2014-04-30","2020-01-31","2020-03-31","2024-05-31","2024-08-30","2026-09-30")
PILOTS = ("2010-10-29","2020-01-31")
CHECKS = ("2010-10-29","2020-03-31","2026-09-30")
LEGS = ("baseline","substitution")
PATHS = 4096
SEED = 481


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,allow_nan=False,indent=2,default=lambda v:v.item()),encoding="utf-8")
    tmp.replace(path)


def runtime(rep, side):
    m=read(rep/("svm_results/run_manifest.json" if side=="brc" else "accumulator_results/run_manifest.json"))
    wheel=m["packages"] if side=="brc" else m["feature_wheel"]
    version=wheel.get("svm",wheel.get("version"))
    exact=verify_wheel(rep/"wheels"/f"stochvolmodels-{version}-py3-none-any.whl",installed=True)
    assert exact["wheel_sha256"]==wheel["wheel_sha256"]
    deps=read(rep/"accumulator_results/run_manifest.json")["feature_packages"]
    for name,value in deps.items():
        if metadata.version(name)!=value:
            raise ValueError(f"Incorrect {name} version for archived replay")
    return {**exact,"dependencies":deps,"python":sys.version.split()[0]}


def finite_dict(values):
    return {k:(None if pd.isna(v) else v) for k,v in values.items()}


def prepare(rep,out):
    from importlib.util import module_from_spec,spec_from_file_location
    code=rep.parent/"agents/nky_smile_tenor_check_20261126.py"
    spec=spec_from_file_location("tenor_review",code)
    review=module_from_spec(spec); spec.loader.exec_module(review)
    rt=runtime(rep,"brc")
    brc=read(rep/"svm_results/run_manifest.json")
    acc=read(rep/"accumulator_results/run_manifest.json")
    stage2=rep/"validation_candidates/20261127/stage2/20261127_provenance_v1"
    gate=read(stage2/"manifest.json")
    audit=read(stage2/"independent_audit.json")
    if audit["manifest_sha256"]!=file_hash(stage2/"manifest.json") or gate["qualified_issue_days"]!=0:
        raise ValueError("Nikkei qualification coverage changed; review the pending comparison")
    cache=rep/".market_cache"
    market=load_market(cache)
    assert market.cache_hash==brc["market_sha256"] and file_hash(cache/"local_closes_lows.csv")==brc["lows_sha256"]
    refs={f:file_hash(rep/f) for f in ["svm_results/issuance_coupons.csv","accumulator_results/issues.csv",
          "accumulator_results/coverage.csv","svm_results/coverage.csv"]}
    baseline=read(rep/"validation_candidates/20261127/stage0/20261127T064812680963Z/baseline_audit.json")["files"]
    for path, hashed in refs.items():
        assert baseline[path]["sha256"]==hashed
    bc=pd.read_csv(rep/"svm_results/issuance_coupons.csv").set_index(["day","label"])
    ac=pd.read_csv(rep/"accumulator_results/issues.csv").set_index(["issue","name","side"])
    cov=pd.read_csv(rep/"accumulator_results/coverage.csv").set_index(["date","name"])
    risk_file,=list((rep/".svm_work").glob("weekly_risk_*.npz"))
    with np.load(risk_file) as z:
        risk={str(d):(c.tolist(),f.tolist(),e.tolist()) for d,c,f,e in zip(z["days"],z["correlation"],z["fx_vol"],z["equity_fx"])}
    dates=sorted(set(review.DEFAULT_DATES)|set(EXTRA))
    dbpath=rep/".svm_work/replay.sqlite3"
    joint=joint_days(market.local)
    folder=out/"inputs"
    folder.mkdir()
    inputs={}
    with sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        digest=sha256()
        for day,payload in db.execute("select day,data from fits where key=? order by day",(brc["fit_key"],)):
            digest.update((day+"\n"+payload+"\n").encode())
        assert digest.hexdigest()==acc["fit_rows_sha256"]
        for label in dates:
            day=pd.Timestamp(label)
            assert market.rolls[day.to_period("M")]==day
            maturity=market.rolls[day.to_period("M")+12]
            row=market.panel.loc[day]
            fits=json.loads(db.execute("select data from fits where key=? and day=?",(brc["fit_key"],label)).fetchone()[0])
            mark=json.loads(db.execute("select data from marks where key=? and day=?",(brc["price_key"],label)).fetchone()[0])
            # Older live maturity-only notes supply each fixing on the original shared MC clock.
            expiries=sorted(set(r["fixing"] for r in mark["rows"] if r["fixing"]>label and r["label"]=="maturity_70"))
            assert expiries[-1]==maturity.date().isoformat()
            spot=row["NKY"]; fwd=row["NKY_180_F"]
            iv90=market.raw.loc[day,[f"NKY_90_{s}" for s in STRIKES]].to_numpy(float)
            iv180=row[[f"NKY_180_{s}" for s in STRIKES]].to_numpy(float)
            try:
                alt=fit_one(spot,fwd,iv90/100) if np.isfinite(iv90).all() and (iv90>0).all() else {"status":"missing_marginal"}
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
                alt={"status":"fit_error","detail":str(exc)}
            # Failed fit diagnostics may include NaN. Only certified nodes can reach pricing.
            def trim(fit):
                return fit if fit["status"]=="ok" else {"status":fit["status"],"detail":fit.get("detail")}
            rates=finite_dict(row.to_dict())
            risk_date=max(d for d in risk if d<=label)
            schedules={}
            for n in NAMES:
                native=market.local[n]; fix=native[(native>day)&(native<=maturity)]
                monthend=pd.Series(fix,index=fix).groupby(fix.to_period("M")).transform("max")
                pay=joint[joint.searchsorted(monthend)]
                schedules[n]={"fixings":fix.strftime("%Y-%m-%d").tolist(),"payments":pay.strftime("%Y-%m-%d").tolist()}
            ac_ref={n:{side:finite_dict(ac.loc[label,n,side].to_dict()) for side in ("accumulator","decumulator")} for n in NAMES}
            inp=dict(day=label,cohort="review_15" if label in review.DEFAULT_DATES else "additional_6",
                maturity=maturity.date().isoformat(),brc_clock=expiries,row=rates,raw_90=iv90.tolist(),
                used_180=iv180.tolist(),risk_date=risk_date,risk=risk[risk_date],baseline_fits={n:trim(f) for n,f in fits.items()},
                substitution_fit=trim(alt),schedules=schedules,coverage={n:finite_dict(cov.loc[label,n].to_dict()) for n in NAMES},
                frozen_brc={tier:finite_dict(bc.loc[label,tier].to_dict()) for tier in TIERS},frozen_accrual=ac_ref)
            write(folder/(label+".json"),inp)
            inputs[label]=file_hash(folder/(label+".json"))
    manifest=dict(dates=dates,inputs=inputs,review_dates=list(review.DEFAULT_DATES),extra_dates=list(EXTRA),
                  selected_for_independent_checks=list(CHECKS),qualified_leg="pending",stage2_key=gate["policy_key"],
                  wheel=rt,market=market.cache_hash,closes=brc["lows_sha256"],fit_key=brc["fit_key"],fit_rows=acc["fit_rows_sha256"],
                  reference_files=refs,risk_file_sha256=file_hash(risk_file),review_code_sha256=file_hash(code),
                  code_sha256=file_hash(__file__),seed=SEED,paths=PATHS)
    write(out/"inputs_manifest.json",manifest)
    print("Prepared",len(inputs),"historical rolls",flush=True)


def fits_for(inp,leg):
    fits=dict(inp["baseline_fits"])
    if leg=="substitution":
        fits["NKY"]=inp["substitution_fit"]
    return fits


def make_basket(inp,fits):
    from stochvolmodels.models.basket import CorrelatedLocalVolModel
    row=pd.Series(inp["row"],dtype=float)
    t=(pd.Timestamp(inp["maturity"])-pd.Timestamp(inp["day"])).days
    times,levels=forward_curve(row,t)
    corr,fx,q=map(np.asarray,inp["risk"])
    return CorrelatedLocalVolModel(asof=inp["day"],asset_ids=NAMES,currencies=("USD","EUR","JPY"),
        settlement_currency="USD",surfaces=surfaces(fits),curve_times=times,forward_levels=levels,
        correlation=corr,fx_vols=fx,equity_fx_correlations=q)


def brc_prices(inp,leg,folder,level=None):
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
    from stochvolmodels.pricers.barrier_reverse_convertible import BrcRequest,BrcConfig,value_brc_batch
    from stochvolmodels.products.barrier_reverse_convertible import BrcTerms,BrcState,Monitoring,TouchState
    from svm_brc_ledger import issue_coupon
    fits=fits_for(inp,leg)
    problems=[n+"/"+f["status"] for n,f in fits.items() if f["status"]!="ok"]
    if problems:
        return {tier:dict(status="market_unavailable",reason=" ".join(problems)) for tier in TIERS}
    model=make_basket(inp,fits)
    day=pd.Timestamp(inp["day"])
    def req(end,barrier,sync):
        t=(pd.Timestamp(end)-day).days/365
        terms=BrcTerms(asset_ids=NAMES,fixings=model.spots,barriers=barrier*model.spots,fixing_time=t,payment_time=t,
                       monitoring=Monitoring.SYNCHRONIZED if sync else Monitoring.MATURITY,currency="USD",face=1.)
        return BrcRequest(terms=terms,state=BrcState(asof=inp["day"],touch=TouchState.CLEAR),coupon=0.,
                          discount_factor=np.exp(-inp["row"]["rate"]*t),discount_currency="USD")
    orders=[req(inp["maturity"],barrier,sync) for barrier,sync in TIERS.values()]
    orders.extend(req(end,.70,False) for end in inp["brc_clock"] if end!=inp["maturity"])
    cfg=BrcConfig(mc=LSVMonteCarloConfig(paths=PATHS,seed=SEED,steps_per_year=252),groups_per_block=PATHS//2,
                  keep_groups=True,**({"initial_refinement":level,"max_refinement":level} if level is not None else {}))
    prices=value_brc_batch(orders,model,config=cfg)
    result={}
    for tier,req_i,v in zip(TIERS,orders,prices):
        df=req_i.discount_factor
        result[tier]=dict(status=v.status,coupon=issue_coupon(v.redemption_pv,df),discount=df,se_bp=1e4*v.standard_error/df,
                          width_bp=v.width_upper_bp,refinement=v.refinement,stream=v.pv_groups.stream_id)
        label=leg if level is None else leg+"_paired"+str(level)
        np.savez_compressed(folder/(inp["day"]+"_"+label+"_"+tier+".npz"),group=v.pv_groups.group_ids,
                            pv=v.pv_groups.group_values,loss=v.loss_groups.group_values)
    return result


def accrual_terms(inp,fits,name):
    from types import SimpleNamespace
    from accumulator_events import Schedule
    from accumulator_inputs import marginal_model
    from stochvolmodels.products.accumulator import AccumulatorDirection
    day=pd.Timestamp(inp["day"])
    fix=pd.DatetimeIndex(inp["schedules"][name]["fixings"])
    payments,idx=np.unique(inp["schedules"][name]["payments"],return_inverse=True)
    sched=Schedule(day,fix,pd.DatetimeIndex(payments),idx)
    row=pd.DataFrame([inp["row"]],index=[day])
    cov=pd.DataFrame([inp["coverage"][name]],index=pd.MultiIndex.from_tuples([(day,name)]))
    cov["inputs_ok"]=all(bool(cov.iloc[0][k]) for k in ("spot_ok","forwards_ok","discount_ok","quanto_ok")) and fits[name]["status"]=="ok"
    if not cov.inputs_ok.iloc[0]:
        return {}
    model=marginal_model(SimpleNamespace(panel=row),{day:fits},cov,day,name,fix[-1])
    result={}
    for side in AccumulatorDirection:
        t=sched.terms(name,side,inp["row"][name],100.)
        result[side.value]=(t,model,np.exp(-inp["row"]["rate"]*t.payment_times))
    return result


def accrual_prices(inp,leg):
    from stochvolmodels.pricers.accumulator import quote_accumulator_strike
    fits=fits_for(inp,leg)
    names=NAMES if leg=="baseline" and inp["day"] in PILOTS else ("NKY",)
    results={}
    for n in names:
        terms=accrual_terms(inp,fits,n)
        for side in ("accumulator","decumulator"):
            key=n+"_"+side
            if not terms:
                results[key]=dict(status="unavailable_inputs",reason=fits[n]["status"])
                continue
            t,model,df=terms[side]
            q=quote_accumulator_strike(t,model,discount_factors=df,discount_currency="USD")
            dg=q.diagnostics
            results[key]=dict(status=str(q.status),strike=q.strike_ratio if np.isfinite(q.strike_ratio) else None,
                       pv=q.par_residual if np.isfinite(q.par_residual) else None,nfix=len(t.fixing_times),
                       npay=len(t.payment_times),pv_change_bp=dg.pv_change_bp if dg and np.isfinite(dg.pv_change_bp) else None,
                       strike_change_bp=dg.strike_change_bp if dg and dg.strike_change_bp is not None and np.isfinite(dg.strike_change_bp) else None,
                       reason=dg.failure_reason if dg else None)
    return results


def job(spec):
    out,day,side,leg=spec
    inp=read(out/"inputs"/(day+".json"))
    folder=out/"groups"
    t=perf_counter()
    if side=="brc":
        values=brc_prices(inp,leg,folder)
        if leg=="substitution":
            base=read(out/"brc_baseline"/(day+".json"))["values"]
            levels={max(v["refinement"],base[k]["refinement"]) for k,v in values.items()
                    if v["status"]==base[k]["status"]=="ok" and v["refinement"]!=base[k]["refinement"]}
            for level in levels:
                # Reprice both paired legs on the same refinement if adaptive pricing chose different grids.
                for target in LEGS:
                    pair=brc_prices(inp,target,folder,level)
                    write(folder/(day+"_"+target+"_paired"+str(level)+".json"),pair)
    else:
        values=accrual_prices(inp,leg)
    rec=dict(day=day,side=side,leg=leg,seconds=perf_counter()-t,values=values)
    write(out/(side+"_"+leg)/(day+".json"),rec)
    return day,round(rec["seconds"],1)


def run(rep,out,side,leg,workers):
    rt=runtime(rep,side)
    m=read(out/"inputs_manifest.json")
    assert m["code_sha256"]==file_hash(__file__)
    folder=out/(side+"_"+leg)
    folder.mkdir(exist_ok=True)
    (out/"groups").mkdir(exist_ok=True)
    todo=[]
    for day in m["dates"]:
        assert file_hash(out/"inputs"/(day+".json"))==m["inputs"][day]
        if not (folder/(day+".json")).exists():
            todo.append((out,day,side,leg))
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(job,x) for x in todo]
        for f in as_completed(jobs):
            print(side,leg,*f.result(),flush=True)
    write(folder/"receipt.json",dict(runtime=rt,utc=datetime.now(timezone.utc).isoformat(),completed=len(m["dates"]),
         workers=workers,wall_seconds=perf_counter()-t,new_dates=len(todo),inputs_sha256=file_hash(out/"inputs_manifest.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","brc","accrual"])
    p.add_argument("--leg",choices=LEGS,default="baseline")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rep",type=Path,default=Path("replication"))
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if a.stage=="prepare":
        prepare(a.rep.resolve(),a.out.resolve())
    else:
        run(a.rep.resolve(),a.out.resolve(),a.stage,a.leg,a.workers)
