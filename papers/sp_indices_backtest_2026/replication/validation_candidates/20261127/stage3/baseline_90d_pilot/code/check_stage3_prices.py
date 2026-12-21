"""Recompute selected coupons from paths and test the PDE par strikes using locked-strike marks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from stage3_paired_pilot import (CHECKS, LEGS, NAMES, PATHS, SEED, TIERS, accrual_terms, fits_for,
                                make_basket, read, runtime, write)
from svm_brc_inputs import joint_days, load_market


def brc_check(inp,leg,out,market):
    from stochvolmodels.models.basket.simulation import monitoring_grid,simulate_block
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
    day=pd.Timestamp(inp["day"])
    fits=fits_for(inp,leg)
    model=make_basket(inp,fits)
    val=read(out/("brc_"+leg)/(inp["day"]+".json"))["values"]
    native=market.raw
    expiries=[]
    for period, issue in market.rolls.items():
        if issue<pd.Timestamp("2010-10-29") or issue>day:
            continue
        maturity=market.rolls[period+12]
        if maturity>day and np.isfinite(native.loc[issue,list(NAMES)]).all():
            expiries.append(maturity)
    assert sorted(inp["brc_clock"])==sorted(d.date().isoformat() for d in expiries)
    times=[(d-day).days/365 for d in expiries]
    grid=monitoring_grid(model,times,steps_per_year=252)
    cfg=LSVMonteCarloConfig(paths=PATHS,seed=SEED,steps_per_year=252,antithetic=True)
    results={}
    for ref in {v["refinement"] for v in val.values()}:
        draw=simulate_block(model,grid,cfg,block_id=0,size=PATHS,refinement=ref)
        ratios=draw.assets/model.spots; variance=draw.states["quadratic_variance"];terminal=ratios[:,-1,:]
        loss=np.maximum(1-terminal.min(axis=1),0.)
        ids=draw.provenance["independent_group_ids"]
        for tier,(barrier,continuous) in TIERS.items():
            if val[tier]["refinement"]!=ref:
                continue
            if continuous:
                hit=np.empty(PATHS)
                for i in range(0,PATHS,128):
                    sl=slice(i,i+128); gaps=np.log(ratios[sl]/barrier)
                    dv=np.diff(variance[sl],axis=1)
                    ex=-2*np.maximum(gaps[:,:-1],0)*np.maximum(gaps[:,1:],0)
                    cross=np.exp(np.divide(ex,dv,out=np.full_like(ex,-np.inf),where=dv>0))
                    cross=np.where((gaps[:,:-1]<=0)|(gaps[:,1:]<=0),1.,cross)
                    hit[sl]=1-np.prod(1-cross,axis=(1,2))
            else:
                hit=(terminal<=barrier).any(axis=1)
            group_loss=np.bincount(ids,weights=hit*loss)/2
            discount=np.exp(-inp["row"]["rate"]*max(times))
            coupon=group_loss.mean()+1/discount-1
            with np.load(out/"groups"/f"{inp['day']}_{leg}_{tier}.npz") as f:
                max_group=float(np.max(np.abs(group_loss-f["loss"])))
            assert max_group<2e-12 and abs(coupon-val[tier]["coupon"])<2e-12
            results[tier]=dict(coupon=coupon,group_max_error=max_group)
    return results


def pde_check(inp,leg,out,market):
    from stochvolmodels.products.accumulator import AccumulatorState
    from stochvolmodels.pricers.accumulator import value_accumulator
    targets=read(out/("accrual_"+leg)/(inp["day"]+".json"))["values"]
    day=pd.Timestamp(inp["day"]);joint=joint_days(market.local)
    end=market.rolls[day.to_period("M")+12]
    fix=market.local["NKY"];fix=fix[(fix>day)&(fix<=end)]
    assert list(fix.strftime("%Y-%m-%d"))==inp["schedules"]["NKY"]["fixings"]
    payments={month:joint[joint>=fix[fix.to_period("M")==month][-1]][0] for month in fix.to_period("M").unique()}
    assert [payments[d.to_period("M")].date().isoformat() for d in fix]==inp["schedules"]["NKY"]["payments"]
    vals={}
    for side,(terms,model,df) in accrual_terms(inp,fits_for(inp,leg),"NKY").items():
        k=targets["NKY_"+side]["strike"]
        state=AccumulatorState.at_issue(terms,inp["day"])
        # Symmetric 2 bp bracket for an independent locked-strike PV interpolation.
        ks=np.array([k-.0002,k+.0002])
        prices=[]
        for strike in ks:
            p=value_accumulator(terms,state,model,strike_ratio=strike,discount_factors=df,discount_currency="USD")
            assert str(p.status)=="ok"
            prices.append(p.value)
        assert prices[0]*prices[1]<0
        root=ks[0]-prices[0]*(ks[1]-ks[0])/(prices[1]-prices[0])
        assert abs(root-k)*1e4<=.5
        vals[side]=dict(quote=k,locked_pv_low=prices[0],locked_pv_high=prices[1],
                        implied_strike=root,strike_difference_bp=(root-k)*1e4)
    return vals


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("side",choices=["brc","accrual"]);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rep",type=Path,default=Path("replication"))
    a=p.parse_args(); runtime(a.rep.resolve(),a.side)
    market=load_market(a.rep/".market_cache")
    calc=brc_check if a.side=="brc" else pde_check
    results={}
    for day in CHECKS:
        inp=read(a.out/"inputs"/(day+".json"))
        v={leg:calc(inp,leg,a.out,market) for leg in LEGS}
        key,orig=("coupon","coupon") if a.side=="brc" else ("implied_strike","quote")
        checked={}
        for name in v["baseline"]:
            change=1e4*(v["substitution"][name][key]-v["baseline"][name][key])
            if a.side=="brc":
                saved=[read(a.out/("brc_"+l)/(day+".json"))["values"][name][orig] for l in LEGS]
            else:
                saved=[v[l][name][orig] for l in LEGS]
            err=change-1e4*(saved[1]-saved[0])
            assert abs(err)<=(1e-7 if a.side=="brc" else 1.0)
            checked[name]=dict(independent_delta_bp=change,delta_difference_bp=err)
        results[day]=dict(legs=v,paired_checks=checked)
    write(a.out/("independent_"+a.side+".json"),results)
    print("Verified",a.side,len(results),"independent date pairs",flush=True)
