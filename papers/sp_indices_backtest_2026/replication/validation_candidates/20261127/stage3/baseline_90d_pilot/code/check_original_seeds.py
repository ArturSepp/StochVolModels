"""Hold the original 4,096-path basket pilot fixed and change only its random seed."""
import argparse
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd
from run_accumulator_vintage import quote
from stage3_paired_pilot import PILOTS, NAMES, fits_for, make_basket, read, runtime, write
from stochvolmodels.models.basket.simulation import monitoring_grid,simulate_block
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pricers.accumulator import quote_accumulator_strike
from stochvolmodels.products.accumulator import AccumulatorDirection
from accumulator_events import Schedule


def run(out,rep):
    runtime(rep,"accrual")
    original=(rep.parents[2]/"agents/REPORT_accumulator_valuation_validation.md").read_text(encoding="utf-8")
    published={}
    for line in original.splitlines():
        c=[v.strip() for v in line.split("|")]
        if len(c)>7 and c[1] in PILOTS:
            published[c[1],c[2],c[3]]=tuple(float(v) for v in c[4:8])
    assert len(published)==12
    results=[]
    for day in PILOTS:
        inp=read(out/"inputs"/(day+".json")); model=make_basket(inp,fits_for(inp,"baseline"))
        contracts={}
        union=[]
        for n in NAMES:
            s=inp["schedules"][n]
            payments,idx=np.unique(s["payments"],return_inverse=True)
            sched=Schedule(pd.Timestamp(day),pd.DatetimeIndex(s["fixings"]),pd.DatetimeIndex(payments),idx)
            for side in AccumulatorDirection:
                t=sched.terms(n,side,inp["row"][n],100);df=np.exp(-inp["row"]["rate"]*t.payment_times)
                q=quote_accumulator_strike(t,model,discount_factors=df,discount_currency="USD")
                assert q.status=="ok"; contracts[n,side.value]=t,df,q.strike_ratio
            union.extend(t.fixing_times)
        grid=monitoring_grid(model,np.unique(union),steps_per_year=252)
        for seed in (481,1481,2481):
            paths=simulate_block(model,grid,LSVMonteCarloConfig(paths=4096,seed=seed,steps_per_year=252,antithetic=True),
                                 block_id=0,size=4096)
            for (n,side),(terms,df,k) in contracts.items():
                i=NAMES.index(n)
                prices=paths.assets[:,np.searchsorted(paths.observation_times,terms.fixing_times),i]/terms.original_spot
                direction,barrier=(1,1.05) if side=="accumulator" else (-1,.95)
                mc,se=quote(prices,df[terms.payment_indices],direction,barrier,paths.provenance["independent_group_ids"])
                gap=(k-mc)*1e4
                fixture={}
                if seed==481:
                    prior=published[day,n,side]
                    assert abs(k*100-prior[0])<=.00005001 and abs(mc*100-prior[1])<=.00005001
                    fixture=dict(published_strike_gap_bp=prior[2],published_mc_se_bp=prior[3],
                                 gap_matches_printed_precision=round(gap,2)==prior[2],
                                 se_matches_printed_precision=round(se*1e4,2)==prior[3])
                results.append(dict(day=day,name=n,side=side,seed=seed,paths=4096,groups=2048,pde_strike=k,
                                mc_strike=mc,pde_minus_mc_bp=gap,mc_strike_se_bp=se*1e4,
                                z=gap/(se*1e4),within_allowance=abs(gap)<=3*se*1e4+.5,**fixture))
    frame=pd.DataFrame(results)
    frame.to_csv(out/"mc_original_design.csv",index=False)
    assert frame.within_allowance.all()
    print(frame.groupby(["seed","side"]).pde_minus_mc_bp.agg(["min","max"]).round(2))
    print("Max abs z",frame.z.abs().max())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rep",type=Path,default=Path("replication"))
    a=p.parse_args();run(a.out.resolve(),a.rep.resolve())
