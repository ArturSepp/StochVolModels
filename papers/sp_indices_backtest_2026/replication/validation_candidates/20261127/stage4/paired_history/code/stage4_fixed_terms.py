"""Value original NKY accrual strikes under the substituted smile on common holdings."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import sqlite3

import numpy as np
import pandas as pd
from accumulator_history_pricing import issue_book, key_for, price
from accumulator_inputs import marginal_model
from audit_stress_marks import repaired_fit
from stochvolmodels.pricers.accumulator import AccumulatorPdeConfig, value_accumulator
from stochvolmodels.products.accumulator import AccumulatorState
from stage4_accrual import inputs
from stage4_books import BASE, ALT, read, verify_runtime
from stage4_recovery import frame


class SavedQuotes:
    def __init__(self,h):
        self.identity=h.identity
        path=ALT/"checkpoints/valuations.sqlite3"
        self.db=sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=60)

    def request(self,task,rec):
        key=key_for(task,self.identity)
        result=self.db.execute("select result from valuations where key=?",(key,)).fetchone()
        if result is None:
            raise ValueError("Candidate issue quote checkpoint is incomplete")
        rec.update(json.loads(result[0]))
        rec["valuation_key"]=key

    def flush(self):
        pass


def value_old(task):
    v,_=price(task)
    if v["status"]=="uncertified":
        _,terms,state,model,dfs,strike=task
        refined=value_accumulator(terms,state,model,strike_ratio=strike,discount_factors=dfs,
                                  discount_currency="USD",config=AccumulatorPdeConfig(max_refinements=4))
        v.update(status=refined.status,value=refined.value,pv_change_bp=refined.diagnostics.pv_change_bp)
    return v


def run(workers,warm_last=False):
    verify_runtime("accrual")
    h=inputs(ALT)
    identity=(h.identity,read(ALT/"fit_manifest.json")["fit_key"],"fixed-old-v1")
    store=SavedQuotes(h)
    try:
        new,contract=issue_book(h,store)
    finally:
        store.db.close()
    new=new.set_index("trade_id")
    old=frame(BASE,"accrual_issues").set_index("trade_id")
    common=old.issued & new.issued & old.name.eq("NKY") & old.strike_ratio.ne(new.strike_ratio)
    days=pd.read_csv(ALT/"smile_lineage.csv",parse_dates=["date"]).set_index("date")
    dates=days.index[~days.same_effective_inputs]
    m=frame(BASE,"accrual_unit_values")
    subset=m[m.trade_id.isin(old.index[common]) & m.date.isin(dates) & ~m.stopped & (m.remaining_fixings>0)].copy()
    if warm_last:
        # A second machine-local process may fill the end of the same full-key journal.
        # The main pass owns the final completeness check and publication.
        trade_ids=sorted(subset.trade_id.unique())
        subset=subset[subset.trade_id.isin(trade_ids[len(trade_ids)//2:])]
    print(len(subset),"fixed-old-strike valuations across",subset.trade_id.nunique(),"common NKY trades",flush=True)
    with sqlite3.connect(ALT/"checkpoints/fixed_terms.sqlite3",timeout=60) as db,ProcessPoolExecutor(max_workers=workers) as pool:
        db.execute("create table if not exists marks (key text primary key, result text)")
        rows=[]; pending={}
        def collect():
            completed,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in completed:
                key,info=pending.pop(f)
                v=f.result()
                with db:
                    db.execute("insert or ignore into marks values(?,?)",(key,json.dumps(v)))
                rows.append(dict(**info,**v))
        for tid in sorted(subset.trade_id.unique(),reverse=warm_last):
            g=subset[subset.trade_id==tid]
            terms,sched=contract[tid]
            leg=old.loc[tid]
            state=AccumulatorState.at_issue(terms,str(leg.issue.date()))
            native=h.closes["NKY_PX_LAST"].reindex(sched.fixings).to_numpy()
            for date in sorted(g.date):
                start=state.next_fixing(terms);end=sched.fixings.searchsorted(date,side="right")
                state,_=state.advance(terms,asof=str(date.date()),elapsed=(date-leg.issue).days/365,
                                      closes=native[start:end],strike_ratio=leg.strike_ratio)
                assert not state.stopped and state.history_complete
                row=h.market.panel.loc[date]
                rec=dict(date=date,trade_id=tid,strike_ratio=leg.strike_ratio)
                if not h.coverage.at[(date,"NKY"),"inputs_ok"]:
                    check=h.coverage.loc[(date,"NKY")]
                    if not check[["spot_ok","forwards_ok","smile_ok","discount_ok","quanto_ok"]].all():
                        rows.append(dict(**rec,status="missing_inputs",value=np.nan));continue
                    try:
                        fit,_=repaired_fit(row,"NKY","three_anchors")
                    except ValueError:
                        rows.append(dict(**rec,status="missing_fit",value=np.nan));continue
                    h.fits[date]["NKY"]=fit
                    h.coverage.at[(date,"NKY"),"inputs_ok"]=True
                horizon=sched.fixings[-1]
                model=marginal_model(h.market,h.fits,h.coverage,date,"NKY",horizon)
                if model.curve_times[-1]<terms.fixing_times[-1]-state.elapsed:
                    model=marginal_model(h.market,h.fits,h.coverage,date,"NKY",horizon+pd.Timedelta(days=1))
                dfs=np.exp(-row.rate*(terms.payment_times[state.outstanding_payments(terms)]-state.elapsed))
                task=("mark",terms,state,model,dfs,leg.strike_ratio)
                key=key_for(task,identity)
                rec["valuation_key"]=key
                found=db.execute("select result from marks where key=?",(key,)).fetchone()
                if found:
                    rows.append(dict(**rec,**json.loads(found[0])))
                else:
                    pending[pool.submit(value_old,task)]=(key,rec)
                    if len(pending)>=4*workers: collect()
            if len(rows)//500 != (len(rows)-len(g))//500:
                print("fixed old terms",len(rows),"/",len(subset),flush=True)
        while pending: collect()
    if warm_last:
        print("Tail checkpoint complete",len(rows),flush=True)
        return
    result=pd.DataFrame(rows).sort_values(["date","trade_id"])
    assert len(result)==len(subset) and not result.duplicated(["date","trade_id"]).any()
    result.loc[result.status.ne("ok"),"value"]=np.nan
    result.to_parquet(ALT/"fixed_old_terms_accrual_marks.parquet",index=False)
    print("fixed-old-terms completed",result.status.value_counts().to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3)
    p.add_argument("--warm-last",action="store_true",help="Fill checkpoints for the last half of common trades, in reverse trade order.")
    a=p.parse_args();run(a.workers,a.warm_last)
