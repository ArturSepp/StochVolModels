"""Quote unfilled single-name legs and replay native fixings, earned cash and live marks."""
from pathlib import Path
import json,sqlite3,sys
import numpy as np
import pandas as pd

def run(p,out):
    rep=p/"replication";v=rep/"validation_candidates";e=v/"20261128/estimated_6m_replay/estimated_6m"
    b=v/"20261203/embedded_fee_2pct"
    sys.path[:0]=[str(b/"code"),str(rep)]
    import price_fee as pf
    from accumulator_events import make_schedule,replay,reconcile
    from stochvolmodels.products.accumulator import AccumulatorDirection
    from svm_brc_inputs import load_market,read_panel,joint_days,TENORS,STRIKES
    m=load_market(e/"market_cache");lo=read_panel(rep/".market_cache/local_closes_lows.csv")
    cov=pd.read_csv(rep/"accumulator_stage4/input_coverage.csv",parse_dates=["date","risk_week"]).set_index(["date","name"])
    s=json.loads((e/"fit_manifest.json").read_bytes());joint=joint_days(m.local)
    with sqlite3.connect((e/"checkpoints/replay.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        fits={pd.Timestamp(d):json.loads(x) for d,x in db.execute("select day,data from fits where key=?",(s["fit_key"],))}
    pf.SNAPSHOTS=[];pf.TERMS={}
    def snapshot(day,n):
        r=m.panel.loc[day];f=fits[day][n];c=cov.loc[day,n];ok=f["status"]=="ok"
        assert c.risk_week<=day and c.quanto_ok
        levels=(r[n],*[r[f"{n}_{t}_F"] for t in TENORS])
        x=f["x"] if ok else [];vol=f["vol"] if ok else [r[f"{n}_180_{k}"] for k in STRIKES]
        pf.SNAPSHOTS.append((str(day.date()),n,levels,c.fx_vol,c.equity_fx,r.rate,ok,tuple(x),tuple(vol)))
        return len(pf.SNAPSHOTS)-1
    q=pd.read_parquet(b/"estimated_6m/accrual_issues.parquet")
    attempts=[];issues=[];marks=[];payments=[];events=[]
    for a in q[~q.issued].itertuples():
        n=a.name;slot=pd.Timestamp(a.issue);mat=pd.Timestamp(a.maturity)
        for k,day in enumerate(m.panel.index[m.panel.index>slot][:5],1):
            ok=fits[day][n]["status"]=="ok";reason=fits[day][n]["status"]
            if ok:
                i=snapshot(day,n);schedule=make_schedule(day,mat,m.local[n],joint)
                spot=m.panel.at[day,n];t=schedule.terms(n,AccumulatorDirection(a.side),spot,100.)
                tid=f"{day.date()}_{n}_{a.side}";pf.TERMS[tid]=(t,day,mat)
                model=pf.model_for(i,(mat-day).days);df=np.exp(-m.panel.at[day,"rate"]*t.payment_times)
                gross=pf.engine.quote_accumulator_strike(t,model,discount_factors=df,discount_currency="USD")
                ok=gross.status=="ok";reason=str(gross.status)
                if ok:
                    try:_,_,strike,residual,change,_,_,_=pf.quote_job((tid,i,gross.strike_ratio))
                    except ValueError as ex:ok=False;reason=str(ex)
            attempts.append(dict(slot=slot,date=day,attempt=k,name=n,side=a.side,accepted=ok,reason=reason))
            if ok:break
        if not ok:continue
        issues.append(dict(slot=slot,issue=day,maturity=mat,name=n,side=a.side,contract=tid,spot=spot,strike=strike,
            gross_strike=gross.strike_ratio,pv_residual=residual,change_bp=change,n_fixings=len(schedule.fixings),
            first_fixing=schedule.fixings[0],last_fixing=schedule.fixings[-1],first_payment=schedule.payments[0]))
        ev,_=replay(schedule,t,strike,lo[n+"_PX_LAST"],mat)
        pm=reconcile(schedule,t,strike,lo[n+"_PX_LAST"],mat,ev)
        assert ev.history_complete.all() and pm.payment.notna().all()
        events.append(ev);payments.append(pm.assign(contract=tid,payout=pm.payment/100))
        fx=ev[ev.event.eq("fixing")];hit=fx.loc[fx.status.eq("knock_out"),"date"].min()
        for dt in m.panel.index[(m.panel.index>=day)&(m.panel.index<mat)]:
            fixed=fx[fx.date.le(dt)&fx.payment_date.gt(dt)]
            due=(fixed.fixed_cash*np.exp(-m.panel.at[dt,"rate"]*(fixed.payment_date-dt).dt.days/365)).sum()/100
            live=dt>day and (pd.isna(hit) or dt<hit) and dt<schedule.fixings[-1]
            future=0.;deep=False;repaired=False;change=0.
            if live:
                j=snapshot(dt,n)
                _,_,_,future,change,deep=pf.mark_job((tid,j,strike));future/=100
                repaired=not pf.SNAPSHOTS[j][6]
            marks.append(dict(date=dt,contract=tid,unit_pv=due+future if dt!=day else -.02,earned_unpaid_pv=due,
                    future_fixing_pv=future,unit_reconstructed=deep or repaired,change_bp=change))
        print(n,a.side,slot.date(),day.date(),flush=True)
    out.mkdir(exist_ok=True,parents=True)
    for n,df in (("attempts",pd.DataFrame(attempts)),("issues",pd.DataFrame(issues)),("marks",pd.DataFrame(marks)),("payments",pd.concat(payments)),("events",pd.concat(events))):
        df.to_parquet(out/("accrual_"+n+".parquet"),index=False)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

