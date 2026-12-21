"""Reprice the fee sensitivity on archived marks using the revised BRC prior."""
import sys,numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import brentq
P,O=map(lambda a:Path(a).resolve(),sys.argv[1:])
sys.path[:0]=[str(Path(__file__).resolve().parent),str(P/'editions/20261206_review_stage5')]
from matf import setup
from model import family_fit
def run(p,out):
    prior,books,prices,inputs,refs=setup(p)
    old=prior.old
    v=p/'replication/validation_candidates'
    cfg=refs.query('holding_year==2026 and beta_span==120').iloc[0]
    start,end=cfg.anchor_date,cfg.fit_date
    solutions=[]
    e=v/"20261128/estimated_6m_replay/estimated_6m";b=v/"20261203/embedded_fee_2pct/estimated_6m"
    q=pd.read_parquet(b/"brc_issues.parquet");v0=pd.read_parquet(e/"brc_position_values.parquet");pay=pd.read_parquet(e/"brc_payments.parquet")
    dates=inputs.index;scheduled=set(pd.to_datetime(q.day));grid=pd.DatetimeIndex(sorted(set(dates)|scheduled))
    grid=grid[grid<=dates[-1]];assert set(pd.to_datetime(pay.day)[pd.to_datetime(pay.day)<=grid[-1]]).issubset(grid)
    bil=pd.read_csv(v/"20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",index_col="date",parse_dates=True).BIL_TR.loc[grid].pct_change().fillna(0).values
    def margin_nav(fee):
        nav={}
        for series in old.FAMILIES["BRC"]:
            qq=q[q.label.eq(series)].copy().set_index("day");cq=(qq.coupon-fee/qq.discount).to_dict();fund=qq.issued.to_dict()
            ps=pay[pay.label.eq(series)]
            tt={r.day:(r.issue,r.observed_redemption+cq[r.issue]) for r in ps.itertuples()}
            cs=np.full(12,100/12);quant={};cash=[]
            for day,r in zip(grid,bil):
                d=str(day.date());cs+=cs.clip(min=0)*r
                if d in tt:
                    issue,amount=tt[d];cs[pd.Timestamp(issue).month-1]+=quant[issue]*amount
                if fund.get(d,False):
                    quant[d]=cs[day.month-1];cs[day.month-1]=0.
                cash.append(cs.sum())
            marks=v0[v0.series.eq(series)&v0.date.isin(grid.strftime("%Y-%m-%d"))].copy()
            frac=(pd.to_datetime(marks.date)-pd.to_datetime(marks.issue))/(pd.to_datetime(marks.payment)-pd.to_datetime(marks.issue))
            marks["pv"]=(marks.unit_pv+frac*(marks.issue.map(cq)-marks.coupon))*marks.issue.map(quant)
            assert marks.pv.notna().all()
            positions=marks.groupby("date").pv.sum().reindex(grid.strftime("%Y-%m-%d"),fill_value=0)
            nav[series]=np.array(cash)+positions.to_numpy()
        return pd.DataFrame(nav,index=grid)
    ref=books['estimated_6m'].query("basis=='cash_backed' and composition=='individual'").pivot(index='date',columns='series',values='nav')
    np.testing.assert_allclose(margin_nav(.02),ref.loc[grid,old.FAMILIES["BRC"]],atol=1e-8,rtol=0)
    def f(m):
        y=np.log(margin_nav(m).loc[inputs.index]).diff().sub(inputs.usd_log_cash,axis=0).loc[start:end].copy()
        y.iloc[0]=np.nan
        b,_,alpha=family_fit(prior,prices.loc[start:end],y,120)
        a=alpha['medium_70']
        solutions.append(dict(margin=m,alpha=a,**b.loc['medium_70'].to_dict()))
        return a
    f(.0157)
    root=brentq(f,.02,.045,xtol=1e-7)
    err=f(root)
    assert abs(err)<1e-6
    assert abs(solutions[1]['alpha']-pd.read_csv(out/'annual.csv').query("series=='medium_70' and year==2026 and span==120").alpha.iat[0])<1e-7
    pd.DataFrame(solutions).to_csv(out/'break_even.csv',index=False)
    print('Zero alpha margin',root,'residual',err)
run(P,O)

