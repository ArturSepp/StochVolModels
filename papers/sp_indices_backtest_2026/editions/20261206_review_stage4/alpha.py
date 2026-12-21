"""Refit the 120-month MATF family model and solve the 70% BRC zero-alpha margin."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.optimize import brentq

def run(p,out):
    v=p/"replication/validation_candidates";s=v/"20261205";snap=p/"replication/rosaa_snapshot"
    sys.path.insert(0,str(s/"matf_equity_prior"))
    import equity_prior as prior
    from factormodels.estimation._results import estimate_historical_alpha
    old=prior.old;_,prices,inputs,_=old.load_inputs(p,snap)
    archive=pd.read_csv(s/"matf_rates_vol_nonpositive/annual_estimates.csv",parse_dates=["fit_date","anchor_date"]).query("beta_span==120")
    src=pd.read_parquet(out/"daily_books.parquet",columns=["date","series","scenario","nav","fee"])
    rows=[];solutions=[]
    def fit(nav,fam,sc,fee,year):
        members=old.FAMILIES[fam];control=archive.query("family==@fam and holding_year==@year")
        anchor,day=control.anchor_date.iat[0],control.fit_date.iat[0]
        y=np.log(nav.loc[inputs.index,members]).diff().sub(inputs.usd_log_cash,axis=0).loc[anchor:day].copy();y.iloc[0]=np.nan
        model=old.PRODUCTION_CMA_MODEL.factor_model;flags=pd.Series(False,index=members)
        signs=old.compute_beta_loading_signs_for_matf(flags,flags,model);signs["Rates Vol"]=-1
        eq=prior.build_factor_for_prior(pd.DataFrame({"FactorPrior1":"Equity","FactorPrior2":None},index=members),model)
        est=old.get_covar_estimator(old.SPEC,factors_beta_loading_signs=signs,factor_for_prior=eq)
        result=est.fit_current(risk_factor_prices=prices.loc[anchor:day],asset_returns_dict={"ME":y},cutoff=day,precomputed_clusters={"ME":pd.Series(1,index=members)},
                         precomputed_asof=anchor,precomputed_linkages={"ME":None},precomputed_cutoffs={"ME":None})
        assert result.loadings["Private Equity"].abs().max()<1e-7 and result.loadings["Rates Vol"].max()<1e-7
        a=estimate_historical_alpha(result,alpha_span={"ME":120},asset_frequencies="ME")
        for k in members:
            base=control.set_index("series").at[k,"stat_alpha_cma"]
            if sc=="main":assert abs(a[k]-base)<1e-7
            rows.append(dict(family=fam,series=k,scenario=sc,fee=fee,fit_date=day,holding_year=year,alpha=a[k],difference_bp=(a[k]-base)*1e4))
        return a
    for sc,group in src.groupby("scenario"):
        nav=group.pivot(index="date",columns="series",values="nav");fee=group.fee.iat[0]
        for fam,m in old.FAMILIES.items():
            if set(m).issubset(nav):
                for year in ([2026] if sc.startswith("margin_") else sorted(archive.holding_year.unique())):
                    fit(nav,fam,sc,fee,year)
        print("Refitted",sc,flush=True)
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
    ref=src.query("scenario=='main'").pivot(index="date",columns="series",values="nav")
    np.testing.assert_allclose(margin_nav(.02),ref.loc[grid,old.FAMILIES["BRC"]],atol=1e-8,rtol=0)
    def f(m):
        a=fit(margin_nav(m),"BRC","break_even_search",m,2026)["medium_70"]
        solutions.append(dict(margin=m,alpha=a));return a
    root=brentq(f,.02,.045,xtol=1e-7);err=f(root)
    assert abs(err)<1e-6
    pd.DataFrame(rows).to_csv(out/"analysis/annual_alpha.csv",index=False)
    pd.DataFrame(solutions).to_csv(out/"analysis/break_even.csv",index=False)
    print("Zero alpha margin",root,"residual",err)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

