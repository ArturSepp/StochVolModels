"""Re-estimate annual 120-month CMA alpha on the four jointly fitted BRC series."""
import dataclasses
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def run(p,folder):
    snap=p/"replication/rosaa_snapshot"
    studies=p/"replication/validation_candidates/20261205"
    sys.path.insert(0,str(studies/"matf_equity_prior"))
    import equity_prior as prior
    from factormodels.estimation._results import estimate_historical_alpha
    old=prior.old
    _,prices,inputs,_=old.load_inputs(p,snap)
    members=old.FAMILIES["BRC"]
    archive=pd.read_csv(studies/"matf_rates_vol_nonpositive/annual_estimates.csv",parse_dates=["fit_date","anchor_date"]).query("family=='BRC' and beta_span==120")
    df=pd.read_csv(folder/"analysis/monthly_books.csv",parse_dates=["date"],float_precision="round_trip")
    factor_model=old.PRODUCTION_CMA_MODEL.factor_model
    flags=pd.Series(False,index=members)
    limits=old.compute_beta_loading_signs_for_matf(flags,flags,factor_model);limits["Rates Vol"]=-1.
    instruments=pd.DataFrame({"FactorPrior1":"Equity","FactorPrior2":None},index=members)
    eq=prior.build_factor_for_prior(instruments,factor_model)
    fits=[]
    for sc,book in df.groupby("scenario"):
        nav=book.pivot(index="date",columns="series",values="nav").loc[inputs.index,members]
        monthly=np.log(nav).diff().sub(inputs.usd_log_cash,axis=0)
        for (date,anchor),control in archive.groupby(["fit_date","anchor_date"]):
            y=monthly.loc[anchor:date].copy();y.iloc[0]=np.nan
            model=old.get_covar_estimator(old.SPEC,factors_beta_loading_signs=limits,factor_for_prior=eq)
            result=model.fit_current(risk_factor_prices=prices.loc[anchor:date],asset_returns_dict={"ME":y},cutoff=date,
                precomputed_clusters={"ME":pd.Series(1,index=members)},precomputed_asof=anchor,
                precomputed_linkages={"ME":None},precomputed_cutoffs={"ME":None})
            assert result.loadings["Private Equity"].abs().max()<1e-7 and result.loadings["Rates Vol"].max()<1e-7
            a=estimate_historical_alpha(result,alpha_span={"ME":120},asset_frequencies="ME")
            for k in members:
                actual=control.set_index("series").loc[k,"stat_alpha_cma"]
                fits.append(dict(scenario=sc,series=k,fit_date=date,holding_year=date.year+1,annual_alpha=a[k],
                                   archived_alpha=actual,alpha_difference_bp=1e4*(a[k]-actual)))
        print("Refitted",sc,flush=True)
    out=pd.DataFrame(fits)
    print(out.query("scenario=='main'").alpha_difference_bp.abs().max(),"bp main control")
    assert out.query("scenario=='main'").alpha_difference_bp.abs().max()<.05
    out.to_csv(folder/"analysis/annual_alpha.csv",index=False)
    print(out.query("holding_year==2026 and series=='medium_70'").to_string(index=False))
if __name__=="__main__": run(*map(Path,sys.argv[1:]))

