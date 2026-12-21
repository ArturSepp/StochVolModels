"""Annual constrained family fits, held-out returns, estimator-matched HAC and joint block bootstrap."""
import argparse
import dataclasses
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

def setup(p):
    v=p/"replication/validation_candidates/20261205"
    sys.path.insert(0,str(v/"matf_equity_prior"))
    import equity_prior as prior
    old=prior.old
    books,prices,x,_=old.load_inputs(p,p/"replication/rosaa_snapshot")
    refs=pd.read_csv(v/"matf_rates_vol_nonpositive/annual_estimates.csv",parse_dates=["anchor_date","fit_date"])
    return prior,books,prices,x,refs

def family_fit(prior,prices,y,span):
    from factormodels.estimation._results import estimate_historical_alpha
    old=prior.old
    flags=pd.Series(False,index=y.columns)
    fm=old.PRODUCTION_CMA_MODEL.factor_model
    limits=old.compute_beta_loading_signs_for_matf(flags,flags,fm)
    limits["Rates Vol"]=-1.
    instr=pd.DataFrame({"FactorPrior1":"Equity","FactorPrior2":None},index=y.columns)
    eq=prior.build_factor_for_prior(instr,fm)
    spec=dataclasses.replace(old.SPEC,span_freq_dict={**old.SPEC.span_freq_dict,"ME":span})
    est=old.get_covar_estimator(spec,factors_beta_loading_signs=limits,factor_for_prior=eq)
    snap=est.fit_current(risk_factor_prices=prices,asset_returns_dict={"ME":y},cutoff=y.index[-1],
        precomputed_clusters={"ME":pd.Series(1,index=y.columns)},precomputed_asof=y.index[0],
        precomputed_linkages={"ME":None},precomputed_cutoffs={"ME":None})
    beta=snap.loadings.loc[y.columns,old.FACTORS].copy()
    assert beta["Rates Vol"].max()<1e-7 and beta["Private Equity"].abs().max()<1e-7
    beta["Rates Vol"]=beta["Rates Vol"].clip(upper=0)
    beta["Private Equity"]=0.
    return beta,snap.residuals[y.columns],estimate_historical_alpha(snap,alpha_span={"ME":span},asset_frequencies="ME")

def navs(p,out,books,mode):
    def wide(df):return df.pivot(index="date",columns="series",values="nav").sort_index()
    result={sc:wide(df.query("basis=='cash_backed' and composition=='individual'")) for sc,df in books.items()}
    result["main"]=result.pop("estimated_6m")
    if mode=="covered":return {"covered":wide(pd.read_parquet(out/"covered_daily.parquet"))}
    if mode=="boot":return {"main":result["main"]}
    with zipfile.ZipFile(p/"private/review_stage4_20261206/numerical_run.zip") as z:
        daily=pd.read_parquet(z.open(next(n for n in z.namelist() if n.endswith("daily_books.parquet"))),columns=["date","scenario","series","nav"])
    for sc in ("zero_margin","retry","upfront_cash","margin_32","margin_35"):
        result[sc]=wide(daily[daily.scenario==sc])
    with zipfile.ZipFile(p/"private/review_stage3_20261206/numerical_run.zip") as z:
        monthly=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith("monthly_books.csv"))),parse_dates=["date"])
    for sc,df in monthly.groupby("scenario"):
        if sc!="main":result[sc]=wide(df)
    return result

def run(a):
    from factorlasso.covariance._alpha_uncertainty import estimate_alpha_uncertainty
    prior,books,prices,inputs,refs=setup(a.project)
    families=prior.old.FAMILIES.copy()
    if a.mode=="covered":families={"Covered decumulator":["covered_low","covered_medium","covered_high"]}
    cases=navs(a.project,a.out,books,a.mode)
    factors=prior.old.FACTORS
    a.out.mkdir(exist_ok=True,parents=True)
    for sc,nav in cases.items():
        yall=np.log(nav.reindex(inputs.index)).diff().sub(inputs.usd_log_cash,axis=0)
        rows=[];held=[];draws=[]
        rounds=refs[["holding_year","anchor_date","fit_date","beta_span"]].drop_duplicates()
        for yr,start,end,span in rounds.itertuples(index=False,name=None):
            if a.mode=="boot" and (yr!=2026 or span!=120):continue
            if a.mode=="covered" and a.count and (yr!=2026 or span!=120):continue
            ix=inputs.loc[start:end].index
            x=inputs.loc[ix,factors].copy()
            x.iloc[0]=np.nan
            for fam,members in families.items():
                if not set(members)<=set(nav):continue
                y=yall.loc[ix,members].copy()
                y.iloc[0]=np.nan
                assert y.iloc[1:].notna().all().all(),(sc,yr)
                if a.count:
                    rng=np.random.default_rng(20261206)
                    for draw in range(a.offset+a.count):
                        n=len(ix)-1
                        order=(rng.integers(0,n,(n+5)//6)[:,None]+np.arange(6))%n
                        if draw<a.offset:continue
                        ii=order.ravel()[:n]+1
                        ys=y.copy()
                        ys.iloc[1:]=y.iloc[ii].values
                        steps=np.vstack([np.zeros(len(factors)),x.iloc[ii].values])
                        synthetic=pd.DataFrame(100*np.exp(steps.cumsum(axis=0)),index=ix,columns=factors)
                        beta,res,alpha=family_fit(prior,synthetic,ys,span)
                        for k in members:draws.append(dict(draw=draw,family=fam,series=k,alpha=alpha[k],**beta.loc[k].to_dict()))
                    print(sc,fam,"refit bootstrap",a.offset,a.count,flush=True)
                    continue
                beta,res,alpha=family_fit(prior,prices.loc[start:end],y,span)
                resid=(y-x@beta.T).iloc[1:]
                np.testing.assert_allclose(res.dropna().values,12*resid,atol=1e-7,rtol=0)
                w=(1-2/(1+span))**np.arange(len(resid)-1,-1,-1);w/=w.sum()
                r2=1-w@((resid-w@resid)**2)/(w@((y.iloc[1:]-w@y.iloc[1:])**2))
                results={}
                for h in (1,4,6,13):
                    hac=estimate_alpha_uncertainty(res,span,calendar=res.index.to_period("M").asi8,bandwidth=h)
                    np.testing.assert_allclose(alpha,hac.estimates,atol=1e-10)
                    results[h]=hac.diagnostics
                for k in members:
                    diag=results[6].loc[k]
                    rows.append(dict(scenario=sc,series=k,family=fam,year=yr,span=span,cutoff=end,
                        r2=r2[k],alpha=alpha[k],low=diag.lower,high=diag.upper,se=diag.standard_error,
                        n=diag.observations,ess=diag.effective_n,mass=diag.weight_mass,initialization=diag.initialization,
                        se_lag0=results[1].at[k,"standard_error"],se_lag3=results[4].at[k,"standard_error"],
                        se_lag12=results[13].at[k,"standard_error"],**beta.loc[k].to_dict()))
                if sc=="main":
                    original=refs.query("holding_year==@yr and beta_span==@span and family==@fam").set_index("series").loc[members]
                    np.testing.assert_allclose(original[factors],beta,atol=1e-7,rtol=0)
                    np.testing.assert_allclose(original.train_r2,r2,atol=1e-7)
                    np.testing.assert_allclose(original[f"stat_alpha_{span}"],alpha,atol=1e-7)
                nx=inputs.loc[inputs.index.year==yr,factors].dropna()
                for k in members:
                    predicted=nx@beta.loc[k]+alpha[k]/12
                    for day,value in predicted.items():held.append(dict(scenario=sc,series=k,year=yr,span=span,date=day,realized=yall.at[day,k],predicted=value,factor_only=value-alpha[k]/12))
        if draws:
            pd.DataFrame(draws).to_csv(a.out/f"boot_{sc}_{a.offset}.csv",index=False)
        else:
            assert rows
            pd.DataFrame(rows).to_csv(a.out/f"fits_{sc}.csv",index=False)
            pd.DataFrame(held).to_csv(a.out/f"holdout_{sc}.csv",index=False)
            print("Fitted",sc,len(rows),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("project",type=Path);parser.add_argument("out",type=Path)
    parser.add_argument("mode",choices=["annual","boot","covered"]);parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--count",type=int,default=0)
    run(parser.parse_args())

