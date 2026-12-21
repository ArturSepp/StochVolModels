"""Production long-only constraints shared by all BRC and autocall refits."""
import dataclasses
import pandas as pd
positive=['Equity','Rates','Credit IG','Credit HY','Credit EM','Carry FX']
def family_fit(prior,prices,y,span):
    from factormodels.estimation._results import estimate_historical_alpha
    old=prior.old
    flags=pd.Series(False,index=y.columns)
    fm=old.PRODUCTION_CMA_MODEL.factor_model
    limits=old.compute_beta_loading_signs_for_matf(~flags,flags,fm)
    assert (limits[positive]==1).all().all() and limits['Private Equity'].eq(0).all()
    assert limits['Rates Vol'].eq(-1).all() and limits[['Inflation','Commodities','Fx']].isna().all().all()
    instr=pd.DataFrame({"FactorPrior1":"Equity","FactorPrior2":None},index=y.columns)
    eq=prior.build_factor_for_prior(instr,fm)
    spec=dataclasses.replace(old.SPEC,span_freq_dict={**old.SPEC.span_freq_dict,"ME":span})
    est=old.get_covar_estimator(spec,factors_beta_loading_signs=limits,factor_for_prior=eq)
    snap=est.fit_current(risk_factor_prices=prices,asset_returns_dict={"ME":y},cutoff=y.index[-1],
        precomputed_clusters={"ME":pd.Series(1,index=y.columns)},precomputed_asof=y.index[0],
        precomputed_linkages={"ME":None},precomputed_cutoffs={"ME":None})
    beta=snap.loadings.loc[y.columns,old.FACTORS].copy()
    assert beta["Rates Vol"].max()<1e-7 and beta["Private Equity"].abs().max()<1e-7
    assert beta[positive].min().min()>-1e-7, beta
    beta[positive]=beta[positive].clip(lower=0)
    beta["Rates Vol"]=beta["Rates Vol"].clip(upper=0)
    beta["Private Equity"]=0.
    return beta,snap.residuals[y.columns],estimate_historical_alpha(snap,alpha_span={"ME":span},asset_frequencies="ME")



