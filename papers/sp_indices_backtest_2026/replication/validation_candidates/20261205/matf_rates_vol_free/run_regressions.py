"""Annual MATF sensitivity. Run with the external Rosaa research runtime."""
import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
import numpy as np
def ensure_parquet_reader():
    # Optional parquet reader from the external paper environment on this host.
    try:
        import pyarrow
    except ModuleNotFoundError:
        sys.path.append("C:/Python/StochVolModels312/Lib/site-packages")
        try:
            import pyarrow
        finally:
            sys.path.pop()
ensure_parquet_reader()
import pandas as pd

def run(paper, rosaa, out):
    ref = paper / "replication/validation_candidates/20261205/matf_equity_prior"
    sys.path[:0] = [str(rosaa / "src"), str(ref)]
    import equity_prior as prior
    from factormodels.estimation._results import estimate_historical_alpha
    old = prior.old
    frozen = json.loads((ref / "manifest.json").read_text())
    assert old.digest(ref / "annual_betas.csv") == frozen["output_sha256"]["annual_betas.csv"]
    assert old.digest(ref / "equity_prior.py") == frozen["code_sha256"]
    package_versions = {k: old.metadata.version(k) for k in frozen["packages"]}
    assert package_versions == frozen["packages"]
    h, prices, inputs, sources = old.load_inputs(paper, rosaa)
    for k,v in sources.items():
        assert frozen["sources"][k] == v, k
    ref0 = ref.parent / "matf_annual"
    pd.testing.assert_frame_equal(inputs, pd.read_parquet(ref0 / "monthly_factors.parquet"), check_exact=True)
    arc = pd.read_csv(ref / "annual_betas.csv", float_precision="round_trip", parse_dates=["fit_date","anchor_date"])
    arc = arc.query("scenario=='estimated_6m' and basis=='cash_backed' and composition=='individual' and method=='family_block'")
    nav = h["estimated_6m"].query("basis=='cash_backed' and composition=='individual'").pivot(index="date",columns="series",values="nav").loc[inputs.index]
    returns = np.log(nav).diff().sub(inputs.usd_log_cash,axis=0)
    logs, gate_archive, max_control, resid_error, alpha_error = [], [], 0, 0, 0
    for (day,family), block in arc.groupby(["fit_date","family"]):
        members=old.FAMILIES[family]
        block=block.set_index("series").loc[members]
        anchor=block.anchor_date.iloc[0]
        y=returns.loc[anchor:day,members].copy()
        x=inputs.loc[y.index,old.FACTORS].copy()
        y.iloc[0]=np.nan
        x.iloc[0]=np.nan
        xv,yv=x.iloc[1:],y.iloc[1:]
        n=len(yv)
        assert 60<=n<=120 and day==y.index.max() and day.month==12 and not yv.isna().any().any()
        for span in [120,60]:
            # Common sample isolates EWMA decay from truncation.
            w=(1-2/(1+span))**np.arange(n-1,-1,-1); w/=w.sum()
            slope,se,_=prior.marginal_hac(xv.Equity.to_numpy(),yv.to_numpy(),w)
            saved={}
            for rule in ["screened","free"]:
                excluded=tuple(old.SPEC.auto_sign_excluded_factors)+(("Rates Vol",) if rule=="free" else ())
                spec=dataclasses.replace(old.SPEC,span_freq_dict={**old.SPEC.span_freq_dict,"ME":span},auto_sign_excluded_factors=excluded)
                flags=pd.Series(False,index=members)
                factor=old.PRODUCTION_CMA_MODEL.factor_model
                signs=old.compute_beta_loading_signs_for_matf(flags,flags,factor)
                assert signs["Rates Vol"].isna().all() and signs["Private Equity"].eq(0).all()
                mapped=prior.build_factor_for_prior(pd.DataFrame({"FactorPrior1":"Equity","FactorPrior2":None},index=members),factor)
                assert mapped.eq("Equity").all()
                est=old.get_covar_estimator(spec,factors_beta_loading_signs=signs,factor_for_prior=mapped)
                group=pd.Series(1,index=members)
                res=est.fit_current(risk_factor_prices=prices.loc[anchor:day],asset_returns_dict={"ME":y},cutoff=day,precomputed_clusters={"ME":group},precomputed_asof=anchor,precomputed_linkages={"ME":None},precomputed_cutoffs={"ME":None})
                model=est.lasso_model
                model.fit(x=x,y=y,external_clusters=group)
                beta=res.loadings.loc[members,old.FACTORS].copy()
                np.testing.assert_allclose(model.estimated_betas,beta,atol=1e-8,rtol=0)
                g=model.derived_signs_.loc[members,old.FACTORS]
                if rule=="free":
                    assert g["Rates Vol"].isna().all() and not model.nonneg
                    pd.testing.assert_frame_equal(g.drop(columns="Rates Vol"),saved["signs"].drop(columns="Rates Vol"))
                    np.testing.assert_allclose(model.sign_block_weights_,saved["penalty"])
                else:
                    saved={"signs":g,"penalty":model.sign_block_weights_.copy()}
                assert g["Private Equity"].eq(0).all() and beta["Private Equity"].abs().max()<1e-6
                diag=model.prior_bound_diagnostics_.set_index("asset").loc[members]
                np.testing.assert_allclose(diag.reference_beta,slope,atol=1e-11)
                np.testing.assert_allclose(diag.se_hac,se,atol=1e-11)
                assert diag.factor.eq("Equity").all() and diag.hac_lags.eq(3).all() and diag.n_std.eq(1).all()
                assert np.min(np.sign(slope)*beta.Equity-np.maximum(0,abs(slope)-se)) > -1e-6
                beta["Private Equity"]=0.
                a=model.alpha_const_.loc[members]
                eps=yv-xv@beta.T
                den=w@(yv-w@yv).pow(2)
                r2=1-(w@(eps-a).pow(2))/den
                # Keep exact producer observations, scaling and initialization.
                assert res.residuals is not None and res.residual_metadata.residual_scale.eq(12).all()
                rr=res.residuals.loc[:,members].dropna(how="all")
                np.testing.assert_array_equal(rr.index,yv.index)
                rawerr=np.max(abs(rr.to_numpy()-12*eps.to_numpy()))
                resid_error=max(resid_error,float(rawerr))
                assert rawerr < 1e-7,rawerr
                alpha={}
                for asp in [60,120]:
                    alpha[asp]=estimate_historical_alpha(res,alpha_span={"ME":asp},asset_frequencies="ME").loc[members]
                    # Derive expected values independently of the snapshot alpha routine.
                    native=res.residuals.loc[:,members]
                    rho=1-2/(1+asp)
                    check=native.iloc[0].fillna(0.).to_numpy()
                    for obs in native.iloc[1:].to_numpy():
                        check=np.where(np.isfinite(obs),rho*check+(1-rho)*obs,check)
                    delta=np.max(abs(check-alpha[asp]))
                    alpha_error=max(alpha_error,float(delta))
                    assert delta<1e-12
                if span==120 and rule=="screened":
                    deltas=np.r_[np.asarray(beta-block[old.FACTORS]).ravel(),r2-block.train_r2,a-block.monthly_alpha]
                    max_control=max(max_control,float(np.abs(deltas).max()))
                    assert max_control<1e-7,max_control
                row=beta.copy()
                row["train_r2"]=r2
                row["alpha_intercept_pa"]=12*a
                row["stat_alpha_60"]=alpha[60]
                row["stat_alpha_120"]=alpha[120]
                row["equity_prior"]=slope
                row["equity_prior_se"]=se
                common=dict(family=family,holding_year=day.year+1,fit_date=day,anchor_date=anchor,months_fit=n,beta_span=span,rates_vol_rule=rule)
                logs.append(row.rename_axis("series").reset_index().assign(**common))
                gate_archive.append(g.rename_axis("series").reset_index().assign(**common))
        print(f"{day.date()} {family}",flush=True)
    df=pd.concat(logs,ignore_index=True)
    gates=pd.concat(gate_archive,ignore_index=True)
    assert len(df)==440 and not df.duplicated(["series","holding_year","beta_span","rates_vol_rule"]).any()
    out.mkdir(exist_ok=True,parents=True)
    df.to_csv(out/"annual_estimates.csv",index=False)
    gates.to_csv(out/"annual_signs.csv",index=False)
    measures=old.FACTORS+["train_r2","stat_alpha_60","stat_alpha_120","alpha_intercept_pa"]
    key=["family","series","holding_year","beta_span"]
    pair=df.pivot(index=key,columns="rates_vol_rule",values=measures)
    tidy=pd.concat({measure:pd.DataFrame({"screened":pair[measure].screened,"free":pair[measure].free,"change":pair[measure].free-pair[measure].screened}) for measure in measures},names=["measure"]).reset_index()
    tidy.to_csv(out/"paired_estimates.csv",index=False)
    tidy.groupby(["family","holding_year","beta_span","measure"])[["screened","free","change"]].mean().reset_index().to_csv(out/"annual_family_means.csv",index=False)
    manifest=dict(scope="estimated_6m, cash_backed, individual, family_block, 2% issuance",fits=132,index_fits=len(df),holding_years="2016-2026",common_windows="archived 62 to 120 monthly returns",source_hashes=sources,reference_control=old.digest(ref/"annual_betas.csv"),versions=package_versions,control_max_absolute_error=max_control,native_annual_residual_check=resid_error,native_stat_alpha_check=alpha_error,raw_coefficient_precision="all digits retained; explicit PE zero after solver tolerance check",code=old.digest(Path(__file__)))
    manifest["files"]={p.name:old.digest(p) for p in out.glob("*.csv")}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({k:manifest[k] for k in ["fits","index_fits","control_max_absolute_error","native_annual_residual_check"]}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("paper","rosaa","out"): p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
