"""Reprice matched mandates, decompose both risks and returns and replay client and portfolio stress."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from matf import navs

SP=["medium_70","accumulator_medium","decumulator_medium"]
WINDOWS={"selloff":("2020-01-31","2020-03-31"),"rally":("2024-01-31","2025-01-31")}
def native_check(a,cov,g,lim,share,measure,target,reference):
    from optimalportfolios import (Constraints,GroupLowerUpperConstraints,ConstraintEnforcementType,
        wrapper_maximise_alpha_over_tre,wrapper_max_return_target_vol)
    groups=g.loc[:,g.ne(0).any()]
    gc=GroupLowerUpperConstraints(group_loadings=groups,group_min_allocation=lim.loc[groups.columns,"min"],
        group_max_allocation=lim.loc[groups.columns,"max"])
    con=Constraints(min_weights=a["floor"],group_lower_upper_constraints=gc,
        constraint_enforcement_type=ConstraintEnforcementType.FORCED_CONSTRAINTS,
        tracking_err_vol_constraint=target if measure=="te" else None)
    mu=a.mu0+share*a.sp_alpha
    if measure=="te":
        w,status=wrapper_maximise_alpha_over_tre(pd_covar=cov,alphas=mu,benchmark_weights=a.benchmark,constraints=con,weights_0=a.benchmark)
    else:
        w,status=wrapper_max_return_target_vol(pd_covar=cov,expected_returns=mu,target_vol=target,constraints=con,weights_0=a.benchmark)
    assert status.accepted
    z=w-a.benchmark if measure=="te" else w
    risk=np.sqrt(z@cov@z)
    delta=(w-reference)@mu
    assert abs(delta)<5e-6 and risk<target+3e-6
    return dict(status=status.status,return_difference_bp=delta*1e4,risk_minus_cap_bp=(risk-target)*1e4,
                largest_weight_difference_pp=(w-reference).abs().max()*100)

def run(p,out):
    base=p/"replication/validation_candidates"
    f=base/"20261205/classic_usd_mod_frontiers"
    sys.path.insert(0,str(f/"code"))
    from frontiers import Frontier
    desk=pd.read_csv(f/"asset_inputs.csv",index_col=0)
    inc=desk.index[:-3]
    qc=json.loads((f/"run.json").read_text())
    q3=p/"replication/rosaa_snapshot/resources/global_saa_universe_data_cmas_usd_2026q3.xlsx"
    tabs=pd.read_excel(q3,sheet_name=["y_betas","factor_cmas","x_covar","total_returns"],index_col=0)
    F=tabs["x_covar"];prem=tabs["factor_cmas"].base
    factors=list(F.index)
    conventional=tabs["total_returns"][inc].copy()
    conventional.index=pd.DatetimeIndex(conventional.index).to_period("M")
    cash=qc["usd_cash"]
    refs=pd.read_csv(f/"frontiers.csv")
    mats={s:(pd.read_csv(f/f"group_loadings_{s}.csv",index_col=0),pd.read_csv(f/f"group_limits_{s}.csv",index_col=0)) for s in ("S1","S2","S3")}
    x=pd.read_parquet(base/"20261205/matf_annual/monthly_factors.parquet")
    if "date" in x:x=x.set_index("date")
    x=x.loc[:"2026-09-30"]
    books={s:pd.read_parquet(base/f"20261203/embedded_fee_2pct/{s}/daily.parquet",columns=["date","series","basis","composition","nav"]) for s in ("baseline","substitution_90d","estimated_6m")}
    nav=navs(p,out,books,"annual")
    covdaily=pd.read_parquet(out/"covered_daily.parquet")
    covered=covdaily.pivot(index="date",columns="series",values="nav")
    fits=pd.concat([pd.read_csv(z) for z in sorted(out.glob("fits_*.csv"))]).query("year==2026 and span==120")
    assert set(fits.scenario)==set(nav)|{"covered"}
    refits=pd.concat([pd.read_csv(z) for z in sorted(out.glob("boot_*.csv"))])
    refits["premium"]=refits[factors]@prem
    boot=refits.pivot(index="draw",columns="series",values="alpha")
    boot_prem=refits.pivot(index="draw",columns="series",values="premium")
    assert boot.shape==(400,13) and boot.notna().all().all()
    coverage=covdaily.query("series=='covered_medium'").set_index("date").loc[x.index[-1]]
    sel=pd.read_csv(f/"matched_results.csv").query("case=='No SP' and risk_model=='orthogonal' and measure!='return'")
    budget={r.point:(r.measure,r.policy,r.target) for r in sel.itertuples()}
    ctl_stress=pd.read_csv(f/"stress_windows.csv")
    portfolio=[];weights=[];attr=[];client=[];grid=[];ctrl={};inputrows=[];funding=[];native=[]
    for sc,history in {"main":nav["main"],**nav,"covered":covered}.items():
        for k in history:
            for window,(start,end) in WINDOWS.items():
                g=history[k].loc[start:end];ret=g.iloc[-1]/g.iloc[0]-1
                assert g.index[0]==pd.Timestamp(start) and g.index[-1]==pd.Timestamp(end)
                client.append(dict(scenario=sc,series=k,window=window,closes=len(g),return_usd=ret,client_pp=20*ret,
                                   drawdown=(g/g.cummax()-1).min(),opening_to_trough_pp=20*(g/g.iloc[0]-1).min()))
        if sc=="covered":continue
        # Input changes apply only to repriced families. Other names retain the main case.
        latest=fits.query("scenario=='main'").set_index("series").copy()
        alt=fits[fits.scenario==sc].set_index("series")
        latest.loc[alt.index]=alt
        covered_fit=fits.query("scenario=='covered'").set_index("series")
        latest=pd.concat([latest,covered_fit])
        levels=nav["main"].reindex(x.index).copy()
        levels.loc[:,history.columns]=history.reindex(x.index)
        levels=levels.join(covered.loc[x.index])
        candidates=SP+["covered_medium"]
        betas=pd.concat([tabs["y_betas"].loc[inc,factors],latest.loc[candidates,factors]])
        resid=np.log(levels[candidates]).diff().sub(x.usd_log_cash,axis=0).iloc[-120:]-x[factors].iloc[-120:]@betas.loc[candidates].T
        assert resid.notna().all().all()
        wt=(1-2/121)**np.arange(119,-1,-1);wt/=wt.sum()
        var=pd.concat([desk.loc[inc,"residual_variance"],12*(wt@((resid-wt@resid)**2))])
        cov=betas@F@betas.T+np.diag(var)
        a=desk.reindex(betas.index).copy()
        a.loc["covered_medium"]=["Financed covered decumulator","Structured products",0,0,0,0,0,0,0]
        a.loc[candidates,"sp_alpha"]=latest.loc[candidates,"alpha"]
        a.loc[candidates,"mu0"]=cash+betas.loc[candidates]@prem
        a["residual_variance"]=var
        a["vol"]=np.sqrt(np.diag(cov));a["equity_beta"]=betas.Equity
        archived=pd.read_csv(f/"covariance_annual.csv",index_col=0)
        np.testing.assert_allclose(cov.loc[inc,inc],archived.loc[inc,inc],atol=1e-14)
        if sc=="main":
            np.testing.assert_allclose(cov.loc[desk.index,desk.index],archived,atol=1e-9)
            np.testing.assert_allclose(a.loc[desk.index,["mu0","sp_alpha"]],desk[["mu0","sp_alpha"]],atol=1e-8)
        for k in candidates:inputrows.append(dict(scenario=sc,series=k,mu0=a.at[k,"mu0"],alpha=a.at[k,"sp_alpha"],variance=var[k],**betas.loc[k].to_dict()))
        stress={}
        for window,(start,end) in WINDOWS.items():
            groups=conventional.loc[pd.period_range(start,end,freq="M")[1:]]
            hist=history.loc[[start,end]].copy()
            with_main=nav["main"].loc[[start,end]].copy()
            with_main.loc[:,hist.columns]=hist
            gross=with_main.join(covered.loc[[start,end]])
            stress[window]=pd.concat([(1+groups).prod()-1,(gross.iloc[-1]/gross.iloc[0]-1)[candidates]])
        sets={"original":SP,"exclude_dec":SP[:2],"covered":SP[:2]+["covered_medium"]}
        if sc=="main":sets={"no_sp":[],**sets}
        else:sets={"original":SP}
        for universe,sp in sets.items():
            ids=list(inc)+sp
            for share in ([0.] if not sp else [0.,.5,1.]):
                for measure,sheet in (("vol","S1"),("te","S1"),("te","S2"),("te","S3")):
                    G,L=mats[sheet];G=G.copy()
                    G.loc["covered_medium"]=G.loc["decumulator_medium"].copy()
                    # Look through to actual unhedged share holdings and reserved cash at the CMA date.
                    for name,group in (("SPX","Equities North America"),("SX5E","Equities Europe ex UK, CH"),("NKY","Equities Japan"),("cash","Money Market"),("equity","Equities")):
                        G.at["covered_medium",group]=coverage[name]/coverage.nav
                    model=Frontier(a.loc[ids],cov,G,L,share,.1 if sp else 0.,measure)
                    points={t:label for label,(m,s,t) in budget.items() if (m,s)==(measure,sheet)}
                    targets=set(points)
                    if sc=="main" and sheet=="S1":
                        common=refs.query("case=='No SP' and measure==@measure").target
                        targets.update(common)
                    for target in sorted(targets):
                        metrics,w=model.solve("maxret",target)
                        stamp=dict(scenario=sc,universe=universe,admission=share,measure=measure,sheet=sheet,target=target)
                        grid.append({**stamp,**metrics})
                        if target not in points:continue
                        key=points[target];stamp.update(point=key)
                        if sc=="main" and universe in ("covered","exclude_dec"):
                            check=native_check(a.loc[ids],cov.loc[ids,ids],G.loc[ids],L,share,measure,target,w)
                            native.append({**stamp,**check})
                        if universe=="no_sp":ctrl[key]=(metrics,w)
                        ref,old=ctrl[key]
                        w0=old.reindex(ids,fill_value=0);dw=w-w0
                        if universe=="no_sp":np.testing.assert_allclose(metrics["expected_return"],sel.set_index("point").at[key,"expected_return"],atol=1e-7)
                        gain=metrics["expected_return"]-ref["expected_return"]
                        assert gain> -2e-7
                        ret_signed=(a.loc[ids,"mu0"]+share*a.loc[ids,"sp_alpha"])*w
                        systematic=(w@betas.loc[ids])*prem
                        residual_return=w@(a.loc[ids,"mu0"]-betas.loc[ids]@prem)
                        alpha_return=share*w@a.loc[ids,"sp_alpha"]
                        np.testing.assert_allclose([ret_signed.sum(),systematic.sum()+residual_return+alpha_return],metrics["expected_return"],atol=1e-12)
                        for keyrisk,z in [("volatility",w),("tracking_error",w-a.loc[ids,"benchmark"])]:
                            sigma=metrics[keyrisk];bt=z@betas.loc[ids]
                            risk=bt*(F@bt)/sigma; specific=z.pow(2)@var[ids]/sigma
                            np.testing.assert_allclose(risk.sum()+specific,sigma,atol=1e-12)
                            for factor,val in pd.concat([risk,pd.Series({"Residual":specific})]).items():
                                attr.append(dict(**stamp,metric=keyrisk,component=factor,value=val))
                        for factor,val in pd.concat([systematic,pd.Series({"Cash and incumbent nonfactor CMA":residual_return,"Admitted SP alpha":alpha_return})]).items():
                            attr.append(dict(**stamp,metric="return",component=factor,value=val))
                        shocks={}
                        for window,r in stress.items():
                            shocks[window]=w@r[ids];shocks[window+"_delta"]=dw@r[ids]
                            if sc=="main" and universe in ("original","no_sp"):
                                case="No SP" if not sp else f"SP alpha {share:.0%}"
                                refrow=ctl_stress[(ctl_stress.point==key)&(ctl_stress.case==case)&(ctl_stress.start==WINDOWS[window][0])]
                                np.testing.assert_allclose(shocks[window],refrow.window_return.iat[0],atol=2e-5)
                            for k in ids:funding.append(dict(**stamp,window=window,asset=k,name=a.at[k,"name"],weight=w[k],change=dw[k],stress_change=dw[k]*r[k]))
                        for k in ids:weights.append(dict(**stamp,asset=k,weight=w[k],change=dw[k]))
                        if sc=="main":
                            if sp:
                                draws=gain+share*((boot[sp]-a.loc[sp,"sp_alpha"])@w[sp])
                                alo,ahi=np.quantile(draws,[.025,.975])
                                draws+=(boot_prem[sp]-betas.loc[sp]@prem)@w[sp]
                                lo,hi=np.quantile(draws,[.025,.975])
                            else:lo=hi=alo=ahi=gain
                        else:lo=hi=alo=ahi=np.nan
                        portfolio.append(dict(**stamp,**metrics,gain_bp=gain*1e4,sp_weight=w[sp].sum(),gain_low_bp=lo*1e4,gain_high_bp=hi*1e4,alpha_only_low_bp=alo*1e4,alpha_only_high_bp=ahi*1e4,**shocks))
        print("Frontier and stress",sc,flush=True)
    for name,data in [("frontier_grid",grid),("matched",portfolio),("weights",weights),("contributions",attr),("funding_stress",funding),("client_stress",client),("sp_cmas",inputrows),("native_checks",native)]:
        pd.DataFrame(data).to_csv(out/(name+".csv"),index=False)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

