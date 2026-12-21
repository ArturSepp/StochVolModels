"""Build the SAA, dated stress and fee-matched external comparison tables."""
import json
import numpy as np
import pandas as pd
import qis
from qis.portfolio.risk.ex_post_tracking_error import compute_te_ir_errors
from cash_books import CASES, NAMES, REP, ROOT, SERIES, save_json

WINDOWS={"selloff":("2020-01-31","2020-03-31"),"rally":("2024-01-31","2025-01-31")}


def metrics(x):
    assert x.index.is_monotonic_increasing and x.index.is_unique and x.gt(0).all()
    r=qis.to_returns(x,ffill_nans=False,drop_first=True)
    total=float(qis.compute_total_return(x))
    dd=qis.compute_rolling_drawdowns(x)
    y=(x.index[-1]-x.index[0]).days/365.25
    trough=dd.idxmin();peak=x.loc[:trough].idxmax()
    vol=float(r.std(ddof=1)*np.sqrt(252))
    values=x.to_numpy()
    np.testing.assert_allclose([total,dd.min(),vol],[(values[-1]/values[0])-1,
        np.min(values/np.maximum.accumulate(values)-1),np.std(values[1:]/values[:-1]-1,ddof=1)*np.sqrt(252)],atol=1e-12)
    np.testing.assert_allclose((1+r).prod()-1,total,atol=1e-12)
    return dict(start=x.index[0],end=x.index[-1],sessions=len(x),returns=len(r),start_nav=x.iloc[0],
        end_nav=x.iloc[-1],total_return=total,cagr=(1+total)**(1/y)-1,annual_vol=vol,
        worst_drawdown=dd.min(),peak=peak,trough=trough)


def te(diffs):
    d=diffs.dropna()
    if len(d)<2:
        return np.nan
    # The padded weekday index supplies QIS its daily frequency. Empty dates stay missing.
    res,_=compute_te_ir_errors(d.rename("active").to_frame().asfreq("B"))
    value=float(res.iloc[0])
    np.testing.assert_allclose(value,np.std(d,ddof=1)*np.sqrt(252),atol=1e-12)
    return value


def sspa(g,mkt,basis):
    panel=g[g.series=="maturity_70"].set_index("date").sort_index().loc["2024-08-30":]
    observed=mkt.SSPA.reindex(panel.index).dropna()
    fee=.01*panel.index.to_series().diff().dt.days/365
    net=1+panel.daily_return-fee
    intervals=[]
    for a,b in zip(observed.index[:-1],observed.index[1:]):
        z=panel.loc[a:b]; full=z.funded_lines.iloc[[0,-1]].eq(12).all()
        proxy=net.loc[a:b].iloc[1:].prod(min_count=len(z)-1)-1
        official=observed.at[b]/observed.at[a]-1
        intervals.append(dict(previous_day=a,day=b,joint_days=len(z)-1,calendar_days=(b-a).days,
            proxy_gross_return=z.nav.iloc[-1]/z.nav.iloc[0]-1,proxy_net_return=proxy,sspa_return=official,
            active_return=proxy-official,all_twelve_both_ends=full,all_twelve_throughout=z.funded_lines.eq(12).all(),
            opening_lines=z.funded_lines.iloc[0],closing_lines=z.funded_lines.iloc[-1],opening_cash_weight=z.cash.iloc[0]/z.nav.iloc[0],
            closing_cash_weight=z.cash.iloc[-1]/z.nav.iloc[-1],opening_reconstructed=z.nav_reconstructed.iloc[0],
            closing_reconstructed=z.nav_reconstructed.iloc[-1],uses_recovery=z.nav_reconstructed.any(),
            qualified_nky=False,basis=basis))
    pairs=pd.DataFrame(intervals).set_index("day")
    one=pairs[pairs.joint_days==1];full=one[one.all_twelve_both_ends]
    stats=dict(basis=basis,first=observed.index[0],last=observed.index[-1],common_closes=len(observed),pairs=len(pairs),
        single_session=len(one),multi_session=len(pairs)-len(one),both_funded_pairs=int(pairs.all_twelve_both_ends.sum()),
        fully_funded_single_session=len(full),reconstructed_single_session=int(one.uses_recovery.sum()),provisional_single_session=len(one),
        fully_funded_te=te(full.active_return),including_cash_te=te(one.active_return),strict_pairs=int((~one.uses_recovery).sum()),
        strict_including_cash_te=te(one.loc[~one.uses_recovery,"active_return"]),
        proxy_gross_return=panel.loc[observed.index[-1],"nav"]/panel.loc[observed.index[0],"nav"]-1,
        proxy_net_return=(1+pairs.proxy_net_return).prod()-1,sspa_return=observed.iloc[-1]/observed.iloc[0]-1,
        mean_opening_cash_weight=one.opening_cash_weight.mean(),mean_closing_cash_weight=one.closing_cash_weight.mean())
    levels=panel.loc[observed.index,["nav","cash","nav_reconstructed","funded_lines"]].copy()
    levels["official"]=observed
    levels["gross100"]=100*levels.nav/levels.nav.iloc[0]
    levels["net100"]=100*(1+pairs.proxy_net_return.reindex(levels.index).fillna(0)).cumprod()
    levels["sspa100"]=100*observed/observed.iloc[0]
    levels["cash_weight"]=levels.cash/levels.nav
    return pairs.reset_index(),stats,levels.assign(basis=basis).reset_index()


def run(case):
    out=ROOT/case
    daily=pd.read_parquet(out/"daily.parquet")
    days=pd.DatetimeIndex(sorted(daily.date.unique()))
    market=pd.read_csv(REP/".market_cache/market.csv",usecols=["date",*NAMES,"USDJPY","EURUSD","SSPA"],parse_dates=["date"],index_col="date").reindex(days)
    native=market[NAMES]
    assert native.notna().all().all()
    regional=native.pct_change(fill_method=None)
    regional["equal_weight"]=regional[NAMES].mean(axis=1,skipna=False)
    equity_usd=native.copy()
    equity_usd["SX5E"]*=market.EURUSD
    equity_usd["NKY"]/=market.USDJPY
    usd_returns=equity_usd.pct_change(fill_method=None).mean(axis=1,skipna=False)
    client_equity=100*(1+usd_returns.fillna(0)).cumprod()
    bfile=REP/".market_cache/SPTGGUT_Index_PX_LAST.csv"
    bal=pd.read_csv(bfile,parse_dates=["date"],index_col="date").iloc[:,0].reindex(days)
    stats=[]; betas=[]; saa=[]; ss=[]; pairs=[]; levels=[];covered=[]; panel_out=[]
    spans={"history":(days[0],days[-1]),**WINDOWS}
    for basis,g in daily.groupby("basis"):
        prices=g.pivot(index="date",columns="series",values="nav")[list(SERIES)]
        flags=g.pivot(index="date",columns="series",values="nav_reconstructed")
        for name in SERIES:
            for window,(a,b) in spans.items():
                x=prices[name].loc[a:b];flag=flags[name].loc[x.index]
                m=metrics(x)
                stats.append(dict(basis=basis,series=name,window=window,**m,reconstructed_navs=int(flag.sum()),
                    flagged_returns=int((flag|flag.shift(fill_value=False)).iloc[1:].sum())))
                r=x.pct_change(fill_method=None).iloc[1:]
                f=regional.loc[r.index]
                assert f.notna().all().all()
                for asset in f.columns:
                    factor=f[asset]; var=factor.var(ddof=1)
                    beta=r.cov(factor)/var
                    independent=np.linalg.lstsq(np.stack([np.ones(len(r)),factor],axis=1),r,rcond=None)[0][1]
                    np.testing.assert_allclose(beta,independent,atol=1e-11)
                    betas.append(dict(basis=basis,series=name,window=window,factor=asset,start=x.index[0],end=x.index[-1],
                        observations=len(r),factor_daily_variance=var,beta=beta,correlation=r.corr(factor)))
            # 60/40 single-session risk omits both sides of a missing benchmark close.
            rr=prices[name].pct_change(fill_method=None)
            br=bal.pct_change(fill_method=None)
            valid=br.notna() & rr.notna()
            common=prices.loc[bal.notna(),name]
            saa.append(dict(basis=basis,series=name,first=common.index[0],last=common.index[-1],common_closes=len(common),
                adjacent_pairs=int(valid.sum()),recovery_pairs=int((valid & (flags[name]|flags[name].shift(fill_value=False))).sum()),
                strategy_cagr=metrics(common)["cagr"],benchmark_cagr=metrics(bal.dropna())["cagr"],
                tracking_error=te((rr-br)[valid]),correlation=rr[valid].corr(br[valid]),
                beta=rr[valid].cov(br[valid])/br[valid].var(),benchmark_variance=br[valid].var()))
        panel_out.append(prices.loc[bal.notna()].join(bal.rename("60/40")).assign(basis=basis).rename_axis("date").reset_index())
        if basis=="zero_carry":
            for name in [s for s in SERIES if s.startswith("decumulator")]:
                combined=client_equity+prices[name]-100
                for window,(a,b) in spans.items():
                    covered.append(dict(series=name,window=window,**metrics(combined.loc[a:b])))
            pd.concat([client_equity.rename("usd_equity"),*( (client_equity+prices[s]-100).rename(s) for s in SERIES if s.startswith("decumulator"))],axis=1).rename_axis("date").to_csv(out/"covered_equity_levels.csv")
        pp,st,ll=sspa(g,market,basis);pairs.append(pp);ss.append(st);levels.append(ll)
    for name,table in [("performance_stress",pd.DataFrame(stats)),("underlying_exposures",pd.DataFrame(betas)),("saa_6040",pd.DataFrame(saa)),
        ("saa_6040_levels",pd.concat(panel_out)),("sspa_summary",pd.DataFrame(ss)),("sspa_intervals",pd.concat(pairs)),
        ("sspa_levels",pd.concat(levels)),("covered_decumulator",pd.DataFrame(covered))]:
        table.to_csv(out/(name+".csv"),index=False)
    market_risk=regional.copy();market_risk["USD_unhedged_equity"]=usd_returns
    market_risk.rename_axis("date").to_csv(out/"underlying_returns.csv")
    if case=="baseline":
        archived=pd.read_csv(REP/"recovered_history/performance.csv").set_index(["window","series"]).sort_index()
        new=pd.DataFrame(stats).query("basis=='zero_carry'").set_index(["window","series"]).sort_index()
        assert archived.index.equals(new.index)
        for col in ["start_nav","end_nav","total_return","cagr","annual_vol","worst_drawdown","reconstructed_navs","flagged_returns"]:
            np.testing.assert_allclose(archived[col],new[col],atol=1e-11)
        for col in ["start","end","peak","trough"]:
            np.testing.assert_array_equal(pd.to_datetime(archived[col]),new[col])
        archive=pd.read_csv(REP/"recovered_history/sspa_intervals.csv",parse_dates=["day","previous_day"])
        new=pd.concat(pairs).query("basis=='zero_carry'").reset_index(drop=True)
        for col in ["proxy_net_return","sspa_return","active_return","uses_recovery","joint_days"]:
            np.testing.assert_allclose(archive[col],new[col],atol=1e-12)
        np.testing.assert_array_equal(archive.day,new.day)
        historical=json.loads((REP/"recovered_history/run_manifest.json").read_text())["benchmark"]
        z=next(s for s in ss if s["basis"]=="zero_carry")
        np.testing.assert_allclose(z["including_cash_te"],historical["tracking_error_including_uninvested_cash"],atol=1e-12)
    return pd.DataFrame(stats).assign(scenario=case)


if __name__=="__main__":
    all_stats=pd.concat([run(case) for case in CASES])
    idx=["basis","series","window"]
    a,b=[all_stats[all_stats.scenario==case].set_index(idx) for case in CASES]
    comp=a[["start","end","sessions"]].copy()
    for metric in ["cagr","annual_vol","worst_drawdown","total_return","end_nav","flagged_returns"]:
        comp["baseline_"+metric]=a[metric];comp["substitution_"+metric]=b[metric];comp["delta_"+metric]=b[metric]-a[metric]
    comp.to_csv(ROOT/"scenario_comparison.csv")
    print("SAA, stress, exposure and SSPA data verified",flush=True)
