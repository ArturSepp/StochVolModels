"""Summarize dated model evidence and draw the rolling conditional-alpha intervals."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
LABEL={"medium_70":"70% continuous BRC","accumulator_medium":"Accumulator","decumulator_medium":"Standalone decumulator","covered_medium":"Financed covered decumulator"}

def run(out,evidence):
    evidence.mkdir(parents=True,exist_ok=True)
    fits=pd.concat([pd.read_csv(z) for z in sorted(out.glob("fits_*.csv"))])
    hold=pd.concat([pd.read_csv(z) for z in sorted(out.glob("holdout_*.csv"))])
    boot=pd.concat([pd.read_csv(z) for z in sorted(out.glob("boot_*.csv"))])
    assert not fits.duplicated(["scenario","series","year","span"]).any()
    assert not hold.duplicated(["scenario","series","date","span"]).any() and hold.notna().all().all()
    assert not boot.duplicated(["draw","series"]).any()
    assert fits["Private Equity"].eq(0).all() and fits["Rates Vol"].le(0).all()
    agg=[]
    for (sc,k,span),g in hold.groupby(["scenario","series","span"]):
        err=g.realized-g.predicted
        agg.append(dict(scenario=sc,series=k,span=span,months=len(g),realized=12*g.realized.mean(),
            explained=12*g.predicted.mean(),annual_log_error=12*err.mean(),monthly_rmse=np.sqrt((err**2).mean()),
            oos_r2_zero=1-err.pow(2).sum()/g.realized.pow(2).sum()))
    cross=pd.DataFrame(agg)
    cross.to_csv(evidence/"heldout_comparison.csv",index=False)
    last=fits.query("year==2026").merge(cross,on=["scenario","series","span"],validate="one_to_one")
    bounds=boot.groupby("series").alpha.quantile([.025,.975]).unstack().set_axis(["boot_low","boot_high"],axis=1)
    last=last.join(bounds,on="series")
    last.loc[~(last.scenario.isin(["covered","main"]) & last.span.eq(120)),["boot_low","boot_high"]]=np.nan
    last.to_csv(evidence/"latest.csv",index=False)
    fits.to_csv(evidence/"annual_estimates.csv",index=False)
    main=fits[fits.scenario.isin(["main","covered"])&fits.series.isin(LABEL)&fits.span.eq(120)]
    fig,axes=plt.subplots(2,2,figsize=(8.1,4.25),sharex=True,sharey=True)
    for ax,(k,name) in zip(axes.ravel(),LABEL.items()):
        g=main[main.series==k].sort_values("year")
        ax.fill_between(g.year,100*g.low,100*g.high,color="#c5dce5")
        ax.plot(g.year,100*g.alpha,color="#18526c",lw=1.8)
        ax.axhline(0,color="#5d6570",ls="--",lw=.8)
        ax.set_title(name,loc="left",fontsize=10)
        ax.grid(axis="y",alpha=.22);ax.spines[["top","right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
    for ax in axes[:,0]:ax.set_ylabel("Annual alpha (%)")
    for ax in axes[1]:ax.set_xlabel("Holding year")
    fig.tight_layout()
    fig.savefig(evidence/"rolling_alpha.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    matched=pd.read_csv(out/"matched.csv");fund=pd.read_csv(out/"funding_stress.csv")
    assert matched.max_violation.max()<3e-7
    assert matched.sp_weight.max()<.100001
    sums=fund.groupby(["scenario","universe","admission","point","window"]).stress_change.sum()
    for k in ("selloff","rally"):
        mm=matched.set_index(["scenario","universe","admission","point"])
        np.testing.assert_allclose(sums.xs(k,level="window").sort_index(),mm[k+"_delta"].sort_index(),atol=2e-12)
    import shutil
    for f in ["matched","client_stress","sp_cmas"]:
        shutil.copyfile(out/(f+".csv"),evidence/(f+".csv"))
    cmas=pd.read_csv(out/"sp_cmas.csv")
    fixed=[]
    for pt in ("policy_vol","S3_TE"):
        published=matched.query("scenario=='main' and universe=='original' and admission==1 and point==@pt").iloc[0]
        main_weights=fund.query("scenario=='main' and universe=='original' and admission==1 and point==@pt and window=='selloff'").set_index("asset").weight
        expected=cmas.assign(total=cmas.mu0+cmas.alpha).pivot(index="scenario",columns="series",values="total")
        for sc,delta in expected.sub(expected.loc["main"]).iterrows():
            change=main_weights.reindex(delta.index,fill_value=0)@delta
            fixed.append(dict(scenario=sc,point=pt,fixed_weight_gain_bp=published.gain_bp+change*1e4))
    pd.DataFrame(fixed).to_csv(evidence/"committed_gain.csv",index=False)
    selected=fund.query("scenario=='main' and window=='selloff' and point in ['vol_7pct','policy_vol','S3_TE']")
    selected.to_csv(evidence/"funding.csv",index=False)
    count=dict(estimates=len(fits),bootstrap_draws=boot.draw.nunique(),refitted_bootstrap_family_models=boot[["draw","family"]].drop_duplicates().shape[0],
        monthly_holdout_rows=len(hold),frontier_solves=len(pd.read_csv(out/"frontier_grid.csv")),matched_portfolios=len(matched),
        max_feasibility_error=matched.max_violation.max(),reconciled_stress_windows=len(sums),funded_closes=pd.read_parquet(out/"covered_daily.parquet").date.nunique())
    for name in ("native_checks","identity_draw"):
        shutil.copyfile(out/(name+".csv"),evidence/(name+".csv"))
    count["additional_native_checks"]=len(pd.read_csv(out/"native_checks.csv"))
    (evidence/"checks.json").write_text(json.dumps(count,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

