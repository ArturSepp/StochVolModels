"""Make one weekly QIS sheet per scenario and cash convention on observed common closes."""
import json
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import qis
from cash_books import CASES, PARENT, REP, ROOT, SERIES, save_json

TITLES={"baseline":"Frozen baseline","substitution_90d":"90-day Nikkei substitution"}
BASES={"zero_carry":"zero cash carry","cash_backed":"Treasury bill cash backing"}


def content(fig):
    rows=[];ends=[]; annotations=[];bars=[]
    for j,ax in enumerate(fig.axes):
        for table in ax.tables:
            for (r,c),cell in sorted(table.get_celld().items()):
                rows.append([j,r,c,cell.get_text().get_text()])
        for k,line in enumerate(ax.lines):
            xy=line.get_xydata()
            finite=xy[np.isfinite(xy).all(axis=1)]
            if len(finite):
                ends.append([j,k,line.get_label(),len(finite),*map(float,finite[0]),*map(float,finite[-1])])
        for item in ax.texts:
            annotations.append([j,item.get_text()])
        for container in ax.containers:
            if hasattr(container,"datavalues") and container.datavalues is not None:
                bars.extend([j,float(v)] for v in container.datavalues if np.isfinite(v))
    return dict(table_cells=rows,plotted_lines=ends,annotations=annotations,bar_values=bars)


def draw(prices,flags,case,basis):
    period=qis.TimePeriod(prices.index[0],prices.index[-1])
    options=qis.fetch_default_report_kwargs(time_period=period,reporting_frequency=qis.ReportingFrequency.WEEKLY,add_rates_data=False)
    options.update(figsize=(17,21),fontsize=7,table_fontsize=6)
    title=f"{TITLES[case]}  |  {BASES[basis]}  |  USD research simulation\nS&P Target Risk Balanced Total Return (SPTGGUT)  ·  {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}"
    fig=qis.generate_multi_asset_factsheet(prices=prices,benchmark="60/40",time_period=period,factsheet_name=title,**options)
    heading=fig.suptitle(title,fontsize=15,color="#18344b",fontweight="bold",y=.983)
    heading.set_in_layout(False)
    fig.get_layout_engine().set(rect=(0,.047,1,.891))
    ax=fig.axes[0]
    dates=flags.index[flags.any(axis=1)]
    ax.plot(dates,np.full(len(dates),.012),transform=ax.get_xaxis_transform(),linestyle="none",
            marker="|",markersize=3,color="#312e35",alpha=.65,label="_reconstruction")
    fig.text(.016,.019,f"Weekly QIS risk statistics. Strategy NAVs use {BASES[basis]}. BRC 70M monitors at maturity. Acc / Dec multiples give scheduled notional per dollar of capital.\n"
        f"Ticks mark dates with reconstructed NAVs ({int(flags.sum().sum()):,} flagged marks on {len(dates):,} dates). "
        f"{len(prices):,} common observed closes. First and last years are partial. Nikkei six-month source qualification is pending.",
        fontsize=8,va="center")
    return fig


def run(case):
    out=ROOT/case
    daily=pd.read_parquet(out/"daily.parquet")
    published=pd.read_csv(out/"saa_6040_levels.csv",parse_dates=["date"],float_precision="round_trip")
    benchmark=pd.read_csv(REP/".market_cache/SPTGGUT_Index_PX_LAST.csv",parse_dates=["date"],index_col="date").iloc[:,0]
    audit={}
    for basis in BASES:
        source=daily[daily.basis==basis]
        flags=source.pivot(index="date",columns="series",values="nav_reconstructed")
        p=published[published.basis==basis].set_index("date")[["60/40",*SERIES]].rename(columns=SERIES)
        if basis=="zero_carry":
            ref=pd.read_csv(PARENT/case/"daily_indices.csv",usecols=["date","series","nav"],parse_dates=["date"],float_precision="round_trip")
        else:
            ref=source.assign(nav=source.cash+source.position_value)
        control=ref.pivot(index="date",columns="series",values="nav")[list(SERIES)].rename(columns=SERIES)
        control=control.join(benchmark.rename("60/40"),how="inner").dropna()[p.columns]
        assert p.index.equals(control.index)
        np.testing.assert_allclose(p,control,rtol=1e-13,atol=1e-11)
        flags=flags.loc[p.index]
        fig=draw(p,flags,case,basis)
        # Inspect the numeric tables and first/last points delegated to the QIS panels.
        figure_data=content(fig)
        fig.savefig(out/("factsheet_"+basis+".pdf"),metadata={"Title":f"{TITLES[case]} | {BASES[basis]} | SPTGGUT"})
        plt.close(fig)
        check=draw(control,flags,case,basis)
        repeat=content(check);plt.close(check)
        assert figure_data["table_cells"]==repeat["table_cells"]
        assert figure_data["annotations"]==repeat["annotations"]
        np.testing.assert_allclose(figure_data["bar_values"],repeat["bar_values"],rtol=1e-10,atol=1e-9)
        assert len(figure_data["plotted_lines"])==len(repeat["plotted_lines"])
        for first,second in zip(figure_data["plotted_lines"],repeat["plotted_lines"],strict=True):
            assert first[:4]==second[:4]
            np.testing.assert_allclose(first[4:],second[4:],rtol=1e-10,atol=1e-9)
        save_json(out/("factsheet_"+basis+"_values.json"),figure_data)
        audit[basis]=dict(common_closes=len(p),first=str(p.index[0].date()),last=str(p.index[-1].date()),
            interior_missing=len(source.date.drop_duplicates().loc[lambda d:d.between(p.index[0],p.index[-1])])-len(p),
            verified_table_cells=len(figure_data["table_cells"]),verified_plotted_lines=len(figure_data["plotted_lines"]),
            verified_annotations=len(figure_data["annotations"]),verified_bars=len(figure_data["bar_values"]),
            reconstructed_dates=len(flags[flags.any(axis=1)]),risk_frequency="weekly")
        print(case,basis,"weekly sheet verified",flush=True)
    save_json(out/"factsheet_audit.json",audit)


if __name__=="__main__":
    for case in CASES:
        run(case)
