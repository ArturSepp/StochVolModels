"""Render research exhibits from the audited scenario tables and daily ledger."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"]=False
import matplotlib.dates as md
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from cash_books import ROOT, CASES, SERIES, NAMES, REP, save_json

TITLE={"estimated_6m":"Estimated six-month Nikkei sensitivity"}
INK="#142e43"; MUTED="#425c6b"; TEAL="#11665e"; RED="#a94e40"; LIGHT="#e7eff1"
PALETTE=["#14566a","#ca6749","#4a8844","#82568b","#bd911f","#344a82"]
FAMILIES=[list(SERIES)[:4],list(SERIES)[4:]]


def pct(v): return f"{v:.2%}"
def label(fig,x,y,s,**kw):
    style=dict(fontsize=10,color=INK,ha="left",va="top",linespacing=1.5)
    style.update(kw);fig.text(x,y,s,**style)


def section(fig,x,y,s):
    label(fig,x,y,s,fontsize=13,weight="semibold",color=TEAL)


def page(case,title,subtitle):
    fig=plt.figure(figsize=(12,9))
    label(fig,.055,.963,TITLE[case]+"   /   Structured-product index research",fontsize=10,weight="bold",color=TEAL)
    label(fig,.055,.914,title,fontsize=24,weight="semibold")
    label(fig,.056,.854,subtitle,fontsize=11,color=MUTED)
    fig.add_artist(Line2D([.055,.945],[.80,.80],transform=fig.transFigure,color="#b8cbcd",lw=.8))
    return fig


def table(fig,box,headers,rows,align_first=True,font=10,widths=None):
    ax=fig.add_axes(box);ax.axis("off")
    t=ax.table(cellText=rows,colLabels=headers,loc="center",cellLoc="right",bbox=[0,0,1,1],colWidths=widths)
    t.auto_set_font_size(False);t.set_fontsize(font)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("white");c.set_linewidth(.6)
        c.set_facecolor(INK if i==0 else (LIGHT if i%2 else "#f7f9f8"))
        c.get_text().set_color("white" if i==0 else INK)
        c.get_text().set_ha("left" if j==0 and align_first else "right")
        if i==0: c.get_text().set_weight("semibold")
        c.PAD=.07
    return t


def estimate_ticks(ax, methods):
    for method, y, color in [("market_model", .045, "#b07a21"), ("carry", .08, "#20619b")]:
        dates = methods.index[methods.eq(method)]
        if len(dates):
            ticks = ax.scatter(dates, np.full(len(dates), y), transform=ax.get_xaxis_transform(),
                               marker="|", s=8 if method=="market_model" else 24, lw=.8, color=color)
            np.testing.assert_allclose(ticks.get_offsets()[:,0], md.date2num(dates))


def plot(fig,box,df,title,flags=None,percentage=False,methods=None):
    ax=fig.add_axes(box)
    for i,col in enumerate(df):
        ax.plot(df.index,df[col],lw=1.5,color=PALETTE[i%len(PALETTE)],label=col)
    if flags is not None:
        hits=flags.index[flags.any(axis=1)]
        ax.plot(hits,np.full(len(hits),.015),transform=ax.get_xaxis_transform(),ls="",marker="|",color="#596575",ms=2.4,mew=.5)
    if methods is not None:
        estimate_ticks(ax, methods.loc[df.index])
    ax.set_title(title,loc="left",fontsize=11,color=INK,fontweight="semibold")
    ax.grid(axis="y",alpha=.19);ax.spines[["right","top"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#c0cacc");ax.tick_params(labelsize=8,colors=MUTED)
    ax.legend(loc="upper left",ncol=min(3,len(df.columns)),frameon=True,facecolor="white",edgecolor="none",framealpha=.9,fontsize=7.8)
    loc=md.AutoDateLocator(minticks=3,maxticks=6);ax.xaxis.set_major_locator(loc);ax.xaxis.set_major_formatter(md.ConciseDateFormatter(loc))
    if percentage: ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.margins(x=.006)
    return ax


def run(case):
    root=ROOT/case
    daily=pd.read_parquet(root/"daily.parquet")
    basic=daily.query("basis=='zero_carry'")
    x=basic.pivot(index="date",columns="series",values="nav")
    flags=basic.pivot(index="date",columns="series",values="nav_reconstructed")
    methods=basic.drop_duplicates("date").set_index("date").nky_input_basis
    perf=pd.read_csv(root/"performance_stress.csv").set_index(["window","basis","series"])
    exp=pd.read_csv(root/"underlying_exposures.csv").set_index(["window","basis","series","factor"])
    saa=pd.read_csv(root/"saa_6040.csv").set_index(["basis","series"])
    sspa=pd.read_csv(root/"sspa_summary.csv").set_index("basis")
    sl=pd.read_csv(root/"sspa_levels.csv",parse_dates=["date"]).set_index(["basis","date"])
    cover=pd.read_csv(root/"covered_decumulator.csv").set_index(["window","series"])
    ledger=json.loads((root/"cash_audit.json").read_text())
    refs=[]
    def finish(fig,pdf,n):
        label(fig,.055,.045,"Quote-source ticks: gold = model, blue = carry. Gray ticks mark reconstructed NAVs. Six-month source qualification is pending.",fontsize=8,color=MUTED)
        label(fig,.945,.045,f"{n} / 5",ha="right",fontsize=8,color=MUTED)
        for i,ax in enumerate(fig.axes):
            for tb in ax.tables:
                for (r,c),cell in sorted(tb.get_celld().items()):
                    refs.append(dict(page=n,panel=i,element="cell",row=r,column=c,text=cell.get_text().get_text()))
            for line in ax.lines:
                xy=line.get_xydata()
                if len(xy):
                    refs.append(dict(page=n,panel=i,element="line",text=line.get_label(),count=len(xy),
                                     first_x=xy[0,0],last_x=xy[-1,0],first_y=xy[0,1],last_y=xy[-1,1]))
        pdf.savefig(fig);plt.close(fig)

    with PdfPages(root/"research_exhibits.pdf",metadata={"Title":TITLE[case]+" | SAA, stress and benchmarks"}) as pdf:
        fig=page(case,"Historical performance","29 Oct 2010 – 24 Nov 2026   ·   3,749 joint closes   ·   gross USD strategy NAV")
        for j,(famil,title) in enumerate(zip(FAMILIES,["Funded BRCs · zero cash carry","Accrual overlays · zero cash carry"])):
            plot(fig,[.06+.46*j,.55,.415,.19],x[famil].rename(columns=SERIES),title,flags[famil],methods=methods)
        rows=[]
        for s,n in SERIES.items():
            z=perf.loc["history","zero_carry",s];c=perf.loc["history","cash_backed",s]
            rows.append([n,pct(z.cagr),pct(c.cagr),pct(z.annual_vol),pct(c.annual_vol),pct(z.worst_drawdown),pct(c.worst_drawdown),str(int(z.reconstructed_navs))])
        table(fig,[.055,.145,.89,.324],["Series","CAGR · zero","CAGR · BIL","Vol · zero","Vol · BIL","Max DD · zero","Max DD · BIL","Recovered"],rows,font=9.3)
        label(fig,.056,.108,"Both charts start at 100. Ticks mark any reconstructed close in the plotted group. Daily volatility uses joint-session returns × √252.\nCAGR uses elapsed days / 365.25. Maximum drawdown uses the dated running NAV peak. BIL earns its total return on eligible cash.",fontsize=9)
        finish(fig,pdf,1)

        fig=page(case,"Holdings and equity exposure","Full sample   ·   beta / correlation on 3,748 identical joint-session returns   ·   zero cash carry")
        rows=[]
        for s,n in SERIES.items():
            spec=("Maturity-only 70%" if s=="maturity_70" else f"Continuous {s.split('_')[1]}%") if s in FAMILIES[0] else ("Buy" if s.startswith("accumulator") else "Sell")+" / "+n.split()[1]
            vals=[]
            for k in [*NAMES,"equal_weight"]:
                r=exp.loc["history","zero_carry",s,k];vals.append(f"{r.beta:.3f} / {r.correlation:.3f}")
            rows.append([n,spec,*vals])
        table(fig,[.055,.427,.89,.342],["Series","Contract / base size","SPX","SX5E","NKY","Equal-weight"],rows,widths=[.13,.19,.17,.17,.17,.17],font=9.8)
        section(fig,.057,.389,"Underlying risk")
        label(fig,.057,.344,"SPX, EURO STOXX 50 and Nikkei 225 use native-currency price returns without dividends. The basket rebalances to one third in each\nindex at every joint close. The USD-quanto contracts settle in dollars. Each beta divides return covariance by the variance of the factor.",fontsize=10)
        section(fig,.057,.237,"Separately held equity")
        cov=cover.loc["history","decumulator_medium"]
        label(fig,.057,.19,f"An illustrative USD investor holds $1 of the rebalanced regional equity basket, unhedged, with dividends excluded. The zero-premium\n1.0x decumulator adds its dollar P&L on the original $1 reference capital. Combined CAGR was {pct(cov.cagr)} and maximum drawdown\nwas {pct(cov.worst_drawdown)}. The standalone decumulator table above measures the derivative overlay.",fontsize=10)
        finish(fig,pdf,2)

        fig=page(case,"Stress across product families","Cumulative USD returns and intra-window drawdowns   ·   observed start and end closes")
        locs=[("selloff","2020-01-31","2020-03-31"),("rally","2024-01-31","2025-01-31")]
        for j,(w,a,b) in enumerate(locs):
            subset=["medium_70","accumulator_medium","decumulator_medium"]
            v=x.loc[a:b,subset]; rel=v/v.iloc[0]-1
            plot(fig,[.06+.46*j,.533,.415,.204],rel.rename(columns=SERIES),f"{a} to {b}  ·  {len(v)} closes",flags.loc[a:b,subset],True,methods)
        rows=[]
        for s,n in SERIES.items():
            vals=[]
            for w,_,_ in locs:
                z=perf.loc[w,"zero_carry",s];c=perf.loc[w,"cash_backed",s]
                vals.extend([pct(z.total_return),pct(c.total_return),pct(z.worst_drawdown),str(int(z.flagged_returns))])
            rows.append([n,*vals])
        table(fig,[.055,.135,.89,.322],["Series","2020 zero","2020 BIL","Zero DD","Flagged","2024–25 zero","2024–25 BIL","Zero DD","Flagged"],rows,font=8.9)
        label(fig,.056,.103,"Charts show zero-carry portfolios. Each flagged return has a reconstructed opening or closing NAV within its window. The tables use\n38 selloff returns and 231 rally returns. The dated CSV also supplies cash-backed drawdowns, running-peak dates and trough dates.",fontsize=9)
        finish(fig,pdf,3)

        fig=page(case,"Benchmark comparisons","S&P Target Risk Balanced Total Return (SPTGGUT) and the USD SSPA Barrier Reverse Convertibles Index")
        rows=[]
        for s,n in SERIES.items():
            z=saa.loc["zero_carry",s];c=saa.loc["cash_backed",s]
            rows.append([n,pct(z.strategy_cagr),pct(c.strategy_cagr),pct(z.tracking_error),pct(c.tracking_error),f"{z.correlation:.3f}",f"{z.beta:.3f}"])
        info=saa.iloc[0]
        section(fig,.055,.772,f"60/40 allocation benchmark   ·   {info['first']} to {info['last']}")
        table(fig,[.055,.423,.89,.304],["Series","CAGR · zero","CAGR · BIL","TE · zero","TE · BIL","Corr · zero","Beta · zero"],rows,font=9.1)
        label(fig,.056,.408,f"60/40 CAGR {pct(info.benchmark_cagr)} from {int(info.common_closes):,} common closes. Daily risk uses {int(info.adjacent_pairs):,} adjacent observed pairs. Companion QIS factsheets use weekly risk.",fontsize=8.7)
        z=sspa.loc["zero_carry"];c=sspa.loc["cash_backed"];v=sl.loc["zero_carry"]
        plot(fig,[.059,.13,.432,.19],v[["gross100","net100","sspa100"]].rename(columns={"gross100":"Gross BRC","net100":"Fee-adjusted BRC","sspa100":"SSPA"}),"Maturity-only 70% · zero cash carry",v[["nav_reconstructed"]],methods=methods)
        section(fig,.53,.345,"SSPA tracking")
        full_te=pct(z.fully_funded_te) if np.isfinite(z.fully_funded_te) else "unavailable"
        label(fig,.53,.304,f"{z['first']} to {z['last']} · {int(z.pairs)} intervals\n{int(z.single_session)} single-session pairs, {int(z.reconstructed_single_session)} with recovery.\nTE including cash was {pct(z.including_cash_te)} (zero carry) and {pct(c.including_cash_te)} (BIL).\nMean opening cash weights were {pct(z.mean_opening_cash_weight)} and {pct(c.mean_opening_cash_weight)}.\nFully funded TE was {full_te} on {int(z.fully_funded_single_session)} single-session pairs (zero carry).\nThe proxy fee is 1% per year on ACT/365.",fontsize=9)
        finish(fig,pdf,4)

        fig=page(case,"Source coverage and return conventions","Research companion to the paper’s product-input and daily-mark sections")
        section(fig,.057,.759,"§1   Product and source conventions")
        label(fig,.057,.711,"Of 3,749 joint closes, 6 carry a screened historical smile for up to five calendar days, 2,891 use the historical market model and\n852 use the archived provisional smile. All five spot-relative strikes retain the frozen 180-day forward and USD-quanto treatment.\nThe model uses trailing Nikkei realized volatility and earlier US and euro-area six-month ATM quotes. The first estimate was on\n11 April 2014. Zero issue or mark dates have independently qualified six-month Nikkei inputs.",fontsize=10.5)
        section(fig,.057,.554,"§5   Recovered daily marks")
        label(fig,.057,.506,f"Strict valuations take precedence at each close. A recovered unit enters only a funded position. This history contains {int(flags.sum().sum()):,} reconstructed\nNAVs and {int(basic.return_uses_recovery.sum()):,} adjacent returns with a reconstructed endpoint. Recovery flags follow the scenario’s own holdings. Provisional\nsource quality also applies to strict marks. The archived dealer inventory contains zero matched quotes for either family.",fontsize=10.5)
        section(fig,.057,.373,"Cash and reinvestment")
        label(fig,.057,.325,"The BIL companion invests positive opening cash in State Street’s USD 1–3 month Treasury bill ETF. Bloomberg’s gross-dividend total-return\nlevel includes reinvested distributions and the fund’s embedded expenses. Each previously available joint close sets the opening holding.\nThe next observed close determines its realized return across all intervening calendar days, including holidays. There is no yield day-count\nconversion or forward-filled price. Payments settle once; the next annual-slot issue uses the resulting capital.",fontsize=10.4)
        label(fig,.057,.183,f"BRC principal earns its contractual payoff. Accruals are zero-premium overlays with base notionals of 0.5x, 1.0x or 1.5x the roll’s capital.\nOnly settled cash earns the ETF return. The deficit financing assumption is 0%; {ledger['deficit_book_days']} book-days had a negative opening subaccount.\nThe zero-rate replays reproduced all ten Stage 4 ledgers and flags. No matched dealer evidence separates issuer or margin effects.",fontsize=10)
        finish(fig,pdf,5)
    pd.DataFrame(refs).to_csv(root/"research_exhibit_values.csv",index=False)


if __name__=="__main__":
    for case in CASES: run(case)
