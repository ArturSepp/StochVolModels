"""Render the matched-frontier exhibits and portfolio weights from their full-precision tables."""
import argparse
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


CASES=["No SP","SP alpha 0%","SP alpha 50%","SP alpha 100%"]
DESCR=["Without SPs","0% SP alpha","50% SP alpha","100% SP alpha"]
STYLE=[("#333b47","-"),("#137984","--"),("#b96b25","-."),("#6c59a3",":")]
INK="#172d42"
MUTED="#465966"
TEAL="#137984"
SP=["medium_70","accumulator_medium","decumulator_medium"]
POINTS=["vol_7pct","vol_7.5pct","vol_8pct","policy_vol","S1_TE","S2_TE","S3_TE"]
POINT_NAMES=["7.00% vol","7.50% vol","8.00% vol","Policy vol","0.50% TE","1.00% TE","1.50% TE"]


def number(x, digits=2):
    return f"{0. if abs(x)<.5*10**-digits else x:.{digits}f}"


def base_page(title, sub, n):
    fig=plt.figure(figsize=(11.7,8.3),facecolor="white")
    fig.text(.068,.949,"ISQ   /   PORTFOLIO RESEARCH",fontsize=10,color=TEAL,weight="bold")
    fig.text(.068,.886,title,fontsize=23,color=INK,weight="bold")
    fig.text(.068,.843,sub,fontsize=11,color=MUTED)
    fig.add_artist(Line2D([.068,.93],[.819,.819],transform=fig.transFigure,color="#bdcdd1",lw=.8))
    fig.text(.069,.039,"Classic USD Moderate (EX)     •     30 September 2026 CMA research cut",fontsize=9,color=MUTED)
    fig.text(.93,.039,str(n),ha="right",fontsize=9,color=MUTED)
    return fig


def table(fig, rect, data, headers, widths, boldrows=(), font=9, leftcols=(0,)):
    ax=fig.add_axes(rect);ax.axis("off")
    tab=ax.table(cellText=data,colLabels=headers,cellLoc="right",colLoc="right",colWidths=widths,bbox=[0,0,1,1])
    tab.auto_set_font_size(False);tab.set_fontsize(font)
    for (row,col),cell in tab.get_celld().items():
        cell.set_linewidth(.35);cell.set_edgecolor("white")
        cell.set_facecolor("#eaf0f2" if row==0 else ("#f2f5f6" if row%2 else "white"))
        t=cell.get_text();t.set_color(INK);t.set_ha("left" if col in leftcols else "right")
        if row==0 or row-1 in boldrows: t.set_weight("bold")
        cell.PAD=.06
    return tab


def para(fig,y,txt,width=133):
    fig.text(.069,y,textwrap.fill(txt,width),va="top",fontsize=10.0,linespacing=1.44,color=MUTED)


def render(out):
    read=lambda n:pd.read_csv(out/n)
    a=read("asset_inputs.csv").set_index("asset")
    runs=json.loads((out/"run.json").read_text())
    full=read("frontiers.csv"); ends=read("minimum_risk_points.csv")
    key=read("matched_results.csv")
    ids = ["risk_model", "point", "case"]
    portfolio = key.set_index(ids)[["policy", "expected_return", "volatility", "tracking_error",
                                    "sp_weight", "gain_bp", "risk_saving_bp"]].copy()
    for metric in ("expected_return", "volatility", "tracking_error", "sp_weight"):
        portfolio[metric + "_pct"] = 100 * portfolio.pop(metric)
    weights = 100 * read("matched_weights.csv").set_index(ids)[a.index]
    weights.columns = [a.at[ticker, "name"] + " weight (%)" for ticker in weights.columns]
    portfolio.join(weights, validate="one_to_one").to_csv(out/"portfolio_selection.csv", float_format="%.7f")
    main=key.query("risk_model=='orthogonal'").set_index(["point","case"])
    alt=key.query("risk_model=='correlated'").set_index(["point","case"])
    w=read("matched_weights.csv").query("risk_model=='orthogonal'").set_index(["point","case"])[a.index]
    stress=read("stress_windows.csv").set_index(["start","point","case"])
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})
    with PdfPages(out/"classic_usd_moderate_frontiers.pdf",metadata={"Title":"Classic USD Moderate | Structured products and the efficient frontier"}) as pdf:
        fig=base_page("How structured products change portfolio selection",
                      "Matched annual risk budgets  ·  Q3 USD 11-factor CMAs  ·  10% aggregate SP limit",1)
        legends=[]
        for j,measure in enumerate(["vol","te"]):
            left=.084+.472*j
            ax=fig.add_axes([left,.465,.39,.265])
            gain=fig.add_axes([left,.155,.39,.19])
            isvol=measure=="vol"
            ax.set_title("Total portfolio risk" if isvol else "Tracking error to the 45/50/5 policy",loc="left",fontsize=13,color=INK,weight="bold")
            for i,case in enumerate(CASES):
                g=full[(full["case"]==case)&(full.measure==measure)].sort_values("target")
                e=ends[(ends["case"]==case)&(ends.measure==measure)].iloc[0]
                xcol="volatility" if isvol else "tracking_error";ycol="expected_return" if isvol else "active_return"
                scale=100 if isvol else 10000
                x=np.r_[e[xcol],g[xcol]]*100;y=np.r_[e[ycol],g[ycol]]*scale
                color,style=STYLE[i]
                ax.plot(x,y,ls=style,color=color,lw=2.1,alpha=.94)
                if i:
                    gg=g.dropna(subset=["gain_bp"])
                    gain.plot(gg.target*100,gg.gain_bp,ls=style,color=color,lw=2.0)
                if j==0: legends.append(Line2D([0],[0],color=color,lw=2.1,ls=style,label=DESCR[i]))
            for axis in (ax,gain):
                axis.grid(axis="y",color="#dce4e7",lw=.7);axis.tick_params(labelsize=9)
                if isvol: axis.axvline(100*runs["benchmark_vol"],lw=.85,color="#798895")
                else:
                    for k in (.5,1,1.5): axis.axvline(k,lw=.65,color="#b3bdc1",zorder=0)
            ax.set_ylabel("Expected annual return (%)" if isvol else "Expected active return (bp)")
            gain.set_title("Return gain at the same risk ceiling",loc="left",fontsize=11,color=INK)
            gain.set_xlabel("Annual volatility (%)" if isvol else "Annual tracking error (%)")
            gain.set_ylabel("Gain (bp/year)")
        fig.legend(handles=legends,loc="upper center",bbox_to_anchor=(.5,.817),frameon=False,ncol=4,fontsize=10)
        fig.text(.069,.081,"The vertical line at 8.93% marks policy volatility. Gains start where both universes are feasible. Overlapping lines have equal value at chart precision.",
                 fontsize=8.8,color=MUTED)
        fig.savefig(out/"classic_usd_moderate_frontiers.png",dpi=150)
        pdf.savefig(fig);plt.close(fig)

        fig=base_page("Expected return and selected SP weights",
                      "Annual return gain versus the separately optimized no-SP portfolio at the same risk ceiling",2)
        data=[]
        for point,label in zip(POINTS,POINT_NAMES):
            no=main.loc[(point,"No SP")]
            row=[label if point!="policy_vol" else f"{100*runs['benchmark_vol']:.2f}% vol",number(100*no.expected_return,3)]
            for case in CASES[1:]:
                row.append(number(main.loc[(point,case),"gain_bp"]))
                holdings=w.loc[(point,case),SP]
                mix=", ".join(f"{tag} {x*100:.2f}" for tag,x in zip(["BRC","Acc","Dec"],holdings) if x>.00005)
                row.append(mix or "—")
            data.append(row)
        table(fig,[.068,.411,.862,.349],data,["Risk budget","No-SP\nreturn (%)","0% alpha\ngain (bp)","SP weight (%)",
               "50% alpha\ngain (bp)","SP weight (%)","100% alpha\ngain (bp)","SP weight (%)"],
              [.124,.104,.105,.125,.105,.125,.105,.113],font=9.1)
        para(fig,.365,"With zero SP alpha, at 7.50% volatility the optimizer buys the decumulator. Compared with the no-SP solution, bonds supply 5.44 percentage points and cash supplies 2.50. The equity allocation stays at its 35% minimum. At 8.93% volatility and all three mandate TE budgets, the zero-alpha solution holds no SPs.")
        para(fig,.249,"At policy volatility, 50% and 100% alpha admission fill the 10% sleeve with the BRC. About 7.92 percentage points come from bonds and 2.08 from equities. Under the 0.50% TE limit, full alpha admits a much smaller BRC allocation; the 0.16 bp improvement is economically small.")
        para(fig,.132,"At the policy expected return of 6.807% per year, minimum volatility falls from 7.573% to 7.374% under zero SP alpha, a saving of 19.93 bp of risk with 9.65% in the decumulator. Across the entire opportunity set, SP eligibility lowers minimum feasible volatility from 6.96% to 6.37%.")
        pdf.savefig(fig);plt.close(fig)

        grouplabels={"Bonds":"Bonds","Equities":"Equities","Money Market":"Cash","Alternative":"Alternatives","Structured products":"SPs"}
        def wt_table(fig,points,cases,subtitle):
            headers=["USD portfolio weight (%)","Policy"]
            columns=[]
            for label,pt in points:
                for case in cases:
                    k=DESCR[CASES.index(case)].replace("Without SPs","No SP").replace(" SP alpha","")
                    headers.append(label+"\n"+k);columns.append(w.loc[(pt,case)])
            wt=pd.concat([a.benchmark,*columns],axis=1)
            data=[]
            for asset,row in wt.iterrows():
                vals=[number(x*100) if x>=.00005 else "—" for x in row]
                data.append([a.loc[asset,"name"],*vals])
            width=.7/(len(headers)-2)
            table(fig,[.068,.225,.862,.565],data,headers,[.239,.061]+[width]*(len(headers)-2),font=8.45)
            para(fig,.185,subtitle)
        fig=base_page("Holdings at matched total volatility","Percent of portfolio capital; each column sums to 100% before rounding",3)
        wt_table(fig,[("7.50%","vol_7.5pct"),("8.93%","policy_vol")],CASES,
                 "Each four-column block shows the no-SP portfolio followed by 0%, 50% and 100% SP alpha admission. BRC is the continuously monitored 70% note. Accumulator and decumulator are the 1× funded overlays. Dashes denote weights below 0.005%.")
        pdf.savefig(fig);plt.close(fig)
        fig=base_page("Holdings at matched tracking error","Official S1, S2 and S3 limits against the Classic USD Moderate policy",4)
        wt_table(fig,[("S1 · 0.50%","S1_TE"),("S2 · 1.00%","S2_TE"),("S3 · 1.50%","S3_TE")],[CASES[0],CASES[3]],
                 "The zero- and half-alpha portfolios coincide with the no-SP columns to the displayed precision at every TE budget. The 100% columns admit the full historical SP alpha.")
        pdf.savefig(fig);plt.close(fig)

        fig=base_page("Risk-model and historical checks","What changes when residuals co-move or the selected holdings face a historical shock?",5)
        data=[]
        for pt,lab in [("vol_7.5pct","7.50% vol"),("policy_vol","8.93% vol"),("S1_TE","0.50% TE")]:
            for case in [CASES[1],CASES[3]]:
                baseline=main.loc[(pt,case)];corr=alt.loc[(pt,case)]
                data.append([lab,case.removeprefix("SP alpha "),number(baseline.gain_bp),number(corr.gain_bp),
                             number(100*baseline.sp_weight),number(100*corr.sp_weight)])
        table(fig,[.068,.536,.862,.226],data,["Risk budget","SP alpha","Main gain (bp)","Correlated gain (bp)","Main SP (%)","Correlated SP (%)"],
                         [.18,.13,.17,.19,.16,.17])
        para(fig,.498,"The main risk model combines the Q3 factor covariance with orthogonal residuals. The sensitivity retains incumbent covariance and SP residual variances, shrinks empirical residual correlations 50% toward independence, and preserves positive semidefiniteness. Both use 120 monthly residual observations through September 2026.")
        data=[]
        for pt,case in [("vol_7.5pct",CASES[0]),("vol_7.5pct",CASES[1]),("S1_TE",CASES[0]),("S1_TE",CASES[3])]:
            pairs=[stress.loc[(start,pt,case)] for start in ["2020-01-31","2024-01-31"]]
            data.append(["7.50% vol" if pt.startswith("vol") else "0.50% TE",case,*[number(x*100) for b in pairs for x in (b.window_return,b.monthly_max_drawdown)]])
        table(fig,[.068,.209,.862,.166],data,["Risk budget","Portfolio","Sell-off return (%)","Sell-off DD (%)","Rally return (%)","Rally DD (%)"],[.15,.17,.18,.17,.17,.16])
        para(fig,.17,"Opening weights are held from 31 January to 31 March 2020 and from 31 January 2024 to 31 January 2025. Returns and drawdowns use month-end observations, including the opening level. These are historical scenarios applied to the selected weights. The 7.50% zero-alpha portfolio loses more in the sell-off despite its modeled diversification benefit.")
        pdf.savefig(fig);plt.close(fig)

        fig=base_page("Inputs and interpretation","A retrospective Q3 2026 research comparison in USD",6)
        parts=[
            ("Mandate","Classic USD Moderate, excluding alternatives. The 16 original assets, 45% equity / 50% bond / 5% money-market benchmark, long-only budget and applicable Level 1 and Level 2 bounds are shared by both universes. SPs enter a separate 0–10% sleeve and do not satisfy incumbent group floors. Three bond groups require a minimum 1% even though they have zero benchmark weight. Minimum common feasible TE is about 0.095%."),
            ("Return assumptions","Use the current Q3 research workbook with 11 factor premia. Ordinary assets retain their published base total CMAs. December 2025 fits use 120-month weights for SP betas and statistical alpha. The USD reference cash anchor is 4.25405%. Each SP return is cash plus its factor premium plus 0%, 50% or 100% of its signed alpha. SP histories use estimated six-month Nikkei inputs, cash backing and a 2% issue margin. This is a retrospective Q3 cut."),
            ("Risk assumptions","The enlarged matrix uses the original risk betas, residual variances and Q3 factor covariance. For the SPs, subtract fixed-beta factor exposure from monthly excess log returns, center with 120-month exponential weights over October 2016–September 2026, and multiply weighted residual variance by twelve. Input-estimate and reconstruction flags are retained separately."),
            ("Optimization","The absolute frontier maximizes total expected return under a volatility ceiling and releases TE. The relative frontier maximizes expected return above the fixed policy under a TE ceiling. The official three sheets have identical group ranges for this mandate. All model returns are annual USD estimates over the five-year CMA horizon."),
        ]
        for j,(title,body) in enumerate(parts):
            y=.764-j*.140
            fig.text(.069,y,title,fontsize=11.7,color=INK,weight="bold")
            para(fig,y-.023,body,width=145)
        data=[]
        for sp in SP:
            ar=a.loc[sp];data.append([ar["name"],number(100*ar.vol),*[number(100*(ar.mu0+k*ar.sp_alpha)) for k in (0,.5,1)]])
        table(fig,[.068,.090,.862,.12],data,["SP index","Volatility (%)","0% CMA (%)","50% CMA (%)","100% CMA (%)"],[.32,.17,.17,.17,.17])
        pdf.savefig(fig);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    render(parser.parse_args().out)

