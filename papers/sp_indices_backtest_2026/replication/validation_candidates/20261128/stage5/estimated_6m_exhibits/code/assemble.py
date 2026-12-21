"""Render and verify the estimated-scenario pages and their three-way comparisons."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import estimated_charts as chart


CASES = ["baseline","substitution_90d","estimated_6m"]
NAMES = ["Frozen","90-day","Estimated 6M"]


def external_checks(out, rep):
    daily=pd.read_parquet(out/"daily.parquet")
    bench=pd.read_csv(rep/".market_cache/SPTGGUT_Index_PX_LAST.csv",parse_dates=["date"],index_col="date").iloc[:,0]
    official=pd.read_csv(rep/".market_cache/market.csv",usecols=["date","SSPA"],parse_dates=["date"],index_col="date").SSPA
    saa=pd.read_csv(out/"saa_6040.csv").set_index(["basis","series"])
    sspa=pd.read_csv(out/"sspa_summary.csv").set_index("basis")
    rows=pd.read_csv(out/"sspa_intervals.csv",parse_dates=["day","previous_day"])
    for key,g in daily.groupby(["basis","series"]):
        g=g.set_index("date").sort_index()
        b=bench.reindex(g.index)
        rp=g.nav.pct_change(fill_method=None); rb=b.pct_change(fill_method=None)
        valid=rb.notna() & rp.notna()
        v,w=rp[valid],rb[valid]
        rec=saa.loc[key]
        assert len(v)==rec.adjacent_pairs and b.notna().sum()==rec.common_closes
        np.testing.assert_allclose([v.corr(w),v.cov(w)/w.var(),(v-w).std()*np.sqrt(252)],
                                   [rec.correlation,rec.beta,rec.tracking_error],atol=1e-12)
        if key[1]!="maturity_70":
            continue
        proxy=(1+rp-.01*g.index.to_series().diff().dt.days/365).fillna(1).cumprod()
        intervals=rows[rows.basis==key[0]]
        a,b=pd.DatetimeIndex(intervals.previous_day),pd.DatetimeIndex(intervals.day)
        expected=proxy.reindex(b).to_numpy()/proxy.reindex(a).to_numpy()-1
        obs=official.reindex(b).to_numpy()/official.reindex(a).to_numpy()-1
        np.testing.assert_allclose(expected,intervals.proxy_net_return,atol=1e-12)
        np.testing.assert_allclose(obs,intervals.sspa_return,atol=1e-12)
        one=g.index.get_indexer(b)-g.index.get_indexer(a)==1
        full=one & g.funded_lines.loc[b].eq(12).to_numpy() & g.funded_lines.loc[a].eq(12).to_numpy()
        z=sspa.loc[key[0]]
        assert one.sum()==z.single_session and full.sum()==z.fully_funded_single_session
        for mask,stat in [(one,z.including_cash_te),(full,z.fully_funded_te)]:
            val=(expected-obs)[mask].std(ddof=1)*np.sqrt(252) if mask.sum()>=2 else np.nan
            np.testing.assert_allclose(val,stat,atol=1e-11,equal_nan=True)
    return {"saa_series_basis_checks":len(saa),"sspa_basis_checks":len(sspa),
            "sspa_fee":"1% per year, ACT/365 applied each joint-session return"}


def comparison_pages(root, reference, series):
    folders={**{case:reference/case for case in CASES[:2]},CASES[-1]:root/CASES[-1]}
    pages=[]; cells=[]; curves=[]
    def metric(name,keys):
        return {case:pd.read_csv(f/(name+".csv")).set_index(keys) for case,f in folders.items()}
    perf=metric("performance_stress",["basis","series","window"])
    saa=metric("saa_6040",["basis","series"])
    sspa=metric("sspa_summary","basis")
    def title(name,sub):
        f=plt.figure(figsize=(12,9))
        chart.label(f,.055,.961,"Nikkei six-month sensitivity   /   Scenario comparison",fontsize=10,weight="bold",color=chart.TEAL)
        chart.label(f,.055,.911,name,fontsize=24,weight="semibold")
        chart.label(f,.055,.850,sub,fontsize=11,color=chart.MUTED)
        return f
    def tab(f,box,headers,rows,widths):
        t=chart.table(f,box,headers,rows,font=10,widths=widths)
        for i, row in enumerate([headers,*rows]):
            for j,val in enumerate(row):
                actual=t.get_celld()[(i,j)].get_text().get_text()
                assert actual==val
                cells.append(dict(page=len(pages)+1,row=i,column=j,text=val))
    def finish(f,pdf):
        num=len(pages)+1
        chart.label(f,.055,.048,"Six-month estimates retain the frozen 180-day forward. Historical expiry and forward qualification is pending.",fontsize=8,color=chart.MUTED)
        chart.label(f,.945,.048,f"{num} / 3",ha="right",fontsize=8,color=chart.MUTED)
        pdf.savefig(f);plt.close(f);pages.append(num)
    pct=chart.pct
    with PdfPages(root/"three_way_exhibits.pdf") as pdf:
        f=title("60/40 allocation benchmark","S&P Target Risk Balanced Total Return (SPTGGUT)   ·   zero cash carry   ·   29 Oct 2010 to 10 Sep 2026")
        benchmark=saa[CASES[0]].iloc[0]
        chart.section(f,.055,.767,"Annualized strategy return and tracking error to the 60/40 benchmark")
        tab(f,[.055,.34,.89,.37],["Index","Frozen CAGR","90-day CAGR","6M CAGR","Frozen TE","90-day TE","6M TE"],
            [[label,*[pct(saa[c].at[("zero_carry",s),metric]) for metric in ("strategy_cagr","tracking_error") for c in CASES]]
             for s,label in series.items()],[.16,.15,.15,.13,.14,.14,.13])
        chart.label(f,.055,.28,f"The 60/40 benchmark earned {pct(benchmark.benchmark_cagr)} annualized over {int(benchmark.common_closes):,} common closes. "
                    f"Tracking error uses {int(benchmark.adjacent_pairs):,} adjacent daily returns.\n"
                    "A missing interior benchmark close excludes both adjoining returns. CAGR uses the common start and end levels.",fontsize=10.5)
        z=[saa[c].loc[("cash_backed","medium_70")] for c in CASES]
        chart.label(f,.055,.173,"With Treasury bill cash backing, the continuous 70% BRC earned "
                    +", ".join(f"{pct(row.strategy_cagr)} ({label})" for row,label in zip(z,NAMES))+".\n"
                    "The weekly factsheets provide a separate view of the same observed benchmark overlap.",fontsize=10.5)
        finish(f,pdf)
        f=title("Returns in the two stress windows","Cumulative USD returns   ·   zero cash carry   ·   same start and end closes in all three scenarios")
        chart.label(f,.384,.763,"2020 selloff",fontsize=13,color=chart.TEAL,weight="semibold",ha="center")
        chart.label(f,.758,.763,"2024–25 rally",fontsize=13,color=chart.TEAL,weight="semibold",ha="center")
        tab(f,[.055,.337,.89,.377],["Index","Frozen","90-day","6M est.","Frozen","90-day","6M est."],
            [[label,*[pct(perf[c].at[("zero_carry",s,w),"total_return"]) for w in ("selloff","rally") for c in CASES]]
             for s,label in series.items()],[.16,.14,.14,.14,.14,.14,.14])
        chart.label(f,.055,.276,"The selloff runs from 31 January to 31 March 2020 (38 returns). The rally runs from 31 January 2024 to 31 January 2025 (231 returns).\n"
                    "Every close in both windows used a modelled Nikkei smile. Individual books can also contain reconstructed unit marks.",fontsize=10)
        chart.label(f,.055,.171,"With Treasury bill cash backing, estimated 70% continuous BRC returns were "
                    +pct(perf[CASES[2]].at[("cash_backed","medium_70","selloff"),"total_return"])+" in the selloff and "
                    +pct(perf[CASES[2]].at[("cash_backed","medium_70","rally"),"total_return"])+" in the rally.\n"
                    "The detailed stress exhibit also shows drawdowns and returns with a reconstructed endpoint.",fontsize=10)
        finish(f,pdf)
        f=title("Maturity-only 70% BRC against SSPA","USD SSPA Barrier Reverse Convertibles Index   ·   30 Aug 2024 to 20 Nov 2026")
        levels={c:pd.read_csv(loc/"sspa_levels.csv",parse_dates=["date"]).query("basis=='zero_carry'").set_index("date")
                for c,loc in folders.items()}
        panel=pd.DataFrame({l:levels[c].net100 for c,l in zip(CASES,NAMES)})
        panel["SSPA"]=levels[CASES[0]].sspa100
        ax=chart.plot(f,[.067,.53,.86,.23],panel,"Fee-adjusted strategy and observed SSPA levels · zero cash carry · start = 100")
        for line,col in zip(ax.lines,panel.columns,strict=True):
            np.testing.assert_allclose(line.get_ydata(),panel[col]);np.testing.assert_array_equal(line.get_xdata(),panel.index)
            curves.append(dict(page=3,line=col,dates=len(panel),first=panel[col].iloc[0],last=panel[col].iloc[-1]))
        chart.section(f,.055,.451,"Tracking error, funding and price recovery")
        rows=[]
        for c,label in zip(CASES,NAMES):
            z=sspa[c].loc["zero_carry"];b=sspa[c].loc["cash_backed"]
            rows.append([label,pct(z.including_cash_te),pct(b.including_cash_te),pct(z.mean_opening_cash_weight),
                         str(int(z.fully_funded_single_session)),pct(z.fully_funded_te) if np.isfinite(z.fully_funded_te) else "—",
                         str(int(z.reconstructed_single_session))])
        tab(f,[.055,.258,.89,.153],["Scenario","Zero TE","BIL TE","Cash weight¹","Full pairs","Full TE¹","Recovery pairs"],rows,
            [.18,.12,.12,.16,.12,.12,.18])
        chart.label(f,.055,.215,"¹ Zero cash carry. Cash weight is the average at the opening close. Full pairs have twelve funded lines at both ends.\n"
                    "All-sample TE uses the 508 single-session pairs. Two multi-session intervals enter cumulative performance only.\n"
                    "All 508 candidate pairs had an outstanding contract issued using an estimated smile. The proxy deducts 1% annually on ACT/365.",fontsize=10)
        finish(f,pdf)
    pd.DataFrame(cells).to_csv(root/"comparison_display_cells.csv",index=False)
    pd.DataFrame(curves).to_csv(root/"comparison_display_curves.csv",index=False)
    return {"table_cells":len(cells),"curves":len(curves),"pages":len(pages)}


def render(root,reference,replay,cash,verifier):
    import weekly_factsheets as weekly
    case=CASES[-1]
    out=root/case
    daily=pd.read_parquet(out/"daily.parquet")
    coverage=pd.read_csv(out/"estimate_coverage.csv")
    stress=coverage[coverage.window.isin(["selloff","rally"])]
    assert stress.sessions.eq(stress.model_closes).all()
    ss=pd.read_csv(out/"sspa_summary.csv")
    assert ss.single_session_with_estimated_issue_outstanding.eq(ss.single_session).all() and ss.single_session.eq(508).all()
    checks=external_checks(out,cash.REP)
    chart.run(case)
    checks["research"]=verifier.research_check(out,daily)
    weekly.TITLES[case]="Estimated six-month Nikkei sensitivity"
    draw=weekly.draw
    methods=daily.drop_duplicates("date").set_index("date").nky_input_basis
    def draw_with_estimates(prices,flags,case,basis):
        fig=draw(prices,flags,case,basis)
        selected=methods.loc[prices.index]
        chart.estimate_ticks(fig.axes[0],selected)
        fig.text(.016,.0355,f"Gold ticks mark {selected.eq('market_model').sum():,} model dates and blue ticks mark "
                 f"{selected.eq('carry').sum()} historical carries on the common benchmark closes.",fontsize=8)
        return fig
    weekly.draw=draw_with_estimates
    weekly.run(case)
    checks["weekly"]=json.loads((out/"factsheet_audit.json").read_text())
    checks["comparison"]=comparison_pages(root,reference,cash.SERIES)
    primary=[root/"three_way_exhibits.pdf",out/"research_exhibits.pdf",out/"factsheet_zero_carry.pdf",out/"factsheet_cash_backed.pdf"]
    def page_count(path):
        info=subprocess.check_output(["pdfinfo",str(path)], text=True)
        return int(re.search(r"^Pages:\s*(\d+)",info,re.M)[1])
    assert [page_count(p) for p in primary]==[3,5,1,1]
    temp=root/"stage5_exhibits.pending.pdf"
    if lib := os.environ.get("STAGE5_PDF_LIB"):
        sys.path.append(lib)
    try:
        from pypdf import PdfWriter
    except ImportError:
        subprocess.run(["pdfunite",*primary,temp],check=True)
    else:
        with PdfWriter() as writer:
            for pdf in primary:
                writer.append(str(pdf),import_outline=False)
            writer.add_metadata({"/Title":"Nikkei six-month sensitivity | SAA, stress and benchmarks"})
            writer.write(str(temp))
    assert page_count(temp)==10
    temp.replace(root/"stage5_exhibits.pdf")
    checks.update(pdf_pages=10,independently_qualified_dates=0,estimate_methods={"carry":6,"market_model":2891},
                  cash_settlement_checks=json.loads((out/"cash_settlement_checks.json").read_text()),
                  cash_control=json.loads((out/"cash_audit.json").read_text()))
    cash.save_json(root/"acceptance.json",checks)
    report = """# Estimated Nikkei six-month sensitivity exhibits

The candidate covers ten funded indices in USD from 29 October 2010 to 24 November 2026. The first three pages compare the frozen baseline, 90-day substitution and estimated six-month replay. The next five pages cover the candidate history, underlying exposures, stress windows, allocation benchmark, SSPA comparison and source conventions. The final two pages contain the weekly 60/40 factsheets for zero cash carry and Treasury bill backing. [Exhibit pack](stage5_exhibits.pdf)

The daily ledger records the archived provisional smile on 852 joint closes, short carry on six and model estimates on 2,891. Each estimate retains its source anchor and age. The candidate uses the frozen 180-day forward. Independent historical six-month expiry and forward qualification remains pending. [Daily ledgers and source flags](estimated_6m/daily.parquet) · [Funded rolls and source flags](estimated_6m/rolls.parquet) · [Window coverage](estimated_6m/estimate_coverage.csv)

The ten zero-carry histories and reconstruction flags reconcile to the estimated Stage 4 replay. Each cash-backed book earns the observed BIL total return on positive opening cash. The audit independently checks cash interest, settlement, reinvestment, benchmark returns and the SSPA fee of 1% per year on ACT/365. Source status, recovery status and the continued presence of funded contracts issued on estimates are recorded separately. [Acceptance checks](acceptance.json) · [Source and output hashes](manifest.json)

| Comparison | Data |
| --- | --- |
| Performance and dated stress returns | [Ten books and two cash conventions](comparison_performance_stress.csv) |
| SPTGGUT allocation benchmark | [CAGR, beta, correlation, tracking error and dated coverage](comparison_saa_6040.csv) |
| Regional and equal-weight basket exposure | [Betas and correlations](comparison_underlying_exposures.csv) |
| Covered decumulator | [Combined USD equity and derivative results](comparison_covered_decumulator.csv) |
| Maturity-only 70% BRC against SSPA | [Three scenarios](comparison_sspa_summary.csv) · [Candidate intervals and estimate flags](estimated_6m/sspa_intervals.csv) |
| Scenario-to-scenario tracking error | [Full sample and stress windows](paired_tracking_error.csv) |

Differences in the comparison tables are the estimated scenario less each reference. Rates and differences in rates use decimal units. CAGR against SPTGGUT uses the observed benchmark overlap ending on 10 September 2026. Risk statistics exclude pairs crossing a missing benchmark close. The SSPA tracking errors use single-session intervals through 20 November 2026.

## Reproduction

Use the repository interpreter under C:/Python/StochVolModels312, with its paper-runtime/sp_indices_pinned_deps directory on PYTHONPATH. Run [build.py](code/build.py) with the paper path as --paper and a new candidate directory as --output. The renderer uses Poppler for page verification. For PDF assembly it accepts an installed pypdf, a package directory supplied in STAGE5_PDF_LIB, or pdfunite. All inputs are archived locally.
"""
    (root/"REPORT.md").write_text(report,encoding="utf-8")
    cash.save_json(root/"manifest.json",dict(stage=5,scenario=case,qualified_six_month="pending",
           sources=json.loads((root/"candidate_inputs.json").read_text()),
           code={p.name:cash.digest(p) for p in Path(__file__).parent.glob("*.py")},
           outputs={p.relative_to(root).as_posix():cash.digest(p) for p in sorted(root.rglob("*"))
                    if p.is_file() and p!=root/"manifest.json" and "code" not in p.relative_to(root).parts}))
    print("Verified ten PDF pages, weekly factsheets and both funded books",flush=True)
