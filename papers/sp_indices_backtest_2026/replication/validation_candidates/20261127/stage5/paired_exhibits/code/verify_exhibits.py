"""Audit displayed results, assemble the shareable candidate PDFs, and record source hashes."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import matplotlib.dates as md
import numpy as np
import pandas as pd
from cash_books import CASES,PARENT,REP,ROOT,SERIES,digest,save_json,verify_source
from exhibit_data import WINDOWS,te


def compare_rows(cells,expected):
    for i,row in enumerate(expected,1):
        actual=cells[cells.row==i].sort_values("column").text.tolist()
        assert actual==row,(actual,row)


def research_check(root,daily):
    drawn=pd.read_csv(root/"research_exhibit_values.csv")
    cells=drawn[drawn.element=="cell"]
    perf=pd.read_csv(root/"performance_stress.csv").set_index(["window","basis","series"])
    exp=pd.read_csv(root/"underlying_exposures.csv").set_index(["window","basis","series","factor"])
    saa=pd.read_csv(root/"saa_6040.csv").set_index(["basis","series"])
    price=daily.query("basis=='zero_carry'").pivot(index="date",columns="series",values="nav")
    flags=daily.query("basis=='zero_carry'").pivot(index="date",columns="series",values="nav_reconstructed")
    sspa=pd.read_csv(root/"sspa_levels.csv",parse_dates=["date"]).query("basis=='zero_carry'").set_index("date")
    expected=[[] for _ in range(4)]
    pc=lambda x:format(x,".2%")
    for s,name in SERIES.items():
        z,c=[perf.loc["history",basis,s] for basis in ("zero_carry","cash_backed")]
        expected[0].append([name,*map(pc,[z.cagr,c.cagr,z.annual_vol,c.annual_vol,z.worst_drawdown,c.worst_drawdown]),str(int(z.reconstructed_navs))])
        term=("Maturity-only 70%" if s=="maturity_70" else "Continuous "+s.split("_")[1]+"%") if s in list(SERIES)[:4] else ("Sell / " if s.startswith("decumulator") else "Buy / ")+name.split()[1]
        row=[name,term]
        for factor in ["SPX","SX5E","NKY","equal_weight"]:
            e=exp.loc["history","zero_carry",s,factor]
            row.append(f"{e.beta:.3f} / {e.correlation:.3f}")
        expected[1].append(row)
        row=[name]
        for win in WINDOWS:
            z,c=[perf.loc[win,basis,s] for basis in ("zero_carry","cash_backed")]
            row.extend([pc(z.total_return),pc(c.total_return),pc(z.worst_drawdown),str(int(z.flagged_returns))])
        expected[2].append(row)
        z,c=[saa.loc[basis,s] for basis in ("zero_carry","cash_backed")]
        expected[3].append([name,*map(pc,[z.strategy_cagr,c.strategy_cagr,z.tracking_error,c.tracking_error]),f"{z.correlation:.3f}",f"{z.beta:.3f}"])
    for n,rows in enumerate(expected,1):
        compare_rows(cells[cells.page==n],rows)
    back={v:k for k,v in SERIES.items()}
    for r in drawn[drawn.element=="line"].itertuples():
        if r.page==1:
            family=list(SERIES)[:4] if r.panel==0 else list(SERIES)[4:]
            x=price[family]; f=flags[family]
        elif r.page==3:
            start,end=list(WINDOWS.values())[r.panel]
            family=["medium_70","accumulator_medium","decumulator_medium"]
            x=price.loc[start:end,family];x=x/x.iloc[0]-1;f=flags.loc[start:end,family]
        else:
            x=sspa.rename(columns={"gross100":"Gross BRC","net100":"Fee-adjusted BRC","sspa100":"SSPA"})
            f=sspa[["nav_reconstructed"]]
        if r.text.startswith("_"):
            line=pd.Series(.015,index=f.index[f.any(axis=1)])
        else:
            line=x[back.get(r.text,r.text)]
        assert int(r.count)==len(line)
        np.testing.assert_allclose([r.first_x,r.last_x,r.first_y,r.last_y],
            [md.date2num(line.index[0]),md.date2num(line.index[-1]),line.iloc[0],line.iloc[-1]],atol=1e-10)
    return dict(table_data_rows=sum(map(len,expected)),table_cells=len(cells),verified_lines=int(drawn.element.eq("line").sum()))


def verify_cash(case,d):
    root=ROOT/case;source=PARENT/case
    size=pd.read_parquet(root/"rolls.parquet").query("basis=='cash_backed'")
    bil=pd.read_csv(ROOT/"inputs/bil_total_return.csv",parse_dates=["date"],index_col="date").BIL_TR
    brcp=pd.read_parquet(source/"brc_payments.parquet")
    accp=pd.read_parquet(source/"accrual_payments.parquet")
    audits=[]
    for series,b in d.query("basis=='cash_backed'").groupby("series"):
        b=b.set_index("date").sort_index()
        issued=size[size.series==series].set_index("contract")
        r=bil.reindex(b.index).pct_change().fillna(0.)
        np.testing.assert_allclose(b.cash_return_dollars,b.eligible_cash*r,atol=1e-12)
        if series in list(SERIES)[:4]:
            q=brcp[brcp.label==series].copy()
            q["independent"]=q.issue.map(issued.issued_size)*(q.coupon+q.observed_redemption)
            q["day"]=pd.to_datetime(q.day)
            paid=q.groupby("day").independent.sum()
            spend=issued.groupby("date").issued_size.sum().reindex(b.index,fill_value=0)
        else:
            q=accp[accp.trade_id.isin(issued.index)].copy()
            q["independent"]=q.trade_id.map(issued.issued_size)*q.expected/100
            paid=q.groupby("payment_date").independent.sum()
            spend=pd.Series(0.,index=b.index)
        paid=paid.reindex(b.index,fill_value=0)
        assert paid.notna().all()
        np.testing.assert_allclose(paid,b.settlements,atol=1e-11)
        np.testing.assert_allclose(spend,b.principal_invested,atol=1e-11)
        calc=100+(paid-spend+b.cash_return_dollars-b.financing_charge).cumsum()
        np.testing.assert_allclose(calc,b.cash,atol=1e-10)
        audits.append(dict(series=series,max_cash_error=float((calc-b.cash).abs().max()),max_settlement_error=float((paid-b.settlements).abs().max())))
    return audits


def build(rebuild):
    m=verify_source()
    if rebuild:
        for script in ["cash_books.py","exhibit_data.py","render_exhibits.py","weekly_factsheets.py"]:
            subprocess.run([sys.executable,"-B",ROOT/"code"/script],check=True)
    checks={}; primary=[]; daily=[]
    for case in CASES:
        root=ROOT/case
        d=pd.read_parquet(root/"daily.parquet")
        daily.append(d.set_index(["basis","series","date"]).sort_index())
        checks[case]=dict(exhibits=research_check(root,d),funding=verify_cash(case,d),
            weekly=json.loads((root/"factsheet_audit.json").read_text()))
        primary.extend(root/name for name in ["research_exhibits.pdf","factsheet_zero_carry.pdf","factsheet_cash_backed.pdf"])
    assert daily[0].index.equals(daily[1].index)
    risk=[]
    for (basis,s),g in daily[0].groupby(level=["basis","series"]):
        a=g.droplevel(["basis","series"])
        b=daily[1].loc[(basis,s)]
        for window,(start,end) in {"history":(a.index[0],a.index[-1]),**WINDOWS}.items():
            r1=a.loc[start:end].iloc[1:];r2=b.loc[start:end].iloc[1:]
            flags=r1.return_uses_recovery|r2.return_uses_recovery
            dif=r2.daily_return-r1.daily_return
            risk.append(dict(basis=basis,series=s,window=window,pairs=len(dif),using_recovery=int(flags.sum()),te=te(dif),strict_pairs=int((~flags).sum()),strict_te=te(dif[~flags])))
    pd.DataFrame(risk).to_csv(ROOT/"paired_tracking_error.csv",index=False)
    full=ROOT/"stage5_exhibits.pdf"
    pending=full.with_suffix(".pending.pdf")
    subprocess.run(["pdfunite",*primary,pending],check=True)
    def pages(path):
        cmd=subprocess.run(["pdfinfo",path],capture_output=True,text=True,check=True)
        return int(re.search(r"^Pages:\s*(\d+)",cmd.stdout,re.M).group(1))
    assert [pages(f) for f in primary]==[5,1,1]*2 and pages(pending)==14
    pending.replace(full)
    save_json(ROOT/"acceptance.json",dict(qualified_dates=0,qualified_exhibits="pending",scenarios=checks,pdf_pages=14))
    inputs={s:digest(REP/s) for s in [".market_cache/market.csv",".market_cache/SPTGGUT_Index_PX_LAST.csv","recovered_history/performance.csv","recovered_history/sspa_intervals.csv","svm_results/run_manifest.json","accumulator_results/run_manifest.json"]}
    assert json.loads((REP/"accumulator_results/run_manifest.json").read_text())["dealer_quote_observations"]==0
    assert "No matched" in json.loads((REP/"svm_results/run_manifest.json").read_text())["dealer_comparison"]
    save_json(ROOT/"manifest.json",dict(stage=5,qualified_six_month="pending",qualified_nky_dates=m["qualified_nky_dates"],
        stage4_manifest_sha256=digest(PARENT/"manifest.json"),replication_inputs=inputs,qis_version=__import__("importlib.metadata",fromlist=["version"]).version("qis"),
        outputs={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(ROOT.rglob("*")) if p.is_file() and p!=ROOT/"manifest.json" and "__pycache__" not in p.parts}))
    print("Verified both candidate exhibits, funding ledgers, benchmark records and 14 PDF pages",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true");build(parser.parse_args().rebuild)
