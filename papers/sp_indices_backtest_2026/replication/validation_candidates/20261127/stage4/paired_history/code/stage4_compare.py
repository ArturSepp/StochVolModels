"""Compare like-dated scenario results and attribute the difference on the funded vintages."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from audit_stress_marks import WINDOWS
from stage4_books import ROOT, BASE, ALT, REP, read, write
from stage4_indices import check
from stage4_recovery import frame


def output(frame,name):
    frame.to_csv(ROOT/name,index=False)


def statistics():
    results=[]
    for root in (BASE,ALT):
        for filename in ("daily_indices.csv","all_three_daily.csv"):
            d=pd.read_csv(root/filename,parse_dates=["date"],dtype={"return_uses_recovery":"boolean"})
            dates={"full":(d.date.min(),d.date.max()),**WINDOWS}
            for window,(start,end) in dates.items():
                start,end=pd.Timestamp(start),pd.Timestamp(end)
                for (series,composition),g in d[d.date.between(start,end)].groupby(["series","composition"]):
                    g=g.set_index("date").sort_index()
                    assert g.index[[0,-1]].tolist()==[start,end]
                    r=g.daily_return.iloc[1:]
                    path=g.nav; dd=path/path.cummax()-1
                    trough=dd.idxmin(); peak=path.loc[:trough].idxmax()
                    raw=path.iloc[-1]/path.iloc[0]-1
                    compound=(1+r).prod(min_count=len(r))-1
                    cash_series=g.ledger_nav
                    independent=(1+cash_series.pct_change(fill_method=None).iloc[1:]).prod(min_count=len(r))-1
                    check(compound,independent)
                    if r.notna().all(): check(compound,raw)
                    strict=g.strict_daily_return.iloc[1:].dropna()
                    results.append(dict(scenario=root.name,window=window,series=series,composition=composition,
                        start=start.date(),end=end.date(),sessions=len(g),priced_navs=path.count(),
                        strict_navs=g.strict_nav.count(),reconstructed_navs=int(g.nav_reconstructed.sum()),
                        adjacent_returns=r.count(),affected_returns=int(g.return_uses_recovery.iloc[1:].sum()),
                        strict_adjacent_returns=len(strict),qualified_nky_dates=int(g.qualified_nky_date.sum()),
                        start_nav=path.iloc[0],end_nav=path.iloc[-1],endpoint_return=raw,compounded_return=compound,
                        cagr=(1+raw)**(365.25/(end-start).days)-1,volatility=r.std()*np.sqrt(252),
                        strict_adjacent_volatility=strict.std()*np.sqrt(252),max_drawdown=dd.min(),peak=peak.date(),
                        trough=trough.date(),strict_only_compounded_return=(1+strict).prod()-1 if len(strict)==len(r) else np.nan))
    stats=pd.DataFrame(results)
    output(stats,"performance_and_coverage.csv")
    ix=["series","composition","window","start","end","sessions"]
    b,a=(stats[stats.scenario==leg.name].set_index(ix) for leg in (BASE,ALT))
    comp=b[["peak","trough"]].add_prefix("baseline_").join(a[["peak","trough"]].add_prefix("substitution_"))
    for col in ["end_nav","endpoint_return","cagr","volatility","max_drawdown","reconstructed_navs","affected_returns","strict_adjacent_volatility"]:
        comp["baseline_"+col]=b[col];comp["substitution_"+col]=a[col];comp["delta_"+col]=a[col]-b[col]
    output(comp.reset_index(),"scenario_differences.csv")
    return stats,comp.reset_index()


def paired_flags():
    keys=["date","series","composition"]
    columns=["nav_reconstructed","return_uses_recovery","reconstructed_units","missing_units","valuation_basis"]
    def flags(root):
        frames=[pd.read_csv(root/name,dtype={"return_uses_recovery":"boolean"}) for name in ("daily_indices.csv","all_three_daily.csv")]
        return pd.concat(frames).set_index(keys)[columns].sort_index()
    b,a=flags(BASE),flags(ALT)
    assert b.index.equals(a.index)
    output(b.add_prefix("baseline_").join(a.add_prefix("substitution_")).reset_index(),"paired_reconstruction_flags.csv")


def pilot_check():
    pilot=pd.read_csv(REP/"validation_candidates/20261127/stage3/baseline_90d_pilot/paired_issues.csv")
    results=[]
    for root,leg in ((BASE,"baseline"),(ALT,"substitution")):
        b=frame(root,"brc_issues").rename(columns={"label":"product","coupon":"quote"})
        a=frame(root,"accrual_issues").query("name=='NKY'").copy()
        a["day"]=a.issue.dt.strftime("%Y-%m-%d");a["product"]=a.name+"_"+a.side;a["quote"]=a.strike_ratio
        cols=["day","product","issued","quote"]
        t=pilot.merge(pd.concat([b[cols],a[cols]]),on=["day","product"],validate="1:1",how="left")
        assert t.issued.notna().all() and t.issued.equals(t[leg+"_status"].eq("ok"))
        error=abs(t["quote"]-t[leg+"_quote"])*1e4
        # Stage 3 recorded the independent PDE root comparison at 0.0001461 bp.
        assert error.max()<0.001
        results.append(dict(leg=leg,attempts=len(t),accepted=int(t.issued.sum()),max_quote_error_bp=error.max()))
    write(ROOT/"pilot_reconciliation.json",results)


def vintage_products(root):
    b=frame(root,"brc_issues").rename(columns={"label":"series","day":"issue","units":"size","coupon":"term","status":"quote_status"})
    b["name"]="basket";b["contract"]=b.issue+"_"+b.series
    pay=frame(root,"brc_payments").rename(columns={"label":"series"})
    b=b.merge(pay[["issue","series","independent_payment"]],on=["issue","series"],how="left",validate="1:1")
    b["cash_received"]=b.independent_payment.fillna(0.)
    b["funding_status"]=np.where(b.issued,"funded","unissued");b["eligible"]=b.issued
    a=frame(root,"accrual_allocations").query("composition=='individual'").rename(
        columns={"date":"issue","trade_id":"contract","issued_notional":"size","strike_ratio":"term"})
    a["issue"]=a.issue.dt.strftime("%Y-%m-%d");a["series"]=a.side+"_"+a.tier
    a["eligible"]=a.quote_status.eq("ok")
    pay=frame(root,"accrual_cash_journal").query("composition=='individual'")
    pay["series"]=pay.side+"_"+pay.tier
    cash=pay.groupby(["series","trade_id"]).payment.sum().rename("cash_received").reset_index().rename(columns={"trade_id":"contract"})
    a=a.merge(cash,on=["series","contract"],how="left",validate="1:1")
    a["cash_received"]=a.cash_received.fillna(0.)
    fields=["issue","series","name","contract","eligible","quote_status","funding_status","size","term","cash_received"]
    return pd.concat([b[fields],a[fields]],ignore_index=True).set_index(fields[:4]).sort_index()


def positions(root):
    b=frame(root,"brc_position_values")
    a=frame(root,"accrual_unit_values")
    b["contract"]=b.issue+"_"+b.series
    b=b.rename(columns={"units":"weight"})
    a["date"]=a.date.dt.strftime("%Y-%m-%d")
    a=a.rename(columns={"trade_id":"contract"})
    alloc=frame(root,"accrual_allocations").query("composition=='individual' and issued_notional>0").copy()
    alloc["series"]=alloc.side+"_"+alloc.tier
    alloc["weight"]=alloc.issued_notional/100
    alloc["maturity"]=alloc.maturity.dt.strftime("%Y-%m-%d")
    def book(series):
        if series in set(b.series):
            return b.loc[b.series==series,["date","contract","weight","unit_pv","unit_redemption"]].copy()
        g=alloc[alloc.series==series][["trade_id","weight","maturity","strike_ratio"]].rename(columns={"trade_id":"contract"})
        f=a[["date","contract","unit_pv","stopped","remaining_fixings"]].merge(g,on="contract",validate="m:1")
        return f[f.date<f.maturity].drop(columns="maturity")
    return book


EFFECTS=["common_mark","common_terms","common_size","participation"]


def attribution():
    orig,alt=map(vintage_products,(BASE,ALT))
    assert orig.index.equals(alt.index)
    v=orig.add_prefix("baseline_").join(alt.add_prefix("substitution_")).reset_index()
    v["issue_input_scope"]=np.where(v.name.isin(["NKY","basket"]),"provisional_nky","regional_control")
    for col in ["term","size","cash_received"]:
        v["delta_"+col]=v["substitution_"+col]-v["baseline_"+col]
    output(v,"vintage_issues_and_cash.csv")
    base,new=map(positions,(BASE,ALT))
    books=[pd.read_csv(root/"daily_indices.csv",dtype={"return_uses_recovery":"boolean"}).set_index(["series","date"]) for root in (BASE,ALT)]
    same=pd.read_csv(ALT/"smile_lineage.csv").set_index("date").same_effective_inputs
    oldmarks=frame(ALT,"fixed_old_terms_accrual_marks")
    oldmarks["date"]=oldmarks.date.dt.strftime("%Y-%m-%d")
    oldmarks=oldmarks.rename(columns={"trade_id":"contract","value":"revalued_old_strike"})
    results=[];writer=None;checks=[]
    try:
        for series in sorted(v.series.unique()):
            s=base(series).merge(new(series),on=["date","contract"],how="outer",suffixes=("_b","_a"),indicator=True,validate="1:1")
            shared=s._merge.eq("both")
            if "unit_redemption_a" in s:
                fixed=s.unit_pv_b+(s.unit_redemption_a-s.unit_redemption_b)
            else:
                s=s.merge(oldmarks[["date","contract","revalued_old_strike"]],on=["date","contract"],how="left",validate="1:1")
                shared=s._merge.eq("both")
                fixed=s.revalued_old_strike.copy()
                same_terms=s.strike_ratio_b.eq(s.strike_ratio_a)
                fixed=fixed.mask(same_terms,s.unit_pv_a)
                same_market=s.date.map(same) | ~s.contract.str.contains("_NKY_") | s.stopped_b.eq(True) | s.remaining_fixings_b.eq(0)
                fixed=fixed.mask(same_market,s.unit_pv_b)
            s["series"]=series
            s["fixed_old_terms_pv"]=fixed.where(shared)
            s["common_mark"]=(s.weight_b*(fixed-s.unit_pv_b)).where(shared,0.)
            s["common_terms"]=(s.weight_b*(s.unit_pv_a-fixed)).where(shared,0.)
            s["common_size"]=((s.weight_a-s.weight_b)*s.unit_pv_a).where(shared,0.)
            s["participation"]=np.select([s._merge.eq("left_only"),s._merge.eq("right_only")],
                                          [-s.weight_b*s.unit_pv_b,s.weight_a*s.unit_pv_a],default=0.)
            s["participation_status"]=s._merge.astype(str)
            s=s.sort_values(["date","contract"])
            keep=["date","contract","series","participation_status","weight_b","weight_a","unit_pv_b","unit_pv_a","fixed_old_terms_pv",*EFFECTS]
            table=pa.Table.from_pandas(s[keep],preserve_index=False)
            if writer is None: writer=pq.ParquetWriter(ROOT/"daily_vintage_attribution.parquet",table.schema)
            writer.write_table(table)
            g=s.groupby("date")[EFFECTS]
            total=g.sum().mask(g.count().ne(g.size(),axis=0))
            d0,d1=(d.loc[series] for d in books)
            total=total.reindex(d0.index,fill_value=0.)
            total["cash_change"]=d1.cash-d0.cash
            total["nav_change"]=d1.nav-d0.nav
            total["attributed"]=total[EFFECTS+["cash_change"]].sum(axis=1,min_count=5)
            complete=total.attributed.notna() & total.nav_change.notna()
            error=check(total.loc[complete,"nav_change"],total.loc[complete,"attributed"])
            checks.append(dict(series=series,positions=len(s),common_positions=int(shared.sum()),
                               unresolved_common_marks=int((shared & fixed.isna()).sum()),complete_days=int(complete.sum()),max_error=error))
            total["series"]=series;results.append(total.reset_index())
    finally:
        if writer is not None: writer.close()
    output(pd.concat(results),"daily_attribution.csv")
    write(ROOT/"attribution_audit.json",checks)
    return v


if __name__=="__main__":
    statistics();paired_flags();pilot_check();attribution()
