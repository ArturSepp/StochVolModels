"""Independently reconcile native cash, marked holdings, and adjacent-session research returns."""
import argparse
import numpy as np
import pandas as pd
from stage4_books import BASE, ALT, ROOT, REP, CACHE, file_hash, read_panel, write
from stage4_recovery import frame

KEY=["date","series","composition"]
TOL=dict(rtol=1e-11,atol=2e-10,equal_nan=True)


def check(left,right):
    np.testing.assert_allclose(left,right,**TOL)
    return float(np.nanmax(np.abs(np.asarray(left)-np.asarray(right)),initial=0.0))


def summed(rows,daily):
    group=rows.groupby("date")
    return group.position.sum().mask(group.position.count()<group.size()).reindex(daily.index,fill_value=0.)


def brc(root):
    daily=frame(root,"brc_daily").rename(columns={"day":"date","label":"series","nav":"strict_nav"})
    pos=frame(root,"brc_positions").query("day < payment").rename(columns={"day":"date","label":"series"})
    q=frame(root,"brc_issues").query("issued")
    paid=frame(root,"brc_payments")
    repl=frame(root,"brc_recovery").rename(columns={"product":"series"})
    pos=pos.merge(repl[["date","series","issue","mark","method"]],on=["date","series","issue"],how="left",validate="1:1")
    assert pos.method.notna().equals(pos.report_value.isna())
    pos["unit_redemption"]=pos.redemption_pv.fillna(pos.mark)
    elapsed=(pd.to_datetime(pos.date)-pd.to_datetime(pos.issue))/(pd.to_datetime(pos.payment)-pd.to_datetime(pos.issue))
    pos["unit_pv"]=pos.unit_redemption+elapsed*pos.coupon+(1-elapsed)*(1-pos.initial_redemption)
    check(pos.loc[pos.method.isna(),"unit_pv"],pos.loc[pos.method.isna(),"report_value"])
    pos["position"]=pos.units*pos.unit_pv
    pos["unit_reconstructed"]=pos.mark.notna()
    pos.to_parquet(root/"brc_position_values.parquet",index=False)
    pieces=[]; cash_gap=0.
    for series,b in daily.groupby("series"):
        b=b.set_index("date").sort_index()
        spent=q[q.label==series].set_index("day").units.reindex(b.index,fill_value=0.)
        recv=paid[paid.label==series].groupby("day").independent_payment.sum().reindex(b.index,fill_value=0.)
        cash=100+(recv-spent).cumsum()
        cash_gap=max(cash_gap,check(cash,b.cash))
        positions=pos[pos.series==series]
        b["ledger_nav"]=cash+summed(positions,b)
        b["missing_units"]=positions.position.isna().groupby(positions.date).sum().reindex(b.index,fill_value=0)
        b["reconstructed_units"]=positions.groupby("date").unit_reconstructed.sum().reindex(b.index,fill_value=0)
        b["composition"]="individual"
        pieces.append(b.reset_index())
    return pd.concat(pieces),dict(max_brc_cash_error=cash_gap,brc_native_payments=len(paid))


def native_cash(root):
    issues=frame(root,"accrual_issues").query("issued")
    e=frame(root,"accrual_events")
    f=e[e.event=="fixing"].merge(issues,on="trade_id",validate="m:1").sort_values(["trade_id","date"])
    prices=read_panel(CACHE/"local_closes_lows.csv")
    for name,g in f.groupby("name"):
        check(g.native_close,prices[name+"_PX_LAST"].reindex(g.date))
    assert f.source_date.eq(f.fixing_date).where(f.native_close.notna(),f.source_date.isna()).all()
    sign=np.where(f.side=="accumulator",1.,-1.)
    knockout=(sign*(f.native_close-f.barrier)>=0)
    stopped=knockout.groupby(f.trade_id).cummax()
    prior=stopped.groupby(f.trade_id).shift(fill_value=False)
    known=f.native_close.notna()
    uncertain=((~known)&~prior).groupby(f.trade_id).cummax()
    active=~(stopped|uncertain)
    assert (f.status.eq("cancelled")==prior).all() and (f.status.eq("knock_out")== (knockout & ~prior)).all()
    units=sign*f.notional/(f.spot*f.scheduled_fixings)*(1+(sign*(f.native_close/f.spot-f.strike_ratio)<0).astype(int))
    units=units.where(active,0.).mask(uncertain & ~stopped)
    expected=(units*(f.native_close-f.spot*f.strike_ratio)).where(units.ne(0),0.)
    check(f.signed_units,units); err=check(f.fixed_cash,expected)
    f["independent"]=expected
    group=f.groupby(["trade_id","payment_date"]).independent
    buckets=group.sum().mask(group.count()<group.size())
    payments=frame(root,"accrual_payments").set_index(["trade_id","payment_date"])
    assert payments.index.is_unique and payments.index.isin(buckets.index).all()
    payments["independent"]=buckets.reindex(payments.index)
    perr=check(payments.payment,payments.independent)
    return payments.independent.reset_index().rename(columns={"payment_date":"date"}),dict(
        native_fixings=len(f),knockout_events=int((knockout & ~prior).sum()),cancelled_fixings=int(prior.sum()),
        max_fixing_cash_error=err,accrual_payment_buckets=len(payments),max_accrual_payment_error=perr)


def accrual(root):
    payments,stats=native_cash(root)
    alloc=frame(root,"accrual_allocations")
    assert alloc.issued_notional.notna().all()
    alloc=alloc[alloc.issued_notional>0]
    marks=frame(root,"accrual_marks")
    repl=frame(root,"accrual_recovery").rename(columns={"issue":"trade_id"})
    repl["date"]=pd.to_datetime(repl.date)
    marks=marks.merge(repl[["date","trade_id","mark","method"]],how="left",on=["date","trade_id"],validate="1:1")
    marks["unit_pv"]=marks.value.fillna(marks.mark)
    marks["unit_reconstructed"]=marks.mark.notna()
    assert marks.loc[marks.stopped,"remaining_fixings"].eq(0).all()
    assert marks.loc[marks.stopped,"future_fixings_pv"].eq(0).all()
    marks.to_parquet(root/"accrual_unit_values.parquet",index=False)
    daily=frame(root,"accrual_daily").rename(columns={"nav":"strict_nav"})
    journal=frame(root,"accrual_cash_journal")
    pieces=[]; cash_gap=0.; journal_gap=0.
    for (tier,side,composition),b in daily.groupby(["tier","side","composition"]):
        b=b.set_index("date").sort_index()
        a=alloc[(alloc.tier==tier)&(alloc.side==side)&(alloc.composition==composition)]
        j=journal[(journal.tier==tier)&(journal.side==side)&(journal.composition==composition)]
        rec=payments.merge(a[["trade_id","issued_notional"]],on="trade_id",validate="m:1")
        rec["dollars"]=rec.independent*rec.issued_notional/100
        pair=rec.merge(j,on=["trade_id","date"],how="outer",validate="1:1",indicator=True)
        assert pair._merge.eq("both").all()
        journal_gap=max(journal_gap,check(pair.payment,pair.dollars))
        paid=rec.groupby("date").dollars.sum().reindex(b.index,fill_value=0.)
        cash=100+paid.cumsum()
        cash_gap=max(cash_gap,check(cash,b.cash))
        positions=marks.merge(a[["trade_id","issued_notional","maturity","date"]].rename(columns={"date":"issue"}),on="trade_id",validate="m:1")
        positions=positions.loc[positions.date<positions.maturity].copy()
        expected_rows=int((b.index.searchsorted(a.maturity)-b.index.searchsorted(a.date)).sum())
        assert len(positions)==expected_rows and not positions.duplicated(["date","trade_id"]).any()
        assert positions.method.notna().equals(positions.value.isna())
        positions["position"]=positions.unit_pv*positions.issued_notional/100
        b["ledger_nav"]=cash+summed(positions,b)
        b["reconstructed_units"]=positions.groupby("date").unit_reconstructed.sum().reindex(b.index,fill_value=0)
        b["missing_units"]=positions.position.isna().groupby(positions.date).sum().reindex(b.index,fill_value=0)
        b["series"]=side+"_"+tier
        pieces.append(b.reset_index())
    stats.update(max_accrual_cash_error=cash_gap,max_journal_error=journal_gap)
    result=pd.concat(pieces);result["date"]=result.date.dt.strftime("%Y-%m-%d")
    return result,stats


def run(root):
    b,bs=brc(root);a,ac=accrual(root)
    fields=KEY+["cash","strict_nav","ledger_nav","reconstructed_units","missing_units"]
    d=pd.concat([b[fields],a[fields]],ignore_index=True).sort_values(KEY).reset_index(drop=True)
    assert not d.duplicated(KEY).any()
    strict=d.strict_nav.notna()
    assert strict.equals(d.reconstructed_units.add(d.missing_units).eq(0))
    nav_error=check(d.loc[strict,"strict_nav"],d.loc[strict,"ledger_nav"])
    d["nav"]=d.strict_nav.fillna(d.ledger_nav)
    d["nav_reconstructed"]=(~strict)&d.nav.notna()
    d["valuation_basis"]=np.select([strict,d.nav_reconstructed],["strict","reconstructed"],default="unresolved")
    by=d.groupby(["series","composition"],sort=False)
    d["daily_return"]=d.nav/by.nav.shift()-1
    d["strict_daily_return"]=d.strict_nav/by.strict_nav.shift()-1
    d["return_uses_recovery"]=(d.nav_reconstructed|by.nav_reconstructed.shift(fill_value=False)).astype("boolean").where(d.daily_return.notna())
    rec_ret=d.ledger_nav/by.ledger_nav.shift()-1
    ret_error=check(rec_ret,d.daily_return)
    main=d[d.composition=="individual"].copy()
    if root==BASE:
        f=pd.read_csv(REP/"recovered_history/daily_indices.csv",dtype={"return_uses_recovery":"boolean"}).sort_values(["date","series"]).reset_index(drop=True)
        x=main.reset_index(drop=True)
        pd.testing.assert_frame_equal(x[["date","series"]],f[["date","series"]])
        for dest,src in [("nav","nav"),("daily_return","daily_return"),("strict_nav","published_nav"),("strict_daily_return","published_daily_return")]:
            check(x[dest],f[src])
        for col in ["nav_reconstructed","return_uses_recovery"]:
            pd.testing.assert_series_equal(x[col],f[col])
    gate=pd.read_csv(REP/"validation_candidates/20261127/stage2/20261127_provenance_v1/daily_gate.csv")
    assert len(gate)==main.date.nunique() and gate.issue_fit.eq("unavailable").all() and gate.mark_fit.eq("unavailable").all()
    line=pd.read_csv(ALT/"smile_lineage.csv")[["date","same_effective_inputs"]]
    d=d.merge(line,on="date",validate="m:1")
    d["nky_input_basis"]="frozen_provisional" if root==BASE else "90_day_substitution"
    d["qualified_nky_date"]=False
    for name,g in d.groupby("composition"):
        g.to_csv(root/("daily_indices.csv" if name=="individual" else "all_three_daily.csv"),index=False)
    write(root/"ledger_audit.json",dict(**bs,**ac,strict_nav_error=nav_error,adjacent_return_error=ret_error,
                sessions=main.date.nunique(),series=main.series.nunique(),reconstructed_navs=int(main.nav_reconstructed.sum()),
                affected_returns=int(main.return_uses_recovery.sum()),missing_navs=int(main.nav.isna().sum())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("leg",choices=[BASE.name,ALT.name]);a=p.parse_args();run(ROOT/a.leg)
