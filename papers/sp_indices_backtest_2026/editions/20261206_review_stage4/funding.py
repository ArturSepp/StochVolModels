"""Replay the twelve original slots and the investor's fee-adjusted cash and positions."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd

KEYS=["date","contract","asset","slot","eligible","retry"]
def events(df):
    return {k:list(g.itertuples(index=False)) for k,g in df.groupby("date",sort=False)}

def ledger(days,rates,quotes,transfers,marks,lev,upfront=0.):
    assert quotes.contract.is_unique and not marks.duplicated(["date","contract"]).any()
    size={};hold={};roll=[];flows=[]
    cells=1 if lev is None else 3
    cash=np.full((12,cells),100/(12*cells))
    qe=events(quotes);pe=events(transfers)
    for day,rate in zip(days,rates,strict=True):
        opening=cash.sum();carry=cash.clip(min=0)*rate;cash+=carry
        paid=spent=turn=fee_paid=0.
        for a in pe.get(day,()):
            s,i=hold[a.contract];flow=size[a.contract]*a.payout
            cash[s,i]+=flow;paid+=flow
        entries=qe.get(day,())
        for a in entries:
            if not a.retry and a.asset==0 and cells>1:
                balance=cash[a.slot].sum()
                if balance>0:cash[a.slot]=balance/cells
        for a in entries:
            free=cash[a.slot,a.asset]
            qty=max(free,0)*(1 if lev is None else lev) if a.eligible else 0.
            assert a.contract not in hold
            size[a.contract]=qty;hold[a.contract]=(a.slot,a.asset)
            if lev is None:cash[a.slot,a.asset]-=qty;spent+=qty
            if upfront:
                cash[a.slot,a.asset]-=qty*upfront;fee_paid+=qty*upfront
            turn+=qty
            roll.append((day,a.contract,a.slot,a.asset,a.retry,qty,free))
        flows.append((day,opening,carry.sum(),paid,spent,cash.sum(),turn,fee_paid))
    books=pd.DataFrame(flows,columns=["date","opening_cash","bill_interest","settlements","principal_invested","cash","issued_notional","explicit_fee_paid"]).set_index("date")
    np.testing.assert_allclose(100+(books.bill_interest+books.settlements-books.principal_invested-books.explicit_fee_paid).cumsum(),books.cash,atol=1e-8,rtol=0)
    book=marks.assign(qty=marks.contract.map(size))
    assert book.qty.notna().all()
    book=book[book.qty>0].copy();book["pv"]=book.qty*book.unit_pv
    assert np.isfinite(book.pv).all()
    books["positions"]=book.groupby("date").pv.sum().reindex(days,fill_value=0)
    books["reconstructed_units"]=book.groupby("date").unit_reconstructed.sum().reindex(days,fill_value=0)
    books["funded_lines"]=book.groupby("date").size().reindex(days,fill_value=0)
    books["nav"]=books.cash+books.positions
    rolls=pd.DataFrame(roll,columns=["date","contract","slot","asset","retry","size","available_cash"])
    # Independently aggregate paid contractual units, and journal every original slot's turnover.
    expected=transfers.payout*transfers.contract.map(size)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(expected.groupby(transfers.date).sum().reindex(days,fill_value=0),books.settlements,atol=1e-10)
    np.testing.assert_allclose(rolls.groupby("date")["size"].sum().reindex(days,fill_value=0),books.issued_notional,atol=1e-10)
    return books,rolls

def run(p,out):
    v=p/"replication/validation_candidates";e=v/"20261128/estimated_6m_replay/estimated_6m";b=v/"20261203/embedded_fee_2pct/estimated_6m"
    load=lambda f,n:pd.read_parquet(f/(n+".parquet"))
    d=load(b,"daily").query("composition=='individual' and basis=='cash_backed'")
    days=pd.DatetimeIndex(sorted(d.date.unique()));levels=pd.read_csv(v/"20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",index_col="date",parse_dates=True).BIL_TR.loc[days]
    rates=levels.pct_change().fillna(0).to_numpy()
    B=load(b,"brc_issues");BV=load(e,"brc_position_values");BP=load(e,"brc_payments");A=load(b,"accrual_issues")
    AV=load(b,"accrual_marks");AP=load(b,"accrual_payments")
    rQ=load(out,"brc_issues");rV=load(out,"brc_marks");rP=load(out,"brc_payments")
    aQ=load(out,"accrual_issues");aV=load(out,"accrual_marks");aP=load(out,"accrual_payments")
    traj=[];rolls=[];stats=[];analysis=out/"analysis";analysis.mkdir(exist_ok=True)
    for series,ref in d.groupby("series"):
        ref=ref.set_index("date").loc[days]
        is_brc=series in set(B.label)
        cases=[("main",.02,False),("retry",.02,True),("zero_margin",0.,False)]
        if is_brc:
            cases += [(n,f,False) for n,f in (("margin_1",.01),("margin_157",.0157),("margin_3",.03),("margin_32",.032),("margin_33",.033),("margin_325",.0325),("margin_35",.035))]
        else:
            cases.append(("upfront_cash",.02,False))
        for sc,fee,retry in cases:
            if is_brc:
                q=B[B.label.eq(series)].rename(columns={"day":"contract"}).copy();q["date"]=pd.to_datetime(q.contract);q["eligible"]=q.issued;q["asset"]=0
                q["new_coupon"]=q.coupon-fee/q.discount
                term=q.set_index("contract").new_coupon
                v0=BV[BV.series.eq(series)].rename(columns={"issue":"contract"}).copy();v0["date"]=pd.to_datetime(v0.date)
                age=(v0.date-pd.to_datetime(v0.contract))/(pd.to_datetime(v0.payment)-pd.to_datetime(v0.contract))
                v0["unit_pv"]+=age*(v0.contract.map(term)-v0.coupon)
                pay=BP[BP.label.eq(series)].rename(columns={"issue":"contract","day":"date"}).copy()
                pay["payout"]=pay.observed_redemption+pay.contract.map(term)
                lev=None
                rq=rQ[rQ.series.eq(series)].copy();rq["date"]=rq.issue;rq["contract"]="retry_"+rq.issue.astype(str)
                rq["asset"]=0
                rv=rV[rV.series.eq(series)].copy();rv["contract"]="retry_"+rv.issue.astype(str)
                rp=rP[rP.series.eq(series)].copy();rp["contract"]="retry_"+rp.issue.astype(str)
            else:
                side,tier=series.split("_");lev={"low":.5,"medium":1.,"high":1.5}[tier]
                q=A[A.side.eq(side)].rename(columns={"trade_id":"contract","issue":"date"}).copy();q["eligible"]=q.issued
                names={"SPX":0,"SX5E":1,"NKY":2};q["asset"]=q.name.map(names)
                v0=AV[AV.trade_id.isin(q.contract)].rename(columns={"trade_id":"contract"}).copy()
                embedded=fee>0 and sc!="upfront_cash"
                v0["unit_pv"]=v0.net_pv/100 if embedded else v0.unit_pv/100
                if not embedded:v0["unit_reconstructed"]=v0.gross_unit_reconstructed
                pay=AP[AP.trade_id.isin(q.contract)].rename(columns={"trade_id":"contract","payment_date":"date"}).copy()
                pay["payout"]=(pay.fee_cash if embedded else pay.gross_cash)/100.
                rq=aQ[aQ.side.eq(side)].copy();rq["date"]=rq.issue;rq["asset"]=rq.name.map(names)
                rv=aV[aV.contract.isin(rq.contract)];rp=aP[aP.contract.isin(rq.contract)].rename(columns={"payment_date":"date"})
            q["slot"]=q.date.dt.month-1;q["retry"]=False
            if retry:
                rq["slot"]=rq.slot.dt.month-1;rq["retry"]=True;rq["eligible"]=True
                assert not (set(q.contract)&set(rq.contract))
                assert not rq.duplicated(["slot","date","asset"]).any()
                q=pd.concat([q[KEYS],rq[KEYS]],ignore_index=True)
                pay=pd.concat([pay[["date","contract","payout"]],rp[["date","contract","payout"]]],ignore_index=True)
                cols=["date","contract","unit_pv","unit_reconstructed"]
                v0=pd.concat([v0[cols],rv[cols]],ignore_index=True)
            pay["date"]=pd.to_datetime(pay.date)
            book,rr=ledger(days,rates,q[KEYS],pay[["date","contract","payout"]],v0,lev,fee if sc=="upfront_cash" else 0.)
            if sc in ("main","zero_margin"):
                field="nav" if fee else "gross_nav"
                np.testing.assert_allclose(book.nav,ref[field],rtol=0,atol=2e-8)
                if sc=="main":
                    np.testing.assert_allclose(book.cash,ref.cash,rtol=0,atol=2e-9)
                    np.testing.assert_array_equal(book.reconstructed_units,ref.reconstructed_units)
            if sc=="retry":
                extra=rr[rr.retry]
                assert extra["size"].gt(0).all()
                rolls.append(extra.assign(series=series))
            book["valuation_nky_basis"]=ref.nky_input_basis;book["valuation_nky_estimated"]=ref.nky_estimated
            book["published_reconstruction_flag"]=ref.nav_reconstructed;book["candidate_reconstruction_flag"]=book.reconstructed_units.gt(0)
            book["candidate_return_uses_recovery"]=(book.candidate_reconstruction_flag|book.candidate_reconstruction_flag.shift(fill_value=False)).astype("boolean").where(book.index!=days[0])
            book["return_endpoint_has_nky_estimate"]=ref.return_endpoint_has_nky_estimate
            book["published_funded_contracts_issued_on_estimate"]=ref.funded_contracts_issued_on_estimate
            book["retry_contracts_issued_on_estimate"]=0
            if retry:
                for n in rq.itertuples():
                    ix=ref.nky_estimated.at[n.date] and (is_brc or n.name=="NKY")
                    if ix:book.loc[(book.index>=n.date)&(book.index<(n.payment if is_brc else n.maturity)),"retry_contracts_issued_on_estimate"]+=1
            traj.append(book.reset_index().assign(series=series,scenario=sc,fee=fee))
            for window,start,op in (("full",days[0],100.),("post_ramp",pd.Timestamp("2011-09-30"),book.nav.at[pd.Timestamp("2011-09-30")])):
                end=days[-1];ann=(book.nav.iat[-1]/op)**(365.25/(end-start).days)-1
                sub=book.loc[start:];stats.append(dict(series=series,scenario=sc,window=window,cagr=ann,terminal_nav=book.nav.iat[-1],
                    mean_cash_share=(sub.cash/sub.nav).mean(),bill_interest_total=sub.bill_interest.sum(),settlements=sub.settlements.sum(),issued_notional=sub.issued_notional.sum()))
        print("Reconciled",series,flush=True)
    allbooks=pd.concat(traj,ignore_index=True);allbooks.to_parquet(out/"daily_books.parquet",index=False)
    pd.concat(rolls).to_csv(analysis/"retry_funding.csv",index=False)
    stat=pd.DataFrame(stats);ctrl=stat.query("scenario=='main'").set_index(["series","window"]).cagr
    stat["change_bp"]=1e4*(stat.cagr-stat.set_index(["series","window"]).index.map(ctrl))
    stat.to_csv(analysis/"returns.csv",index=False)
    print(stat.query("scenario=='retry' and window=='full'")[["series","cagr","change_bp"]].to_string(index=False))
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

