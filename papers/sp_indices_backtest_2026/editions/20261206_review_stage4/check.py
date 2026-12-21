"""Independently check each retry against its slot, native calendar and the bill-only alternative."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
def run(p,out,edition):
    rep=p/"replication";v=rep/"validation_candidates";b=v/"20261203/embedded_fee_2pct/estimated_6m";e=v/"20261128/estimated_6m_replay/estimated_6m"
    get=lambda path,n:pd.read_parquet(path/(n+".parquet"))
    daily=get(out,"daily_books");days=pd.DatetimeIndex(sorted(daily.date.unique()))
    bil=pd.read_csv(v/"20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",parse_dates=True,index_col="date").BIL_TR.loc[days]
    ln=pd.read_csv(e/"smile_lineage.csv",parse_dates=["date"]).set_index("date")
    rr=pd.read_csv(out/"analysis/retry_funding.csv",parse_dates=["date"])
    src=get(b,"rolls").query("composition=='individual' and basis=='cash_backed'")
    B=get(out,"brc_issues");BP=get(out,"brc_payments");A=get(out,"accrual_issues")
    issues=get(b,"brc_issues");sources=get(b,"accrual_issues")
    output=[];audit=[]
    for family,q in (("brc",B),("accrual",A)):
        attempts=get(out,family+"_attempts")
        groups=["slot","series"] if family=="brc" else ["slot","name","side"]
        for key,part in attempts.groupby(groups):
            slot=key[0]
            np.testing.assert_array_equal(part.date.values,days[days>slot][:len(part)].values)
            assert 1<=len(part)<=5 and not part.accepted.iloc[:-1].any()
        for a in q.itertuples():
            session=days.get_loc(a.issue)-days.get_loc(a.slot)
            assert session<=5 and a.slot.month!=a.issue.month
            reasons=attempts[attempts.slot.eq(a.slot)]
            if family=="brc":
                reasons=reasons[reasons.series.eq(a.series)]
                s=issues[issues.label.eq(a.series)&issues.day.eq(str(a.slot.date()))].iloc[0];assert not s.issued
                assert a.fixing==pd.Timestamp(s.fixing) and a.payment==pd.Timestamp(s.payment)
                x=BP[BP.series.eq(a.series)&BP.issue.eq(a.issue)].iloc[0]
                payoff=x.payout;fund=rr[rr.series.eq(a.series)&rr.date.eq(a.issue)].iloc[0]
                opening=src[src.series.eq(a.series)&src.date.eq(a.slot)].opening_slot_capital.iat[0]
                # Later slot-years can have changed balances. For the three distinct month slots, the first retry is undisturbed.
                np.testing.assert_allclose(fund["size"],opening*bil.at[a.issue]/bil.at[a.slot],atol=1e-10)
                assert fund.slot==a.slot.month-1
                # Independent full BRC book change via replacement of a single slot payoff and all subsequent yearly growth.
                unit=payoff*bil.at[a.issue]/bil.at[a.slot]
                bill=bil.at[a.payment]/bil.at[a.slot]
                output.append(dict(series=a.series,slot=a.slot,issue=a.issue,sessions=session,fixing=a.fixing,payment=a.payment,coupon=a.coupon,
                    seed_se=a.coupon_se,redemption=x.redemption,slot_growth=unit,bill_only_growth=bill,excess_slot_return=unit-bill,
                    issue_quote_basis=ln.at[a.issue,"nky_input_basis"],failed_roll_quote_basis=ln.at[a.slot,"nky_input_basis"]))
            else:
                reasons=reasons[reasons.name.eq(a.name)&reasons.side.eq(a.side)]
                s=sources[sources.name.eq(a.name)&sources.side.eq(a.side)&sources.issue.eq(a.slot)].iloc[0];assert not s.issued and s.maturity==a.maturity
                for tier,l in (("low",.5),("medium",1.),("high",1.5)):
                    series=a.side+"_"+tier
                    funding=rr[rr.series.eq(series)&rr.date.eq(a.issue)].iloc[0]
                    opening=src[src.series.eq(series)&src.date.eq(a.slot)].opening_slot_capital.iat[0]
                    np.testing.assert_allclose(funding["size"],opening/3*l*bil.at[a.issue]/bil.at[a.slot],atol=1e-9)
                    assert funding.slot==a.slot.month-1 and funding.asset==["SPX","SX5E","NKY"].index(a.name)
                output.append(dict(series=a.side+"_"+a.name,slot=a.slot,issue=a.issue,sessions=session,fixing=a.last_fixing,payment=a.maturity,
                     first_fixing=a.first_fixing,first_payment=a.first_payment,strike=a.strike,issue_quote_basis=ln.at[a.issue,"nky_input_basis"],
                     failed_roll_quote_basis=ln.at[a.slot,"nky_input_basis"]))
            assert reasons.accepted.sum()==1 and reasons.loc[reasons.accepted,"date"].iat[0]==a.issue
    outp=pd.DataFrame(output);outp.to_csv(out/"analysis/retry_contracts.csv",index=False)
    for series in B.series.unique():
        base=daily.query("series==@series and scenario=='main'").set_index("date").loc[days]
        retry=daily.query("series==@series and scenario=='retry'").set_index("date").loc[days]
        qs=issues[issues.label.eq(series)].copy()
        pays=get(e,"brc_payments").query("label==@series").set_index("issue")
        terminal=0.
        # Independently compound each completed vintage payoff and remaining cash, and value the final open vintage.
        final=days[-1]
        mv=get(e,"brc_position_values").query("series==@series")
        last=mv[mv.date.eq(str(final.date()))].set_index("issue")
        for slot,grp in qs.groupby(pd.to_datetime(qs.day).dt.month):
            slot_value=100/12;last_cash_day=days[0]
            for q0 in grp.itertuples():
                scheduled=pd.Timestamp(q0.day)
                if q0.issued:
                    day=scheduled;mat=pd.Timestamp(q0.payment)
                    size=slot_value*bil[day]/bil[last_cash_day]
                    coupon=q0.fee_coupon
                    if mat<=final:
                        slot_value=size*(pays.at[q0.day,"observed_redemption"]+coupon);last_cash_day=mat
                    else:
                        row=last.loc[q0.day];frac=(final-day)/(mat-day)
                        slot_value=size*(row.unit_pv+frac*(coupon-q0.coupon));last_cash_day=final
                else:
                    candidate=outp[outp.series.eq(series)&outp.slot.eq(scheduled)].iloc[0]
                    day=candidate.issue;mat=candidate.payment
                    size=slot_value*bil[day]/bil[last_cash_day]
                    slot_value=size*(candidate.coupon+candidate.redemption);last_cash_day=mat
            terminal+=slot_value*bil[final]/bil[last_cash_day]
        np.testing.assert_allclose(terminal,retry.nav.iat[-1],atol=1e-8,rtol=0)
        audit.append(dict(series=series,terminal=terminal,ledger=retry.nav.iat[-1],error=terminal-retry.nav.iat[-1]))
    pd.DataFrame(audit).to_csv(out/"analysis/slot_check.csv",index=False)
    dealer=pd.read_csv(edition/"dealer_screen.csv");assert dealer.record.is_unique
    priced=pd.read_csv(out/"dealer_price.csv");assert set(priced["isin"])==set(dealer.loc[dealer.terms_screen.eq("maturity_match"),"record"])
    result=dict(public_products=len(dealer),maturity_comparators=int(dealer.terms_screen.eq("maturity_match").sum()),continuous_matches=0,
        excluded=int(dealer.terms_screen.ne("maturity_match").sum()),joint_closes=len(days),new_brc=len(B),new_accruals=len(A),
        new_accrual_payments=len(get(out,"accrual_payments")),new_brc_payments=len(BP),new_accrual_fixings=int(get(out,"accrual_events").event.eq("fixing").sum()),
        brc_max_bridge_bp=float(get(out,"brc_marks").bridge_bp.max()),accrual_max_refinement_bp=float(get(out,"accrual_marks").change_bp.max()),
        original_brc_funded=int(issues.issued.sum()),original_accrual_funded=int(sources.issued.sum()))
    assert result["brc_max_bridge_bp"]<=1 and result["accrual_max_refinement_bp"]<=.25
    (out/"analysis/checks.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(result)
if __name__=="__main__":run(*map(Path,sys.argv[1:]),edition=Path(__file__).resolve().parent)

