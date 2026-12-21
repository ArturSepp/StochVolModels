"""Re-fund the twelve BRC slots on every issuance, settlement and final reporting close."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

LABELS=("low_60","medium_70","high_80","maturity_70")
CASES=("main","two5_regional","two6_regional","two5_all","two6_all","tail10")

def run(p,out):
    base=p/"replication/validation_candidates"
    cashroot=base/"20261127/stage5/paired_exhibits"
    sys.path.insert(0,str(cashroot/"code"))
    import cash_books as cb
    e=base/"20261128/estimated_6m_replay/estimated_6m"
    b=base/"20261203/embedded_fee_2pct/estimated_6m"
    q=pd.read_parquet(b/"brc_issues.parquet")
    v=pd.read_parquet(e/"brc_position_values.parquet")
    pay=pd.read_parquet(e/"brc_payments.parquet")
    src=pd.read_parquet(b/"daily.parquet").query("composition=='individual' and basis=='cash_backed'")
    jobs=json.loads((out/"jobs.json").read_bytes())
    days=pd.DatetimeIndex([j["day"] for j in jobs])
    regime={j["day"]:j["regime"] for j in jobs}
    rates=pd.read_csv(cashroot/"inputs/bil_total_return.csv",index_col="date",parse_dates=True).BIL_TR.loc[days].pct_change().fillna(0.)
    assert set(pd.to_datetime(pay.day)).issubset(days)
    v=v[v.date.astype(str).isin(regime)].copy()
    lookup={}
    for j in jobs:
        day=j["day"]
        for folder in ("marks","allname"):
            batch=json.loads((out/folder/(day+".json")).read_bytes())
            for r in batch["rows"]:
                sc=r["scenario"]
                if (sc.endswith("_all"))!=(folder=="allname") or sc=="seed482_marks":continue
                lookup[sc,day,r["issue"],r["label"]]=r
    books=[]; quotes=[]; flags=[]; summaries=[]
    for label in LABELS:
        issues=q[q.label.eq(label)].copy().assign(asset=0)
        ref=src[src.series.eq(label)].set_index("date").loc[days]
        positions=v[v.series.eq(label)]
        transfers=pay[pay.label.eq(label)]
        for sc in CASES:
            qi=issues.copy()
            coupons={}; initial={}
            for row in qi.itertuples():
                d=str(row.day);r=lookup.get((sc,d,d,label))
                ok=r is not None and r["status"]=="ok" and row.issued
                init=r["redemption"] if ok else row.initial_redemption
                coupon=(.98-init)/row.discount if ok else row.fee_coupon
                if sc=="main": 
                    if ok: np.testing.assert_allclose(coupon,row.fee_coupon,rtol=0,atol=2e-10)
                    init,coupon=row.initial_redemption,row.fee_coupon
                coupons[d]=coupon;initial[d]=init
                quotes.append(dict(series=label,scenario=sc,date=d,quote_basis=regime[d],funded=row.issued,
                        applied=bool(ok),coupon=coupon,main_coupon=row.fee_coupon,delta_coupon_bp=1e4*(coupon-row.fee_coupon),
                        paired_se_bp=r["paired_coupon_se_bp"] if ok else np.nan))
            qi["date"]=pd.to_datetime(qi.day);qi["contract"]=qi.day;qi["eligible"]=qi.issued
            pe=transfers.rename(columns={"issue":"contract"}).copy()
            pe["date"]=pd.to_datetime(pe.day);pe["payout"]=pe.observed_redemption+pe.contract.map(coupons)
            iq=qi.set_index("day").to_dict("index")
            marks=[]
            for row in positions.itertuples():
                day=str(row.date)[:10]; issue=str(row.issue)[:10];a=iq[issue]
                t=(pd.Timestamp(day)-pd.Timestamp(issue))/(pd.Timestamp(a["payment"])-pd.Timestamp(issue))
                r=lookup.get((sc,day,issue,label))
                ok=r is not None and r["status"]=="ok" and not row.unit_reconstructed
                red=r["redemption"] if ok and sc!="main" else row.unit_redemption
                pv=(row.unit_pv+t*(coupons[issue]-a["coupon"])+red-row.unit_redemption
                         -(1-t)*(initial[issue]-a["initial_redemption"]))
                marks.append((pd.Timestamp(day),issue,pv,row.unit_reconstructed))
                flags.append((label,sc,day,issue,regime[issue],regime[day],bool(row.unit_reconstructed),bool(ok),
                              r["status"] if r else "no_candidate"))
            mv=pd.DataFrame(marks,columns=["date","contract","unit_pv","unit_reconstructed"])
            result,_=cb.replay(days,rates,cb.events_by_day(qi),cb.events_by_day(pe),mv,None)
            err=(result.nav-ref.nav).abs().max()
            if sc=="main":
                np.testing.assert_allclose(result.nav,ref.nav,rtol=0,atol=1e-8)
                np.testing.assert_array_equal(result.nav_reconstructed,ref.nav_reconstructed)
            result=result.rename(columns={"daily_return":"interval_return","return_uses_recovery":"monthly_endpoints_use_recovery"})
            result["published_daily_return_uses_recovery"]=ref.return_uses_recovery
            result["valuation_quote_basis"]=[regime[str(d.date())] for d in days]
            books.append(result.reset_index().assign(series=label,scenario=sc))
            years=(days[-1]-days[0]).days/365.25
            ann=(result.nav.iloc[-1]/result.nav.iloc[0])**(1/years)-1
            summaries.append(dict(series=label,scenario=sc,cagr=ann,terminal_nav=result.nav.iloc[-1],
                                max_abs_nav_change=err,original_reconstructed_closes=int(result.nav_reconstructed.sum())))
    dest=out/"analysis";dest.mkdir(exist_ok=True)
    pd.concat(books).to_csv(dest/"monthly_books.csv",index=False)
    pd.DataFrame(flags,columns=["series","scenario","date","issue","issue_quote_basis","valuation_quote_basis","original_unit_reconstructed","candidate_mark_available","candidate_status"]).to_csv(dest/"mark_decisions.csv",index=False)
    quotes=pd.DataFrame(quotes);quotes.to_csv(dest/"issue_decisions.csv",index=False)
    s=pd.DataFrame(summaries)
    s["cagr_difference_bp"]=1e4*(s.cagr-s.series.map(s[s.scenario.eq("main")].set_index("series").cagr))
    means=quotes[quotes.funded].groupby(["series","scenario"]).delta_coupon_bp.mean().rename("mean_coupon_difference_bp")
    s=s.join(means,on=["series","scenario"]);s.to_csv(dest/"replay_summary.csv",index=False)
    print(s[s.series.eq("medium_70")].to_string(index=False))
if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

