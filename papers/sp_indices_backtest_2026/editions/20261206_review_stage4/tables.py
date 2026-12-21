"""Generate the Stage 4 tables and apply the edition's three manuscript changes."""
import pandas as pd

def render(ev):
    s=pd.read_csv(ev/"returns.csv").set_index(["series","scenario","window"])
    a=pd.read_csv(ev/"annual_alpha.csv").query("holding_year==2026 and scenario!='break_even_search'").set_index(["series","scenario"])
    root=pd.read_csv(ev/"break_even.csv").iloc[-1]
    assert abs(root.alpha)<1e-6
    z=pd.read_csv(ev/"dealer_price.csv").query("fee==.02")
    contract=pd.read_csv(ev/"retry_contracts.csv").query("series=='medium_70'")
    def pct(x):return f"{round(100*x,2) or 0.:.2f}"
    def ann(k,sc,window="full"):return pct(s.at[(k,sc,window),"cagr"])
    def alpha(k,sc):return pct(a.at[(k,sc),"alpha"])
    table={}
    table["dealerComparison"]=[[f"{r.corr_weight:.1f}",pct(r.model_coupon_pa),f"{r.model_minus_dealer_coupon_bp:+.1f}",f"{r.coupon_se_bp:.1f}",pct(r.implied_total_margin)] for r in z.itertuples()]
    table["marginBrcRows"]=[[label,ann("medium_70",sc),alpha("medium_70",sc)] for sc,label in
       (("zero_margin",r"0\%"),("margin_157",r"1.57\%"),("main",r"2.00\% (main case)"),("margin_32",r"3.20\%"),("margin_35",r"3.50\%"))]
    table["marginAccRows"]=[[name,ann("accumulator_medium",sc),alpha("accumulator_medium",sc),ann("decumulator_medium",sc),alpha("decumulator_medium",sc)]
        for name,sc in (("Gross strike, fee-free","zero_margin"),(r"2\% embedded in strike","main"),(r"2\% deducted from cash","upfront_cash"))]
    def day(d):return pd.Timestamp(d).strftime("%d %b %Y")
    table["retryDates"]=[[day(r.slot),day(r.issue),str(r.sessions),pct(r.coupon),pct(r.redemption),f"{r.excess_slot_return*100:+.2f}"] for r in contract.itertuples()]
    series=(("low_60",r"BRC 60\%"),("medium_70",r"BRC 70\%"),("high_80",r"BRC 80\%"),("maturity_70",r"BRC 70\%, maturity"),
       ("accumulator_medium","Accumulator 1.0x"),("decumulator_medium","Decumulator 1.0x"))
    table["retryReturns"]=[[label,*[ann(k,sc,win) for win in ("full","post_ramp") for sc in ("main","retry")]] for k,label in series]
    return "\n".join(r"\newcommand{\%s}{%%"%key+"\n"+"\n".join(" & ".join(fields)+r"\\" for fields in rows)+"\n}" for key,rows in table.items())+"\n"+r"\newcommand{\marginRoot}{"+pct(root.margin)+"}\n"

def manuscript(base):
    t=base.read_text(encoding="utf-8")
    def change(s,d):
        nonlocal t
        if t.count(s)!=1:raise ValueError(s)
        t=t.replace(s,d)
    change(r"\input{stage3_tables}",r"\input{stage3_tables}"+"\n"+r"\input{stage4_tables}")
    change(r"\input{stage3_section}",r"\input{stage3_section}"+"\n"+r"\input{stage4_section}")
    change("Exchange expiry and forward evidence and matched dealer quotes would strengthen an investment decision.",
        r"One dealer's maturity-only note priced within 16.3 coupon bp of the model. The public sample contained no matching continuous BRC. Retrying the three missed rolls raised that sleeve's annual return from 7.54\% to 7.74\% (Appendices~\ref{sec:dealerterms}--\ref{sec:retry}).")
    change("Matched dealer quotes would be needed to measure their joint effect.",r"Appendix~\ref{sec:dealerterms} compares one maturity-only dealer coupon and quantifies its joint sensitivity to margin and correlation.")
    return t

