"""Typeset the Stage 5 calculated exhibits from the release evidence."""
import csv
from pathlib import Path
def rows(ev,n):
    with (ev/(n+".csv")).open(encoding="utf-8",newline="") as fp:return list(csv.DictReader(fp))
def pct(x,d=2):return num(100*float(x),d)
def num(v,d=2):
    x=float(v)
    if abs(x)<.5*10**(-d):x=0.
    return f"{x:.{d}f}"
def ci(r,k1,k2,scale=100,d=2):
    return "["+num(scale*float(r[k1]),d)+", "+num(scale*float(r[k2]),d)+"]"
def select(data,**criteria):
    matches=[r for r in data if all(str(r[k])==str(v) for k,v in criteria.items())]
    if len(matches)!=1:raise ValueError((criteria,len(matches)))
    return matches[0]
def render(ev):
    latest=rows(ev,"latest");port=rows(ev,"matched");stress=rows(ev,"client_stress")
    result=[]
    def table(key,data):
        result.append("\\newcommand{\\"+key+"}{%\n"+"\n".join(" & ".join(r)+r" \\" for r in data)+"\n}\n")
    alpha=[];held=[];client=[]
    labels={"medium_70":"70\\% BRC","accumulator_medium":"Accumulator","decumulator_medium":"Standalone decumulator","covered_medium":"Financed covered"}
    for k,label in labels.items():
        sc="covered" if k.startswith("covered") else "main"
        r=select(latest,series=k,scenario=sc,span=120)
        alpha.append([label,num(r["Equity"],3),pct(r["r2"],1),pct(r["alpha"]),ci(r,"low","high"),ci(r,"boot_low","boot_high")])
        held.append([label,pct(r["realized"]),pct(r["explained"]),pct(r["monthly_rmse"]),pct(r["oos_r2_zero"],1)])
        parts=[]
        for wnd in ("selloff","rally"):
            s=select(stress,series=k,scenario=sc,window=wnd)
            parts.extend([num(s["client_pp"]),pct(s["drawdown"])])
        client.append([label,*parts])
    table("stageFiveAlphaRows",alpha);table("stageFiveHoldRows",held);table("stageFiveClientRows",client)
    r=select(latest,series="medium_70",scenario="main",span=120)
    result.append(r"\newcommand{\stageFiveLagText}{"+", ".join(pct(r[k]) for k in ("se_lag0","se_lag3","se"))+" and "+pct(r["se_lag12"])+"}\n")
    cases=[]
    for sc,label in [("main","Estimated 6m, 2\\%"),("baseline","Frozen Nikkei"),("substitution_90d","90-day Nikkei"),("retry","Five-session retry"),("two5_regional","Regional, 2 expiries / 5 nodes"),("two6_regional","Regional, 2 expiries / 6 nodes"),("zero_margin","Zero issue margin"),("margin_32","3.20\\% BRC margin"),("margin_35","3.50\\% BRC margin")]:
        r=select(latest,series="medium_70",scenario=sc,span=120)
        m=select(port,scenario=sc,point="policy_vol",admission="1.0",universe="original")
        cases.append([label,num(r["Equity"],3),pct(r["r2"],1),pct(r["alpha"]),ci(r,"low","high"),num(m["gain_bp"],1)])
    table("stageFiveCaseRows",cases)
    budgets=[]
    for pt,name in [("policy_vol","8.93\\% vol"),("S3_TE","1.50\\% TE")]:
        for adm in ("0.0","0.5","1.0"):
            r=select(port,scenario="main",point=pt,admission=adm,universe="original")
            budgets.append([name,pct(adm,0)+r"\%",pct(r["sp_weight"]),num(r["gain_bp"],1),ci(r,"gain_low_bp","gain_high_bp",1,1),num(1e4*float(r["selloff_delta"]),0),num(1e4*float(r["rally_delta"]),0)])
    table("stageFiveBudgetRows",budgets)
    low=[]
    for u,label in [("no_sp","Conventional only"),("original","Standalone eligible"),("exclude_dec","Standalone excluded"),("covered","Financed covered eligible")]:
        r=select(port,scenario="main",point="vol_7pct",admission="0.0",universe=u)
        low.append([label,pct(r["sp_weight"]),num(r["gain_bp"],1),pct(r["selloff"]),pct(r["rally"])])
    table("stageFiveLowRiskRows",low)
    return "\n".join(result)

def manuscript(source):
    s=source.read_text(encoding="utf-8")
    def replace(a,b):
        nonlocal s
        if s.count(a)!=1:raise ValueError(a)
        s=s.replace(a,b)
    replace(r"\input{stage4_tables}",r"\input{stage4_tables}"+"\n"+r"\input{stage5_tables}")
    replace("The paper follows the same estimated six-month Nikkei series",r"The BRC's estimated annual alpha is 1.16\%, with a 95\% interval from $-1.41\%$ to $+3.72\%$. With zero alpha the optimizer retains the conventional portfolio at both budgets. The paper follows the same estimated six-month Nikkei series")
    replace(r"from 7.22\% to 7.33\%",r"from 7.22\% to 7.32\%")
    replace("and the gain to about 1 bp.",r"and the gain to about 1 bp. When we refit betas and alpha, the 95\% ranges for the gain at these weights are $-14$ to $+53$ bp at policy volatility and $-14$ to $+27$ bp at the TE limit. With zero alpha the optimizer selects no SP at either budget (Appendix~\ref{sec:frontierdecision}).")
    replace(r"\input{matf_regressions}",r"\input{stage5_client}"+"\n\\clearpage\n"+r"\input{matf_regressions}")
    replace(r"\section{Classic USD Moderate frontier sensitivities}",r"\input{stage5_factor}"+"\n\\clearpage\n"+r"\section{Classic USD Moderate frontier sensitivities}")
    replace(r"\phantomsection\addcontentsline{toc}{section}{References}",r"\input{stage5_allocation}"+"\n\\clearpage\n"+r"\phantomsection\addcontentsline{toc}{section}{References}")
    return s

