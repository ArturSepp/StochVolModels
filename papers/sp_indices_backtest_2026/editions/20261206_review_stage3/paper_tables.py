"""Format the Stage 3 tables from the paired numerical receipts."""
import json
from pathlib import Path
import pandas as pd

def tables(a):
    macros={}
    def rows(key,values): macros[key]="\n"+"\n".join(" & ".join(map(str,row))+r"\\" for row in values)+"\n"
    cov=pd.read_csv(a/"calibration_coverage.csv").set_index("scenario")
    rows("Coverage",[[name,*[int(cov.at[sc,c]) for c in ("SPX","SX5E","NKY","all_three")]] for sc,name in
        (("one5","One expiry, five strikes"),("two5","Two expiries, five strikes"),("two6","Two expiries, six strikes"))])
    wing=pd.read_csv(a/"matched_heldout_all_regimes.csv").query("tenor==360 and strike==60").set_index(["asset","scenario"])
    rows("Wings",[[name,int(wing.at[(n,"one5"),"count"]),*[f"{wing.at[(n,s),'mean_signed_bp']/100:+.2f}" for s in ("one5","two5","two6")]]
        for n,name in (("SPX",r"S\&P 500"),("SX5E","EURO STOXX 50"),("NKY","Nikkei"))])
    vanilla=pd.read_csv(a/"independent_vanillas.csv")
    assert vanilla.passed.all();macros["Vanillas"]=len(vanilla)
    b=pd.read_csv(a/"replay_summary.csv").set_index(["scenario","series"])
    alpha=pd.read_csv(a/"annual_alpha.csv").query("holding_year==2026 and series=='medium_70'").set_index("scenario")
    cases=(("main","Published one-expiry case"),("two5_regional","Regional, five strikes"),("two6_regional","Regional, six strikes"),
           ("two5_all","Three assets, five strikes"),("two6_all","Three assets, six strikes"),("tail10",r"Volatility after day 180 $+10\%$"))
    rows("Return",[[name,f"{b.at[(s,'medium_70'),'mean_coupon_difference_bp']:+.1f}",f"{100*b.at[(s,'medium_70'),'cagr']:.2f}",
           f"{b.at[(s,'medium_70'),'cagr_difference_bp']:+.1f}",f"{100*alpha.at[s,'annual_alpha']:.2f}"] for s,name in cases])
    rows("Sleeves",[[name,*[f"{b.at[(s,k),'cagr_difference_bp']:+.1f}" for k in ("low_60","medium_70","high_80","maturity_70")]] for s,name in cases[1:]])
    wi=pd.read_csv(a/"matched_wing_effect.csv",header=[0,1],index_col=0).loc["medium_70"]
    macros.update(Matched=int(wi["tenor_bp","size"]),Tenor=f"{wi['tenor_bp','mean']:.1f}",Wing=f"{wi['incremental_wing_bp','mean']:.1f}",
        TailCoupon=f"{b.at[('tail10','medium_70'),'mean_coupon_difference_bp']:.1f}",TailReturn=f"{b.at[('tail10','medium_70'),'cagr_difference_bp']:.1f}",
        TailAlpha=f"{alpha.at['tail10','alpha_difference_bp']:.1f}")
    c=pd.read_csv(a/"correlation_pilot.csv").query("label=='medium_70'").set_index(["date","scenario"])
    def datefmt(d):return pd.Timestamp(d).strftime("%d %b %Y")
    def val(d,s,k,se,m,dec):
        return f"{m*c.at[(d,s),k]:+.{dec}f} ({m*c.at[(d,s),se]:.{dec}f})"
    rows("Corr",[[datefmt(d),*[val(d,s,k,se,m,dec) for k,se,m,dec in (("paired_coupon_bp","paired_coupon_se_bp",1,1),("paired_hit","paired_hit_se",100,2)) for s in ("corr20","corr60")]]
                for d in c.index.get_level_values(0).unique()])
    n=pd.read_csv(a/"invested_seed_noise.csv")
    rows("Noise",[[datefmt(v.date),f"{v.seed_difference_nav_bp:+.1f}",f"{v.seed481_se_nav_bp:.1f}",f"{v.independent_difference_se_nav_bp:.1f}"] for v in n.itertuples()])
    ch=json.loads((a/"numerical_checks.json").read_bytes())
    for key,col,digits in (("SmallSE","se_4096",1),("LargeSE","se_65536",1),("SmallTime","median_seconds_4096",2),("LargeTime","median_seconds_65536",2),
                ("Nested","nested_median_abs_bp",1),("Independent","independent_median_abs_bp",1)):
        macros[key]=f"{ch[col]:.{digits}f}"
    return "\n".join(r"\newcommand{\stage"+k+"}{"+str(v)+"}" for k,v in macros.items())+"\n"

def manuscript(base):
    t=base.read_text(encoding="utf-8")
    def change(a,b):
        nonlocal t
        assert t.count(a)==1,a
        t=t.replace(a,b)
    change(r"\input{stage2_rows}",r"\input{stage2_rows}"+"\n"+r"\input{stage3_tables}")
    key="\\clearpage\n\\section{Factor regression methodology}"
    change(key,"\\input{stage3_section}\n\n"+key)
    change("Exchange expiry and forward evidence, matched dealer quotes and uncertainty around the fitted alpha would strengthen an investment decision.",
        r"Fitting a second expiry for the US and European indices lowered the 70\% BRC's annual return to 7.16\% and its 2026 statistical alpha to 0.68\%. Including the Nikkei made the result depend on which dates passed the fit (Appendix~\ref{sec:brcmodelreturn}). Exchange expiry and forward evidence and matched dealer quotes would strengthen an investment decision.")
    return t

