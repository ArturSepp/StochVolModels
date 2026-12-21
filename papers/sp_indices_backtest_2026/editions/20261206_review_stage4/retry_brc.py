"""Price the next five eligible joint closes for any unfilled BRC slot, then mark its new vintage."""
import sys,sqlite3,json
from pathlib import Path
import pandas as pd
import numpy as np

def run(p,out):
    out.mkdir(exist_ok=True,parents=True)
    rep=p/"replication"; v=rep/"validation_candidates";e=v/"20261128/estimated_6m_replay/estimated_6m"
    sys.path[:0]=[str(rep),str(p/"editions/20261206_review_stage3")]
    from svm_brc_inputs import NAMES,TIERS,load_market,read_panel,local_touch_history,touch_at,forward_curve
    from svm_brc_fits import surfaces
    from svm_brc_settlements import observed_redemption
    from stochvolmodels.models.basket import CorrelatedLocalVolModel
    from paths import resolve
    from svm_brc_fits import fit_one
    def repaired_fit(row,n):
        strikes=np.array([80,90,100,110,120])
        iv=row[[f"{n}_180_{k}" for k in strikes]].to_numpy(dtype=float)/100.
        for target in (np.interp(strikes,[80,100,120],iv[[0,2,4]]),np.full(5,iv[2]),np.interp(strikes,[80,120],iv[[0,4]]),np.full(5,iv[[0,4]].mean())):
            try:fit=fit_one(row[n],row[f"{n}_180_F"],target)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):continue
            if fit["status"]=="ok":return fit
        raise ValueError(f"No certified recovery on {row.name} for {n}")
    m=load_market(e/"market_cache");lo=read_panel(rep/".market_cache/local_closes_lows.csv")
    s=json.loads((e/"fit_manifest.json").read_bytes())
    with sqlite3.connect((e/"checkpoints/replay.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        fits={pd.Timestamp(d):json.loads(x) for d,x in db.execute("select day,data from fits where key=?",(s["fit_key"],))}
        def contractual_grid(d):
            rows=json.loads(db.execute("select data from marks where key=? and day=?",(s["price_key"],str(d.date()))).fetchone()[0])["rows"]
            return sorted({(pd.Timestamp(r["fixing"])-d).days/365 for r in rows if pd.Timestamp(r["fixing"])>d and r["touch"]!="unresolved"})
        q=pd.read_parquet(v/"20261203/embedded_fee_2pct/estimated_6m/brc_issues.parquet")
        risk=np.load(next((e/"checkpoints").glob("weekly_risk*.npz")))
        def price(day,issue,fix,pay,labels,allow_repair):
            snap=m.panel.loc[day];ff=fits[day].copy();bad=[n for n in NAMES if ff[n]["status"]!="ok"]
            if bad and not allow_repair:return {},",".join(n+" "+ff[n]["status"] for n in bad)
            for n in bad:ff[n]=repaired_fit(snap,n)
            times=sorted(set(contractual_grid(day)+[(fix-day).days/365]))
            curve,fwds=forward_curve(snap,round(max(times)*365))
            i=np.searchsorted(risk["days"],np.datetime64(day),side="right")-1
            assert i>=0 and pd.Timestamp(risk["days"][i])<=day
            model=CorrelatedLocalVolModel(asof=str(day.date()),asset_ids=NAMES,currencies=("USD","EUR","JPY"),settlement_currency="USD",surfaces=surfaces(ff),
                  curve_times=curve,forward_levels=fwds,correlation=risk["correlation"][i],fx_vols=risk["fx_vol"][i],equity_fx_correlations=risk["equity_fx"][i])
            original=m.raw.loc[issue,list(NAMES)].to_numpy()
            req=[dict(original=original,label=l,time=(fix-day).days/365,barrier=TIERS[l][0],touch=t) for l,t in labels.items()]
            assert all(r["touch"]!="unresolved" for r in req)
            df=np.exp(-snap.rate*(pay-day).days/365)
            g,_,upper=resolve(model,times,req,4096,481)
            if allow_repair and np.any(upper>1):
                g,_,upper=resolve(model,times,req,65536,481)
                assert np.all(upper<=1)
                bad=bad+["bridge_refinement"]
            return {l:(df*(1-g[:,j,0].mean()),df,upper[j],g[:,j,0].std(ddof=1)/np.sqrt(len(g))) for j,l in enumerate(labels)},",".join(bad)
        attempts=[];terms=[];marks=[];payments=[]
        control=q.query("issued").iloc[0];d=pd.Timestamp(control.day)
        z,_=price(d,d,pd.Timestamp(control.fixing),pd.Timestamp(control.payment),{control.label:"clear"},False)
        np.testing.assert_allclose(z[control.label][0],control.initial_redemption,rtol=0,atol=3e-12)
        for slot,qq in q[~q.issued].groupby("day"):
            slot=pd.Timestamp(slot);fix=pd.Timestamp(qq.fixing.iat[0]);pay=pd.Timestamp(qq.payment.iat[0])
            accepted={}; dates=m.panel.index[m.panel.index>slot][:5]
            for k,day in enumerate(dates,1):
                waiting=[l for l in qq.label if l not in accepted]
                if not waiting:break
                res,reason=price(day,day,fix,pay,dict.fromkeys(waiting,"clear"),False)
                for l in waiting:
                    ok=l in res and res[l][2]<=1
                    attempts.append(dict(slot=slot,attempt=k,date=day,series=l,accepted=ok,reason="ok" if ok else reason or "bridge"))
                    if ok:accepted[l]=(day,res[l])
            for issue in sorted({a[0] for a in accepted.values()}):
                elig=[l for l in accepted if accepted[l][0]==issue];spot=m.raw.loc[issue,list(NAMES)].to_numpy()
                ev={l:local_touch_history(issue,fix,spot,lo,m.local,TIERS[l][0]) if TIERS[l][1] else (None,None) for l in elig}
                for l in elig:
                    red,df,width,se=accepted[l][1]
                    coupon=(.98-red)/df
                    terms.append(dict(slot=slot,issue=issue,series=l,fixing=fix,payment=pay,initial_redemption=red,discount=df,coupon=coupon,coupon_se=se,bridge_bp=width))
                    payoff=observed_redemption(issue,fix,l,m,lo)
                    final=m.raw.loc[fix,list(NAMES)].to_numpy();worst=min(final/spot)
                    independent=worst if worst<1 and (worst<=TIERS[l][0] or touch_at(fix,*ev[l]).value=="hit") else 1.
                    assert np.isclose(payoff,independent) and np.isfinite(payoff)
                    payments.append(dict(series=l,issue=issue,date=pay,redemption=payoff,payout=payoff+coupon))
                for day in m.panel.index[(m.panel.index>=issue)&(m.panel.index<pay)]:
                    labels={l:touch_at(day,*ev[l]).value for l in elig}
                    res,repair=price(day,issue,fix,pay,labels,True) if day!=issue else ({l:accepted[l][1] for l in elig},"")
                    for l in elig:
                        red0,df,*_=accepted[l][1];coupon=(.98-red0)/df;t=(day-issue)/(pay-issue)
                        red=res[l][0]
                        marks.append(dict(series=l,date=day,issue=issue,unit_pv=red+t*coupon+(1-t)*(1-red0),
                               unit_reconstructed=bool(repair),repair=repair,redemption=red,touch=labels[l],bridge_bp=res[l][2]))
                print("Repriced",slot.date(),issue.date(),flush=True)
    for n,rows in (("attempts",attempts),("issues",terms),("marks",marks),("payments",payments)):
        pd.DataFrame(rows).to_parquet(out/("brc_"+n+".parquet"),index=False)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

