"""Bounded Stage 2 evidence. Prices and volatility differences in this file are private diagnostics."""
import argparse
from collections import defaultdict
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

STRIKES=(80,90,100,110,120)
FIXED=("6MTH_IMPVOL_80%MNY_DF","6MTH_IMPVOL_90.0%MNY_DF","6MTH_IMPVOL_100.0%MNY_DF",
       "6MTH_IMPVOL_110.0%MNY_DF","6MTH_IMPVOL_120%MNY_DF")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def load_script(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def black_iv(price,forward,strike,discount,days,call):
    if not (0<price and 0<discount and 0<forward and days>0):
        return np.nan
    direction=1 if call else -1
    def difference(iv):
        std=iv*np.sqrt(days/365)
        x=np.log(forward/strike)/std+std/2
        return direction*discount*(forward*ndtr(direction*x)-strike*ndtr(direction*(x-std)))-price
    if difference(1e-6)>=0 or difference(5)<=0:
        return np.nan
    return brentq(difference,1e-6,5)*100

def records(payload):
    for item in payload["responses"]:
        data=item.get("securityData",[])
        yield from data if isinstance(data,list) else [data]

def daily(payload,day):
    return {s["security"]:v for s in records(payload) for v in s.get("fieldData",[]) if v["date"]==day}

def metadata(payload):
    return {s["security"]:s.get("fieldData",{}) for s in records(payload)}

def check_shape(ivs,forward,spot,total_days):
    if not np.isfinite(ivs).all() or not np.isfinite(forward) or forward<=0:
        return None
    k=spot*np.array(STRIKES)/100
    s=np.asarray(ivs)*np.sqrt(total_days/365)/100
    x=np.log(forward/k)/s+s/2
    calls=forward*ndtr(x)-k*ndtr(x-s)
    delta=np.diff(calls)/np.diff(k)
    return bool((delta<=1e-10).all() and (delta>=-1-1e-10).all() and (np.diff(delta)>=-1e-10).all())

def collect(project, bundle, out):
    out.mkdir(exist_ok=False,parents=True)
    rep=project/"replication"
    source=rep/"validation_candidates/20261127/stage1"
    july=source/"qualified_replay_20261127183018Z"
    old=source/"bounded_20261127/derived"
    nov=rep/"validation_candidates/20261128"
    current=nov/"estimated_6m_replay/estimated_6m"
    charged=rep/"validation_candidates/20261203/embedded_fee_2pct/estimated_6m"
    pilot=load_script(nov/"previous_smile_pilot/pilot.py")
    iv,x,good,_=pilot.load_inputs(project)
    good_days=iv.index[good]
    market=pd.read_csv(rep/".market_cache/market.csv",index_col="date")
    jpx=pd.read_csv(old/"jpx_expiry_checks.csv").query("horizon=='180d'").set_index(["date","strike_pct"])
    coverage=pd.read_csv(july/"jpx_close_coverage.csv",dtype={"expiry":str})
    lineage=pd.read_csv(current/"smile_lineage.csv").set_index("date")
    locked=pd.read_parquet(charged/"daily.parquet").query("basis=='cash_backed' and composition=='individual'").copy()
    locked["date"]=locked.date.dt.strftime("%Y-%m-%d")
    assert len(locked)==10*len(lineage) and not locked.qualified_nky_date.any()
    for _,s in locked.groupby("series"):
        s=s.sort_values("date")
        for col,ep in (("nky_estimated","return_endpoint_has_nky_estimate"),("nav_reconstructed","return_uses_recovery")):
            check=s[col] | s[col].shift(fill_value=False)
            assert (check.iloc[1:]==s[ep].iloc[1:]).all()
    funded=pd.read_parquet(charged/"rolls.parquet").query("basis=='cash_backed' and composition=='individual' and issued_size>0").copy()
    funded["date"]=funded.date.dt.strftime("%Y-%m-%d")
    positions=pd.read_parquet(current/"brc_position_values.parquet",columns=["date","series","issue","fixing"])
    positions=positions.assign(date=positions.date.astype(str),contract=positions.issue.astype(str))
    b=positions.merge(funded[["series","contract"]],on=["series","contract"],validate="many_to_one")
    acc=pd.read_parquet(charged/"accrual_marks.parquet",columns=["date","trade_id","live"])
    acc=acc[acc.live & acc.trade_id.str.contains("_NKY_")].copy()
    acc=acc.rename(columns={"trade_id":"contract"}).merge(funded[["series","contract"]],on="contract",validate="many_to_many")
    marks=pd.concat([b[["date","series","contract"]],acc[["date","series","contract"]]]).copy()
    marks["date"]=pd.to_datetime(marks.date).dt.strftime("%Y-%m-%d")
    assert not marks.duplicated(["date","series","contract"]).any()
    funded=funded[~funded.contract.str.contains("_") | funded.contract.str.contains("_NKY_")]
    groups=[]
    for series,data in locked.groupby("series"):
        for regime,days in data.groupby("nky_input_basis"):
            trade=funded[(funded.series==series)&funded.date.isin(days.date)]
            mark=marks[(marks.series==series)&marks.date.isin(days.date)]
            groups.append(dict(series=series,regime=regime,closes=len(days),funded_issues=len(trade),
                    distinct_marked_vintages=mark.contract.nunique(),vintage_closes=len(mark),
                    reconstructed_closes=int(days.nav_reconstructed.sum()),
                    recovery_returns=int(days.return_uses_recovery.sum()),
                    estimate_endpoint_returns=int(days.return_endpoint_has_nky_estimate.sum())))
    regimes=pd.DataFrame(groups)
    regimes.to_csv(out/"regimes.csv",index=False)
    dates=[]
    nodes=[]
    expiry_rows=[]
    with ZipFile(bundle) as raw:
        files=raw.namelist()
        def get(name):
            return json.loads(raw.read(name+".json"))
        for day in sorted(n[:10] for n in files if n.endswith("_fixed.json")):
            date_obj=pd.Timestamp(day)
            spot=float(market.at[day,"NKY"])
            fixed=daily(get(day+"_fixed"),day).get("NKY Index",{})
            assert abs(fixed["PX_LAST"]-spot)<.011
            direct=metadata(get(day+"_bval")).get("NKY Index",{})
            forward=daily(get(day+"_forward"),day).get("NKY Index",{}).get("IVOL_IMPLIED_FORWARD")
            if direct.get("IMPLIED_VOLATILITY_SURFACE_EOD") or direct.get("END_OF_DAY_IMPLIED_FORWARD_PRICE") or forward:
                raise ValueError("New dated surface or forward requires reconciliation before release: "+day)
            chain=metadata(get(day+"_OPT_CHAIN"))["NKY Index"]["OPT_CHAIN"]
            fmap=metadata(get(day+"_futmeta"))
            futures=daily(get(day+"_futures"),day)
            specs={}
            quotes={}
            for name in files:
                if name.startswith(day+"_spec"):
                    specs.update(metadata(json.loads(raw.read(name))))
                if name.startswith(day+"_quotes"):
                    quotes.update(daily(json.loads(raw.read(name)),day))
            prices=[]
            for security,v in quotes.items():
                f=specs.get(security,{})
                if (f.get("EXCH_CODE"),f.get("CRNCY"),f.get("OPT_UNDL_TICKER"),f.get("OPT_EXER_TYP"))!=("OSE","JPY","NKY","European"):
                    continue
                prices.append(dict(exp=f["OPT_EXPIRE_DT"],strike=f["OPT_STRIKE_PX"],side=f["OPT_PUT_CALL"],**v))
            q=pd.DataFrame(prices).reindex(columns=["exp","strike","side","PX_SETTLE","PX_LAST","PX_OFFICIAL_CLOSE","PX_BID","PX_ASK","VOLUME"])
            q["twosided"]=(q.PX_BID>0)&(q.PX_ASK>=q.PX_BID)
            q["official"]=q.PX_OFFICIAL_CLOSE>0
            recent=day in jpx.index.get_level_values(0)
            z=jpx.loc[day] if recent else None
            expiry=sorted(n.split("_tick_")[1][:10] for n in files if n.startswith(day+"_tick_") and n.endswith("_Call.json"))
            assert len(expiry)==2 and expiry[0]<=str((date_obj+pd.Timedelta(days=180)).date())<expiry[1]
            if recent:
                assert expiry==list(z.iloc[0][["expiry_low","expiry_high"]])
            tick_close="15:45" if recent else ("15:10" if day.startswith("2010") else "15:15")
            days=np.array([(pd.Timestamp(e)-date_obj).days+(9-int(tick_close[:2])-int(tick_close[3:])/60)/24 for e in expiry])
            w=(180-days[0])/(days[1]-days[0])
            assert 0<=w<=1
            exchange_forwards=[]
            variances=[]
            summary=[]
            for e,t in zip(expiry,days):
                g=q[q.exp==e].copy()
                pairs=g.pivot(index="strike",columns="side",values="PX_SETTLE").dropna()
                near=pairs.loc[np.abs(np.log(pairs.index/spot))<=.10]
                pairs=near[(near.Call>0)&(near.Put>0)]
                disc=fwd=np.nan
                if len(pairs)>=3:
                    slope,inter=np.polyfit(pairs.index,pairs.Call-pairs.Put,1)
                    if slope<0:
                        disc,fwd=-slope,-inter/slope
                exact=[(s,v) for s,v in futures.items() if fmap.get(s,{}).get("EXCH_CODE")=="OSE"
                       and fmap[s].get("CRNCY")=="JPY" and "NIKKEI 225" in fmap[s].get("SECURITY_NAME","")
                       and fmap[s].get("FUTURES_VALUATION_DATE")==e and v.get("PX_SETTLE",0)>0]
                eligible=[(s,v) for s,v in exact if v.get("VOLUME",0)>0]
                ticks={}
                for cp in ("Call","Put"):
                    content=get(day+"_tick_"+e+"_"+cp)
                    ticks[cp]=[row for msg in content["responses"] for row in msg.get("tickData",{}).get("tickData",[])]
                paired_events=all(any(row["type"] in ("BID","ASK") and row.get("size",0)>0 for row in side) for side in ticks.values())
                daily_nodes=[]
                fitted=[]
                for k in STRIKES:
                    side="Put" if k<100 else "Call"
                    leg=g[g.side==side].sort_values("strike")
                    target=spot*k/100
                    both=leg[leg.twosided].strike
                    daily_nodes.append(bool(len(both) and both.min()<=target<=both.max()))
                    indexed=leg.assign(iv=[black_iv(v,fwd,kk,disc,t,side=="Call") for v,kk in zip(leg.PX_SETTLE,leg.strike)]).dropna(subset=["iv"])
                    value=np.nan
                    if len(indexed) and indexed.strike.min()<=target<=indexed.strike.max():
                        value=np.interp(np.log(target),np.log(indexed.strike),indexed.iv**2)
                    fitted.append(value)
                exchange_forwards.append(fwd)
                variances.append(fitted)
                row=dict(day=day,expiry=e,years=t/365,venue_close_jst=tick_close,sq_time_proxy_jst="09:00",
                         discount_from_settlements=disc,forward_from_settlements=fwd,settled_parity_pairs=len(pairs),
                         exact_future_settlements="|".join(s for s,_ in exact),
                         exact_future_with_volume="|".join(s for s,_ in eligible),
                         primary_future_settlement=eligible[0][1]["PX_SETTLE"] if eligible else np.nan,
                         two_sided_daily_nodes=sum(daily_nodes),official_option_closes=int(g.official.sum()),
                         last_equals_settlement=int(((g.PX_LAST==g.PX_SETTLE)&g.PX_LAST.notna()).sum()),
                         last_and_settlement=int((g.PX_LAST.notna()&g.PX_SETTLE.notna()).sum()),
                         call_tick_events=len(ticks["Call"]),put_tick_events=len(ticks["Put"]),both_legs_have_updates=paired_events)
                expiry_rows.append(row)
                summary.append(row)
            # Necessary coverage screen only. Complete coverage must enter a separate synchronized
            # spread/shape/rights review before any date is promoted by the source policy.
            if all((r["exact_future_with_volume"] or r["both_legs_have_updates"]) and r["two_sided_daily_nodes"]==5 for r in summary):
                raise ValueError("Complete preliminary coverage; run full same-time strike validation for "+day)
            total=(1-w)*days[0]*np.array(variances[0])+w*days[1]*np.array(variances[1])
            bs=np.sqrt(total/180)
            anchors=good_days[good_days<date_obj]
            last=anchors[-1] if len(anchors) else None
            model=None
            if len(anchors.intersection(x.dropna().index))>=pilot.MODEL_MIN and x.loc[date_obj].notna().all():
                model=pilot.estimate(x,iv,anchors,pd.DatetimeIndex([date_obj])).iloc[0]
            stage=lineage.loc[day]
            status="historical listing unresolved" if day=="2010-10-29" else "incomplete independent market evidence"
            for i,k in enumerate(STRIKES):
                observed=z.at[k,"jpx_settlement_iv_pct"] if recent else np.nan
                bbg=bs[i]
                reference=observed if recent else bbg
                if day=="2010-10-29":
                    reference=np.nan  # Dated listing and named-contract histories disagree.
                values=dict(archived=market.at[day,f"NKY_180_{k}"],substitution=market.at[day,f"NKY_90_{k}"],
                            carry=iv.at[last,k] if last is not None else np.nan,ridge=model[k] if model is not None else np.nan)
                nodes.append(dict(day=day,strike_pct=k,regime=stage.nky_input_basis,quality=status,
                                  expiry_low=expiry[0],expiry_high=expiry[1],bbg_upper_weight=w,
                                  jpx_upper_weight=z.at[k,"weight_high"] if recent else np.nan,
                                  bbg_discount_low=summary[0]["discount_from_settlements"],bbg_discount_high=summary[1]["discount_from_settlements"],
                                  bbg_fwd_low=exchange_forwards[0],bbg_fwd_high=exchange_forwards[1],
                                  bbg_fixed=fixed.get(FIXED[i]),bbg_settlement_iv=bbg,jpx_settlement_iv=observed,
                                  comparator="JPX settlement IV" if recent else "Bloomberg OSE settlement-implied IV",
                                  selected_estimate=stage[f"iv_{k}_pct"],prior_anchor=last.date() if last is not None else None,
                                  anchor_days=(date_obj-last).days if last is not None else None,**values,
                                  **{key+"_minus_diagnostic":v-reference for key,v in values.items()}))
            stat=dict(day=day,regime=stage.nky_input_basis,fixed_fields=sum(f in fixed for f in FIXED),chain_ids=len(chain),
                      expiry_low=expiry[0],expiry_high=expiry[1],five_nodes_two_sided_both=all(r["two_sided_daily_nodes"]==5 for r in summary),
                      both_expiries_with_near_tick_updates=all(r["both_legs_have_updates"] for r in summary),
                      jpx_diagnostic_nodes=int(z.jpx_settlement_iv_pct.notna().sum()) if recent else 0,
                      bloomberg_diagnostic_nodes=int(np.isfinite(bs).sum()),
                      bbg_shape_ok=check_shape(bs,np.prod(np.power(exchange_forwards,[1-w,w])),spot,180),
                      calendar_ok=bool(np.all(days[0]*np.array(variances[0])<=days[1]*np.array(variances[1]))) if np.isfinite(bs).all() else None,
                      qualified=False,reason=status)
            dates.append(stat)
    frames={"dates":pd.DataFrame(dates),"nodes":pd.DataFrame(nodes),"expiry_evidence":pd.DataFrame(expiry_rows)}
    for name,df in frames.items():
        df.to_csv(out/(name+".csv"),index=False,float_format="%.10g")
    diffs=[f+"_minus_diagnostic" for f in ("archived","substitution","carry","ridge")]
    comparison=frames["nodes"].groupby(["regime","comparator","strike_pct"])[diffs].agg(["count","mean",lambda s:s.abs().mean()])
    comparison.columns=[a+"_"+("mae" if b.startswith("<") else b) for a,b in comparison.columns]
    comparison.to_csv(out/"comparison_by_strike.csv",float_format="%.8g")
    stats=frames["dates"]
    assert len(stats)==14 and len(nodes)==70 and stats.fixed_fields.eq(5).all()
    impact=locked[locked.date.isin(stats.day)][["date","series","nky_input_basis","nav_reconstructed","return_uses_recovery",
            "return_endpoint_has_nky_estimate","funded_contracts_issued_on_estimate"]].copy()
    for label,table in (("funded_issues",funded),("marked_vintages",marks)):
        counts=table.groupby(["date","series"]).size().rename(label)
        impact=impact.join(counts,on=["date","series"])
        impact[label]=impact[label].fillna(0).astype(int)
    impact.to_csv(out/"pilot_book.csv",index=False)
    summary=dict(pilot_dates=len(stats),fixed_observations=int(stats.fixed_fields.sum()),qualified_dates=int(stats.qualified.sum()),
                 pricing_runs=0,native_two_bracket_tick_dates=int(stats.both_expiries_with_near_tick_updates.sum()),
                 five_node_two_sided_dates=int(stats.five_nodes_two_sided_both.sum()),jpx_nodes=int(stats.jpx_diagnostic_nodes.sum()),
                 bbg_settlement_nodes=int(stats.bloomberg_diagnostic_nodes.sum()),qualified_funded_issues=0,qualified_vintage_closes=0,
                 issue_margin=.02,eligible_cash="BIL_TR",case="estimated_6m",exchange_terms_status="publication rights not evidenced",
                 status="qualified replay pending")
    (out/"status.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("project","bundle","out"): ap.add_argument(name,type=Path)
    a=ap.parse_args()
    print(collect(a.project,a.bundle,a.out))

