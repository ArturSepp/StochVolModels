"""Shared-path daily redemption marks for all eligible monthly issue dates."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd

from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pricers.barrier_reverse_convertible import BrcConfig, BrcRequest, value_brc_batch
from stochvolmodels.products.barrier_reverse_convertible import BrcState, BrcTerms, Monitoring, TouchState
from svm_brc_fits import database, fingerprint, surfaces
from svm_brc_inputs import (FWD_COLS, NAMES, TIERS, VOL_COLS, file_hash, forward_curve,
                            local_touch_history, touch_at, joint_days)
from svm_brc_risk import cached_risk


@dataclass(frozen=True)
class Vintage:
    issue: pd.Timestamp
    fixing: pd.Timestamp
    payment: pd.Timestamp
    original: tuple
    evidence: dict


def vintages(market, lows, start, end, lag):
    if lag<0:
        raise ValueError("Payment lag must be nonnegative")
    calendar=joint_days(market.local)
    notes=[]
    for period, issue in market.rolls.items():
        if issue<start or issue>end:
            continue
        payment=market.rolls[period+12]
        fixing=calendar[calendar.get_loc(payment)-lag]
        if fixing<=issue:
            raise ValueError("Final fixing must follow issuance")
        original=market.raw.reindex([issue])[list(NAMES)].iloc[0].to_numpy(float)
        if not np.isfinite(original).all() or min(original)<=0:
            continue
        evidence={label:local_touch_history(issue,fixing,original,lows,market.local,barrier)
                  for label,(barrier,continuous) in TIERS.items() if continuous}
        notes.append(Vintage(issue,fixing,payment,tuple(original),evidence))
    return notes


def date_string(t):
    return pd.Timestamp(t).date().isoformat()


def snapshot_notes(notes, day, raw):
    issued=[]
    for note in notes:
        if not note.issue<=day<=note.payment:
            continue
        final=None
        if note.fixing<=day:
            final=raw.reindex([note.fixing])[list(NAMES)].iloc[0].to_numpy(float)
        for label,(barrier,continuous) in TIERS.items():
            state=touch_at(min(day,note.fixing),*note.evidence.get(label,(None,None)))
            issued.append(dict(issue=date_string(note.issue),label=label,barrier=barrier,
                               continuous=continuous,original=note.original,
                               fixing=date_string(note.fixing),payment=date_string(note.payment),
                               touch=state.value,final=final))
    return issued


def fixed_mark(note,df):
    final=note["final"]
    if not np.isfinite(final).all() or min(final)<=0:
        return np.nan,"missing_fixing"
    ratios=final/np.asarray(note["original"])
    loss=max(1.-min(ratios),0.)
    hit=min(ratios)<=note["barrier"] or (note["continuous"] and note["touch"]==TouchState.HIT.value)
    if note["continuous"] and note["touch"]==TouchState.UNRESOLVED.value and not hit and loss>0:
        return np.nan,"unresolved_history"
    return df*(1.-loss*hit),"fixed"


def aligned_covariance(values):
    """Covariance of sample means in unit-face PV, preserving antithetic groups."""
    if not values:
        return []
    first=values[0]
    if any(v.stream_id!=first.stream_id or v.group_size!=first.group_size
           or not np.array_equal(v.group_ids,first.group_ids) for v in values[1:]):
        raise ValueError("Incompatible Monte Carlo streams")
    x=np.array([v.group_values for v in values])
    return np.atleast_2d(np.cov(x,ddof=1))/x.shape[1]


def price_day(job):
    day,row,risk,fits,notes,paths,seed=job
    date=pd.Timestamp(day)
    row=pd.Series(row)
    rate=row["rate"]
    problems=[f"{n}/{fits[n]['status']}" for n in NAMES if fits[n]["status"]!="ok"]
    if risk is None:
        problems.append("missing_weekly_risk")
    if not np.isfinite(rate):
        problems.append("missing_discount")
    live=[n for n in notes if n["final"] is None]
    model=None
    if not problems and live:
        max_days=max((pd.Timestamp(n["fixing"])-date).days for n in live)
        try:
            curve,fwds=forward_curve(row,max_days)
            corr,fx,eqfx=risk
            model=CorrelatedLocalVolModel(asof=day,asset_ids=NAMES,currencies=("USD","EUR","JPY"),
                    settlement_currency="USD",surfaces=surfaces(fits),curve_times=curve,
                    forward_levels=fwds,correlation=corr,fx_vols=fx,equity_fx_correlations=eqfx)
        except ValueError as exc:
            problems.append(str(exc))
    rows=[]
    requests=[]
    indices=[]
    for n in notes:
        pay_days=(pd.Timestamp(n["payment"])-date).days
        df=float(np.exp(-rate*pay_days/365)) if pay_days else 1.
        status="ok"
        redemption=np.nan
        if n["final"] is not None:
            redemption,status=fixed_mark(n,df)
            if not np.isfinite(df):
                status="missing_discount"
        elif model is None:
            status="market_unavailable"
        else:
            initial=np.asarray(n["original"])
            terms=BrcTerms(asset_ids=NAMES,fixings=initial,barriers=n["barrier"]*initial,
                    fixing_time=(pd.Timestamp(n["fixing"])-date).days/365,payment_time=pay_days/365,
                    currency="USD",face=1.,monitoring=Monitoring.SYNCHRONIZED if n["continuous"] else Monitoring.MATURITY)
            requests.append(BrcRequest(terms=terms,state=BrcState(asof=day,touch=TouchState(n["touch"])),
                                       discount_factor=df,discount_currency="USD",coupon=0.))
            indices.append(len(rows))
        rows.append(dict(issue=n["issue"],fixing=n["fixing"],payment=n["payment"],label=n["label"],
                         touch=n["touch"],df=df,redemption=redemption,status=status,
                         se=0. if status=="fixed" else np.nan,width_bp=np.nan,refinement=0))
    cfg=BrcConfig(mc=LSVMonteCarloConfig(paths=paths,seed=seed,steps_per_year=252),
                  groups_per_block=min(paths//2,4096),keep_groups=True)
    groups={label:[] for label in TIERS}
    if requests:
        for i,v in zip(indices,value_brc_batch(requests,model,config=cfg)):
            r=rows[i]
            r.update(redemption=v.redemption_pv,status=v.status,se=v.standard_error,
                     width_bp=v.width_upper_bp,refinement=v.refinement)
            if v.pv_groups is not None:
                groups[r["label"]].append((r["issue"],v.pv_groups))
    cov={}
    for label,parts in groups.items():
        if parts:
            cov[label]={"issues":[i for i,_ in parts],
                        "matrix":aligned_covariance([v for _,v in parts]).tolist()}
    return day,{"rows":rows,"cov":cov,"market_status":" | ".join(problems) or "ok"}


def pricing_key(fit_key,lows_hash,start,lag,paths,seed):
    return fingerprint([fit_key,lows_hash,date_string(start),lag,paths,seed,
                        file_hash(__file__),file_hash(Path(__file__).with_name("svm_brc_inputs.py"))])


def mark_dates(market,lows,lows_hash,work,fit_key,start,dates,lag,paths,seed,workers,follow=False):
    if paths<4 or paths%2 or workers<1:
        raise ValueError("Use complete antithetic pairs and positive worker count")
    key=pricing_key(fit_key,lows_hash,start,lag,paths,seed)
    risk=cached_risk(market,work)
    risk_dates=pd.DatetimeIndex(sorted(risk))
    notes=vintages(market,lows,start,dates[-1],lag)
    columns=[*NAMES,*FWD_COLS,"rate"]
    with database(work) as db:
        done={x[0] for x in db.execute("SELECT day FROM marks WHERE key=?",(key,))}
        pending=[d for d in dates if date_string(d) not in done]
        total=len(pending)
        count=0
        # Keep one writer and a bounded number of live path blocks across dates.
        pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
        try:
            while pending:
                jobs=[]
                for date in pending[:workers*6]:
                    day=date_string(date)
                    record=db.execute("SELECT data FROM fits WHERE key=? AND day=?",(fit_key,day)).fetchone()
                    if record is None:
                        if not follow:
                            raise ValueError(f"Missing daily calibration on {day}")
                        break
                    idx=risk_dates.searchsorted(date,side="right")-1
                    dep=risk[risk_dates[idx]] if idx>=0 else None
                    jobs.append((day,market.panel.loc[date,columns].to_dict(),dep,json.loads(record[0]),
                                 snapshot_notes(notes,date,market.raw),paths,seed))
                if not jobs:
                    sleep(3)
                    continue
                results=pool.map(price_day,jobs) if pool else map(price_day,jobs)
                for day,result in results:
                    with db:
                        db.execute("INSERT OR IGNORE INTO marks VALUES(?,?,?)",(key,day,json.dumps(result)))
                    count+=1
                    if count==1 or count%100==0 or count==total:
                        print(f"marks seed={seed} {count}/{total} through {day}",flush=True)
                pending=pending[len(jobs):]
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
    return key
