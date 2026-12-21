"""Reconstruct the US E-mini excess return and volatility-target indices without benchmark levels."""
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as pm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
START=pd.Timestamp('2000-01-03')
VT_START=pd.Timestamp('2000-02-02')
END=pd.Timestamp('2026-12-18')
NAMES=['SOF5ESS0','SOUS20RC','SOLATCLU']
def target(level):
    """SOUS20RC sections 3 and 6. Two trading sessions between observation and return date."""
    lr=np.log(level/level.shift(1))
    v5=np.sqrt(252*lr.pow(2).rolling(5).mean())
    v20=np.sqrt(252*lr.pow(2).rolling(20).mean())
    exposure=(.20/np.maximum(v5,v20)).clip(upper=3.)
    applied=exposure.shift(2)
    dc=level.index.to_series().diff().dt.days
    drag=.02*dc/360
    daily=applied*level.pct_change(fill_method=None)-drag
    assert daily.first_valid_index()==level.index[level.index.get_loc(VT_START)+1]
    assert daily.loc[VT_START:].iloc[1:].notna().all()
    index=100*(1+daily.loc[VT_START:].fillna(0.)).cumprod()
    assert index.min()>0 and index.iloc[0]==100
    return pd.DataFrame(dict(vol5=v5,vol20=v20,target_exposure=exposure,applied_exposure=applied,
                         days=dc,decrement=drag,return_vt=daily,SOUS20RC=index))
def reconstruct():
    meta=pd.read_csv(ROOT/'data/contracts.csv',parse_dates=['LAST_TRADEABLE_DT'],index_col='security')
    raw=pd.read_csv(ROOT/'data/settlements.csv',parse_dates=['date'])
    cal=pm.get_calendar('NYSE').valid_days(START,'2027-03-31').tz_localize(None)
    d=cal[cal<=END]
    d.name='date'
    quotes=raw.pivot(index='date',columns='security',values='PX_SETTLE').reindex(index=d,columns=meta.index)
    friday=pd.date_range(START,'2027-03-31',freq='W-FRI')
    expiry=friday[(friday.month%3==0)&(friday.day>=15)&(friday.day<=21)]
    # The contract expires at the third Friday fixing, with the preceding session for an exchange holiday.
    # 2000 Bloomberg last-trade metadata are Thursdays, one session before the fixing.
    anchors=cal.searchsorted(expiry,side='right')-1
    expiries=cal[anchors]
    assert len(expiries)==len(meta)==109
    assert meta.index.is_unique and meta.ID_BB_GLOBAL.is_unique
    assert np.array_equal(meta.LAST_TRADEABLE_DT.dt.month,expiries.month)
    assert np.array_equal(meta.LAST_TRADEABLE_DT.dt.year,expiries.year)
    assert np.array_equal(meta.LAST_TRADEABLE_DT.iloc[4:].to_numpy(),expiries[4:].to_numpy())
    i=np.arange(len(d))
    j=anchors.searchsorted(i)
    left=anchors[j]-i
    w=np.clip((7-left)/5.,0,1)
    assert (w==.2).sum()==108 and ((w>0)&(w<1)).sum()==432
    q=quotes.to_numpy()
    old=q[i,j]
    new=q[i,j+1]
    oldprev=q[np.maximum(0,i-1),j]
    newprev=q[np.maximum(0,i-1),j+1]
    for p,wt in [(old,1-w),(oldprev,1-w),(new,w),(newprev,w)]:
        assert np.all((wt==0)|(np.isfinite(p)&(p>0)))
    r1=np.where(w<1,(old/oldprev-1)*(1-w),0.)
    r2=np.where(w>0,(new/newprev-1)*w,0.)
    ret=r1+r2
    assert ret[0]==0 and np.isfinite(ret).all()
    out=pd.DataFrame(dict(near=meta.index[j],next=meta.index[j+1],expiry=expiries[j],
          sessions_to_expiry=left,near_weight=1-w,next_weight=w,near_prior=oldprev,near_settle=old,
          next_prior=newprev,next_settle=new,near_contribution=r1,next_contribution=r2,
          return_futures=ret,SOF5ESS0=100*np.cumprod(1+ret)),index=d)
    # Blank unused and opening quotes. A contract return always uses two closes of that same contract.
    out.loc[w==1,['near_prior','near_settle']]=np.nan
    out.loc[w==0,['next_prior','next_settle']]=np.nan
    out.loc[START,['near_prior','near_contribution','next_contribution','return_futures']]=np.nan
    ledger=out.join(target(out.SOF5ESS0))
    # Second implementation of the daily roll via positions initiated at the previous settlement.
    weights=np.zeros_like(q)
    weights[i,j]=1-w
    weights[i,j+1]=w
    assert np.allclose(weights.sum(axis=1),1)
    alt=np.nansum(weights[1:]*np.diff(q,axis=0)/q[:-1],axis=1)
    np.testing.assert_allclose(alt,ret[1:],rtol=0,atol=1e-14)
    # Verify a schedule of five 20-point shifts with no transition-day splice.
    rolls=pd.DataFrame(dict(contract=meta.index[:-1],next_contract=meta.index[1:],
        last_trade_bbg=meta.LAST_TRADEABLE_DT.to_numpy()[:-1],expiry=expiries[:-1],
        start_full_near=cal[anchors[:-1]-7],first_20pct_next=cal[anchors[:-1]-6],first_100pct_next=cal[anchors[:-1]-2]))
    for k in anchors[:-1]:np.testing.assert_allclose(w[k-7:k-1],np.arange(6)/5.)
    # Direct time-loop audit of the volatility estimator and lag.
    loc=d.get_loc(VT_START)
    values=ledger.SOF5ESS0.to_numpy()
    logret=np.diff(np.log(values))
    path=[100.]
    for k in range(loc+1,len(d)):
        vol=max(np.sqrt(np.mean(logret[k-2-n:k-2]**2)*252) for n in (5,20))
        path.append(path[-1]*(1+min(3,.20/vol)*ret[k]-.02*(d[k]-d[k-1]).days/360))
    err=np.max(np.abs(ledger.SOUS20RC.dropna().to_numpy()-path))
    assert err<1e-8
    return ledger,rolls,dict(contracts=len(meta),settlement_rows=len(raw),rolls=len(rolls),
        raw_non_session_dates=len(raw.loc[raw.date.between(START,END)&~raw.date.isin(d),'date'].unique()),
        missing_required_quotes=0,vol_path_max_error=err)

