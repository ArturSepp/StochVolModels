"""Generate trading, cash and bootstrapped swap schedules using only the reference and rates."""
from pathlib import Path
from dataclasses import dataclass
import pandas as pd
import numpy as np
import pandas_market_calendars as pm
ROOT=Path(__file__).resolve().parent
START,END,LIVE=[pd.Timestamp(d) for d in ('2004-01-09','2026-12-18','2026-09-11')]
FLAT_END=pd.Timestamp('2007-07-08')
SWAPS_SWITCH=pd.Timestamp('2018-06-19')
CASH_SWITCH=pd.Timestamp('2018-07-01')
TENORS=['1W','2W','1M','2M','3M','6M','9M']+[f'{k}Y' for k in range(1,8)]
def read(name):
    return pd.read_csv(ROOT/'data'/f'{name}.csv',index_col=0,parse_dates=True)/100

@dataclass
class Market:
    dates:pd.DatetimeIndex
    spot:np.ndarray
    rate:np.ndarray
    starts:np.ndarray
    obs:np.ndarray
    grid:np.ndarray
    logdf:np.ndarray
    audit:pd.DataFrame
    def discount(self,day,days):
        # Vectorised linear interpolation of log DF. Group multiple notes on the same date.
        lo=np.zeros_like(days)
        for i in range(1,self.grid.shape[1]-1):
            lo+=(days>self.grid[day,i,None])
        assert (days>0).all() and (days<=self.grid[day,-1,None]).all()
        left=self.grid[day[:,None],lo]
        right=self.grid[day[:,None],lo+1]
        w=(days-left)/(right-left)
        return np.exp((1-w)*self.logdf[day[:,None],lo]+w*self.logdf[day[:,None],lo+1])

def load(underlying, prior_shape=False):
    exchange=pm.get_calendar('NYSE').valid_days('2003-12-15','2033-01-31').tz_localize(None)
    d=exchange[(exchange>=START)&(exchange<=END)]
    assert d[0]==START and d[-1]==END
    spot=underlying.loc[d].to_numpy(dtype=float, copy=True)
    assert np.isfinite(spot).all() and (spot>0).all()
    fridays=pd.date_range(START,END,freq='W-FRI')
    starts=exchange[exchange.searchsorted(fridays)]
    issue=d.get_indexer(starts)
    obs=np.column_stack([exchange[exchange.searchsorted(starts+pd.Timedelta(weeks=j*52))].to_numpy('datetime64[D]')
                         for j in range(1,7)])
    assert (np.diff(issue)>0).all() and issue[0]==0
    cash=read('cash')
    reference_dates=exchange.get_indexer(d)
    def fixing(lag,overnight):
        required=exchange[reference_dates-lag]
        use_sofr=required>=CASH_SWITCH if overnight else np.zeros(len(required),bool)
        values=np.zeros(len(d))
        source=np.empty(len(d),dtype='datetime64[D]')
        for col,mask in enumerate([~use_sofr,use_sofr]):
            obs_rates=cash.iloc[:,col].dropna()
            i=obs_rates.index.searchsorted(required[mask],side='right')-1
            assert (i>=0).all()
            source[mask]=obs_rates.index[i].to_numpy(dtype='datetime64[D]')
            values[mask]=obs_rates.to_numpy()[i]
        assert (source<=required.to_numpy(dtype='datetime64[D]')).all()
        return values,source,required,use_sofr
    rate,source,required,is_sofr=fixing(2,True)
    fed,fed_source,prev,_=fixing(1,False)
    sifma=pm.get_calendar('SIFMA_US').valid_days('2003-12-01','2035-01-31').tz_localize(None)
    f=pd.date_range('2004-01-01','2035-01-01',freq='W-FRI')
    sifma=sifma.union(f[(f.month==4)&(f.day<=7)])
    settle=sifma[sifma.searchsorted(d,side='right')+1]
    lag=(settle-d).days.to_numpy()
    def bump(z):
        a=sifma.searchsorted(z)
        return (sifma[a-(sifma[a].month!=z.month).astype(int)]-d).days.to_numpy()
    tenor_days=np.column_stack([bump(settle+pd.Timedelta(days=i)) for i in [7,14]]+
        [bump(settle+pd.DateOffset(months=i)) for i in [1,2,3,6,9,12,24,36,48,60,72,84]])
    times=(tenor_days-lag[:,None])/360
    flat=d<FLAT_END
    sofr=d>=SWAPS_SWITCH
    ff=(~flat)&(~sofr)
    swaps=np.full_like(times,np.nan)
    symbols=['A','B','C','F','I','1','2','3','4','5','6','7']
    swaps[sofr]=read('sofr').loc[d[sofr],['USOSFR'+s+' Curncy' for s in ['1Z','2Z']+symbols]].to_numpy()
    swaps[ff,2:]=read('funds').loc[d[ff],['USSO'+s+' Curncy' for s in symbols]].to_numpy()
    valid=np.isfinite(swaps)
    assert (valid[~flat].sum(axis=1)>0).all()
    labels=np.asarray(TENORS)
    adjustments=[]
    last_quotes=swaps.copy()
    shape_source=np.full(len(d),np.datetime64('NaT'),dtype='datetime64[D]')
    shape_changes=np.zeros(len(d),int)
    for j in range(len(d)):
        if flat[j]:
            adjustments.append('')
            continue
        wanted=np.arange(14)>=(0 if sofr[j] else 2)
        missing=wanted&~valid[j]
        adjustments.append('|'.join(labels[missing]))
        if missing.any() or ff[j]:
            swaps[j]=np.interp(tenor_days[j],tenor_days[j,valid[j]],swaps[j,valid[j]])
        # Separate sensitivity. For missing outer quotes use the most recent longer curve
        # within five sessions and align its level at today's last quoted tenor.
        if prior_shape and missing[-1]:
            last=np.flatnonzero(valid[j])[-1]
            for past in range(j-1,max(-1,j-6),-1):
                if flat[past] or sofr[past]!=sofr[j]:break
                if valid[past,last] and valid[past,last+1:].any():
                    slope=swaps[j,last]-last_quotes[past,last]
                    use=valid[past]&(np.arange(14)>=last)
                    swaps[j,last+1:]=slope+np.interp(tenor_days[j,last+1:],tenor_days[j,use],last_quotes[past,use])
                    shape_source[j]=d[past].to_datetime64()
                    shape_changes[j]=13-last
                    break
    # The pre-SOFR grid begins at 1M. Synthetic sub-month nodes below are discarded.
    first=np.where(sofr,0,2)
    j=np.arange(len(d))
    t0=times[j,first]
    df0=(1+swaps[j,first]*t0)**(-lag/(360*t0))
    df=np.empty_like(swaps)
    df[:,:8]=df0[:,None]/(1+swaps[:,:8]*times[:,:8])
    accrual=np.diff(times[:,7:],prepend=0.,axis=1)
    for k in range(8,14):
        due=(df[:,7:k]*accrual[:,:k-7]).sum(axis=1)
        df[:,k]=(df0-swaps[:,k]*due)/(1+swaps[:,k]*accrual[:,k-7])
    implied=(df0[:,None]-df[:,7:])/np.cumsum(df[:,7:]*accrual,axis=1)
    par_error=np.nanmax(abs(implied-swaps[:,7:]))
    short_error=np.nanmax(abs((df0[:,None]/df[:,:8]-1)/times[:,:8]-swaps[:,:8]))
    assert par_error<1e-12 and short_error<1e-12
    grid=np.column_stack((np.zeros(len(d),int),lag,tenor_days))
    logdf=np.column_stack((np.zeros(len(d)),np.log(df0),np.log(df)))
    # Points at 1W and 2W on the old curve lie on the same line as settlement to 1M.
    logdf[ff,2:4]=logdf[ff,1,None]+(logdf[ff,4]-logdf[ff,1])[:,None]*times[ff,:2]/times[ff,2,None]
    logdf[flat]=-fed[flat,None]*grid[flat]/360
    assert np.isfinite(logdf).all() and (np.diff(grid,axis=1)>0).all()
    audit=pd.DataFrame(dict(date=d,curve=np.where(flat,'flat_fed',np.where(sofr,'SOFR_OIS','Fed_funds_OIS')),
        quote_count=valid.sum(axis=1),missing_tenors=adjustments,flat_fed_pct=np.where(flat,100*fed,np.nan),
        flat_fed_source=np.where(flat,fed_source,np.datetime64('NaT')),flat_fed_prior_fixing=flat&(fed_source!=prev.to_numpy('datetime64[D]')),
        cash_type=np.where(is_sofr,'SOFR','EFFR'),cash_rate_pct=100*rate,cash_required_date=required,cash_source=source,
        cash_prior_fixing=source!=required.to_numpy('datetime64[D]'),settlement=np.where(flat,np.datetime64('NaT'),settle.to_numpy('datetime64[D]'))))
    audit['shape_source']=shape_source
    audit['shape_tenors']=shape_changes
    for j,name in enumerate(TENORS):
        audit[name+'_used_pct']=np.where(ff&(j<2),np.nan,100*swaps[:,j])
        audit[name+'_df']=np.where(ff&(j<2),np.nan,np.exp(logdf[:,j+2]))
    return Market(d,spot,rate,issue,obs,grid,logdf,audit)

