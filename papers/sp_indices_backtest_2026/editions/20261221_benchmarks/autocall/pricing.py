"""Independent discrete-observation autocall model for the 18 December 2026 Solactive composition."""
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import pandas as pd
import pandas_market_calendars as calendars
from scipy.special import ndtr, roots_legendre

ROOT = Path(__file__).resolve().parent
ASOF = pd.Timestamp('2026-12-18')
TARGET = .985
SWAPS = ['USOSFR'+x+' Curncy' for x in ('1Z','2Z','A','B','C','F','I','1','2','3','4','5','6','7')]

def inputs():
    book, = ROOT.parent.glob('SOLATCLU_composition*.xlsx')
    data = pd.read_excel(book, header=None)
    assert pd.Timestamp(data.iloc[2,2]) == ASOF and data.iloc[2,1] == '.SOLATCLU'
    notes = data.loc[data[0]=='AUTOCALL'].reset_index(drop=True).copy()
    notes.columns = ['type','date','name','weight','price','units','currency','mv','start','coupon',
                     'missed','maturity','ref','call','put','barrier','early','schedule','status','eod']
    for col in ['date','start','maturity']:
        notes[col] = pd.to_datetime(notes[col])
    for col in ['price','units','mv','coupon','missed','ref','call','put','barrier','eod']:
        notes[col] = pd.to_numeric(notes[col])
    assert len(notes)==67 and notes.start.is_unique and notes.date.eq(ASOF).all()
    assert notes.eod.gt(0).all() and notes.status.eq('New').equals(notes.start.eq(ASOF))
    for key,ratio in [('call',1),('put',.6),('barrier',1)]:
        np.testing.assert_allclose(notes[key]/notes.ref, ratio, atol=1e-12, rtol=0)
    dates = np.array([x.split(' | ') for x in notes.schedule],dtype='datetime64[D]')
    assert dates.shape==(67,6)
    assert (dates[:,-1]==notes.maturity.to_numpy(dtype='datetime64[D]')).all()
    assert (dates[:,:5]==np.array([x.split(' | ') for x in notes.early],dtype='datetime64[D]')).all()
    assert (np.diff(dates,axis=1)>np.timedelta64(0,'D')).all()
    notes['missed'] = notes.missed.astype(int)
    idx = pd.read_csv(ROOT/'bloomberg/indices.csv',index_col=0,parse_dates=True)
    rates = pd.read_csv(ROOT/'bloomberg/sofr_swaps.csv',index_col=0,parse_dates=True)[SWAPS]/100
    assert idx.index.is_unique and rates.index.is_unique
    assert rates.reindex(notes.start).notna().all().all()
    return notes, dates, idx, rates, data.iloc[2,:12].to_list()

@lru_cache
def swap_calendar():
    # SIFMA full holidays. Section 6 counts the first Friday of April as a swap day.
    dates = calendars.get_calendar('SIFMA_US').valid_days('2024-01-01','2035-01-31').tz_localize(None)
    first_fridays = pd.date_range('2024-01-01','2035-01-31',freq='W-FRI')
    return dates.union(first_fridays[(first_fridays.month==4)&(first_fridays.day<=7)])

def curve(date, rates):
    cal=swap_calendar()
    settle=cal[cal.searchsorted(date, side='right')+1]
    def adjust(d):
        i=cal.searchsorted(d)
        return cal[i] if cal[i].month==d.month else cal[i-1]
    dates=[adjust(settle+pd.Timedelta(days=t)) for t in [7,14]]
    dates.extend(adjust(settle+pd.DateOffset(months=m)) for m in [1,2,3,6,9,12,24,36,48,60,72,84])
    days=(pd.DatetimeIndex(dates)-date).days.to_numpy(dtype=float)
    lag=(settle-date).days
    times=(days-lag)/360
    d0=(1+rates[0]*times[0])**(-lag/(days[0]-lag))
    df=np.empty_like(days)
    df[:8]=d0/(1+rates[:8]*times[:8])
    # Annual fixed coupons after the one-year tenor, Actual/360.
    accrual=np.diff(np.r_[0,times[7:]])
    for j in range(8,len(df)):
        paid=accrual[:j-7]@df[7:j]
        df[j]=(d0-rates[j]*paid)/(1+rates[j]*accrual[j-7])
    residuals=(d0-df[:8])/(df[:8]*times[:8])-rates[:8]
    par=(d0-df[7:])/np.cumsum(df[7:]*accrual)
    assert max(np.max(np.abs(residuals)),np.max(np.abs(par-rates[7:])))<1e-12
    return np.r_[0,lag,days], np.r_[1,d0,df]

@dataclass
class Batch:
    days: np.ndarray
    discount: np.ndarray
    spot: np.ndarray
    coupon: np.ndarray
    missed: int
    ids: np.ndarray

def prepare(notes, dates, idx, rates, mark=False, spot=None, asof=ASOF):
    days_needed=[asof] if mark else notes.start
    curves={date:curve(date,rates.loc[date].to_numpy()) for date in days_needed}
    if spot is None:
        spot=idx.loc[asof,'SOUS20RC Index']
    batches=[]
    past=(dates<=asof.to_datetime64()).sum(axis=1) if mark else np.zeros(len(notes),dtype=int)
    for elapsed in sorted(set(past)):
        ids=np.where(past==elapsed)[0]
        starts=notes.start.iloc[ids]
        today=pd.DatetimeIndex([asof]*len(ids)) if mark else pd.DatetimeIndex(starts)
        days=(dates[ids,elapsed:]-today.to_numpy(dtype='datetime64[D]')[:,None]).astype(int)
        assert (days>0).all()
        dfs=[]
        for d,offsets in zip(today,days):
            tenors,df=curves[d]
            assert offsets.max()<=tenors[-1]
            dfs.append(np.exp(np.interp(offsets,tenors,np.log(df))))
        x=spot/notes.ref.to_numpy()[ids] if mark else np.ones(len(ids))
        batches.append(Batch(days,np.array(dfs),x,notes.coupon.to_numpy()[ids],elapsed,ids))
    return batches

@lru_cache
def quad(n):
    return roots_legendre(n)

def ramp_probability(mu,scale,upper,width):
    """Expectation of a linear step rising from zero at upper-width to one at upper."""
    d_hi=(np.log(upper)-mu)/scale
    if not width:
        return ndtr(-d_hi)
    lower=upper-width
    d_lo=(np.log(lower)-mu)/scale
    prob=ndtr(d_hi)-ndtr(d_lo)
    moment=np.exp(mu+.5*scale**2)*(ndtr(d_hi-scale)-ndtr(d_lo-scale))
    return ndtr(-d_hi)+(moment-lower*prob)/width

def downside(mu,scale,barrier,strike,width,linear):
    """Full downside below the band with a linear payoff or a tapered knock-in indicator."""
    lower=barrier-width
    fwd=np.exp(mu+.5*scale**2)
    d_lo=(np.log(lower)-mu)/scale
    loss=strike*ndtr(d_lo)-fwd*ndtr(d_lo-scale)
    if width:
        d_hi=(np.log(barrier)-mu)/scale
        prob=ndtr(d_hi)-ndtr(d_lo)
        first=fwd*(ndtr(d_hi-scale)-ndtr(d_lo-scale))
        if linear:
            loss+=(strike-lower)*(barrier*prob-first)/width
        else:
            second=np.exp(2*mu+2*scale**2)*(ndtr(d_hi-2*scale)-ndtr(d_lo-2*scale))
            loss+=(strike*barrier*prob-(strike+barrier)*first+second)/width
    return loss

def legs(batch, vol=.18, decrement=.02, basis=365., drift_basis=365., barrier=.60, strike=1.,
         call=1., nodes=96, call_width=.03, put_width=.03, linear=False):
    """Propagate the surviving log-price density. Integrate the final down-and-in loss analytically."""
    times=batch.days
    dt=np.diff(times,axis=1,prepend=0)
    sd=vol*np.sqrt(dt/basis)
    drift=-decrement*dt/drift_basis-.5*sd**2
    logx=np.log(batch.spot)[:,None]
    alive=np.ones_like(logx)
    principal=np.zeros(len(times))
    annuity=np.zeros(len(times))
    z,w=quad(nodes)
    for j in range(times.shape[1]):
        mu=logx+drift[:,j,None]
        scale=sd[:,j,None]
        hit=(alive*ramp_probability(mu,scale,call,call_width)).sum(axis=1)
        df=batch.discount[:,j]
        annuity+=df*hit*(batch.missed+j+1)
        if j==times.shape[1]-1:
            loss=downside(mu,scale,barrier,strike,put_width,linear)
            principal+=df*(alive*(1-loss)).sum(axis=1)
            break
        principal+=df*hit
        low=np.log(batch.spot)+drift[:,:j+1].sum(axis=1)-10*vol*np.sqrt(times[:,j]/basis)
        half=(np.log(call-call_width)-low)/2
        logx=low[:,None]+half[:,None]*(z+1)
        weights=half[:,None]*w
        if call_width:
            zw,ww=quad(max(14,nodes//6))
            h=(np.log(call)-np.log(call-call_width))/2
            band=np.broadcast_to(np.log(call)+h*(zw-1),(len(times),len(zw)))
            logx=np.c_[logx,band]
            weights=np.c_[weights,h*ww*(call-np.exp(band))/call_width]
        transition=(logx[:,:,None]-mu[:,None,:])/scale[:,:,None]
        transition=np.exp(-.5*transition**2)
        densities=np.einsum('ijk,ik->ij',transition,alive)/(scale*np.sqrt(2*np.pi))
        new=densities*weights
        err=np.abs(alive.sum(axis=1)-hit-new.sum(axis=1))
        assert max(err)<1e-7,(j,max(err))
        alive=new
    return principal,annuity

def value(batches,issue=False,**parameters):
    results=np.empty(sum(len(g.ids) for g in batches))
    for g in batches:
        base,coeff=legs(g,**parameters)
        results[g.ids]=(TARGET-base)/coeff if issue else base+g.coupon*coeff
    return results

