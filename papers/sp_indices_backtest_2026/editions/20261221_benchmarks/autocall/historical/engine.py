"""Reprice every active note from its own issue date. No benchmark or composition is read."""
import sys
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.special import roots_legendre
from market import Market
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pricing import ramp_probability, downside, TARGET

VOL=.18
DRIFT=-.02-.5*VOL**2
RAMP=.03
BOUND=np.log(1-RAMP)
NORMAL=np.sqrt(2*np.pi)

@lru_cache(None)
def q(n):
    return roots_legendre(n)

@lru_cache(None)
def grid(n):
    x,w=q(n)
    y,v=q(n//6)
    scale=(4.8+BOUND)/2
    logx=np.r_[BOUND+scale*(x-1),(-BOUND)*(y-1)/2]
    weights=np.r_[scale*w,(-BOUND)*v*(1-np.exp(logx[n:]))/(2*RAMP)]
    return logx,weights

@lru_cache(None)
def transition(gap,n,fine):
    # Annual transition. The continuation weights already contain 1 - call weight.
    x,w=grid(n)
    a=np.linspace(-4.0,0,8*n+1) if fine else x
    mean=a+DRIFT*gap/365
    sd=VOL*np.sqrt(gap/365)
    p=ramp_probability(mean,sd,1.,RAMP)
    lost=downside(mean,sd,.60,1.,RAMP,False)
    matrix=np.exp(-.5*((x[None,:]-mean[:,None])/sd)**2)*(w/(NORMAL*sd))
    return a,p,lost,matrix

@lru_cache(None)
def later(gaps,n,fine=False):
    """Conditional future call probabilities and expected knock-in loss after this observation."""
    x,p,lost,matrix=transition(gaps[0],n,fine)
    if len(gaps)==1:
        future=np.column_stack([p,lost])
    else:
        future=np.column_stack((p,matrix@later(gaps[1:],n)))
    if fine:
        return make_interp_spline(x,future,k=5)
    return future

def probabilities(logspot,days,gaps,n):
    mu=logspot+DRIFT*days/365
    sd=VOL*np.sqrt(days/365)
    p=ramp_probability(mu,sd,1.,RAMP)
    if not gaps:
        return p[:,None],downside(mu,sd,.60,1.,RAMP,False)
    # Integrate the first interval in standard deviations, keeping short expiries well resolved.
    f=later(gaps,n,True)
    a=np.clip((BOUND-mu)/sd,-10.,10.)
    b=np.clip(-mu/sd,-10.,10.)
    probs=np.zeros((len(mu),len(gaps)+1))
    surv=np.zeros(len(mu))
    for lower,upper,order,band in [(-10.,a,n//2,False),(a,b,n//6,True)]:
        t,weight=q(order)
        width=(upper-lower)/2
        z=upper[:,None]+(t-1)*width[:,None]
        x=mu[:,None]+sd[:,None]*z
        w=np.exp(-.5*z**2)*weight*width[:,None]/NORMAL
        if band: w*=np.clip((1-np.exp(x))/RAMP,0,1)
        assert x.min()>-4
        probs+=np.einsum('ij,ijk->ik',w,f(np.minimum(x,0)))
        surv+=w.sum(axis=1)
    assert np.max(abs(1-p-surv))<1e-9
    return np.column_stack([p,probs[:,:-1]]),probs[:,-1]

@dataclass
class Book:
    dates:np.ndarray
    note:np.ndarray
    missed:np.ndarray
    coupons:np.ndarray
    mark:np.ndarray
    end:np.ndarray
    count:np.ndarray
    kind:np.ndarray
    logs:list
    base:np.ndarray
    annuity:np.ndarray

def event_type(ratio,k):
    if ratio>=1: return 'early_call' if k<6 else 'maturity_call'
    if k==6: return 'par_maturity' if ratio>=.6 else 'loss_maturity'
    return 'missed'

def generate(m:Market,n=120):
    nd=len(m.dates)
    nn=len(m.starts)
    obs_dates=m.dates.searchsorted(m.obs.ravel()).reshape(-1,6)
    logs=[]
    end=np.full(nn,nd,dtype=int)
    count=np.zeros(nn,dtype=int)
    kind=np.full(nn,'active',dtype=object)
    for i,start in enumerate(m.starts):
        for k,dt in enumerate(obs_dates[i],1):
            if dt>=nd: break
            assert m.dates[dt].to_datetime64()==m.obs[i,k-1]
            ratio=m.spot[dt]/m.spot[start]
            count[i]=k
            label=event_type(ratio,k)
            logs.append((i,dt,k,ratio,label))
            if label!='missed':
                kind[i]=label
                end[i]=dt
                break
    dates=np.concatenate([np.arange(i,j) for i,j in zip(m.starts,end)])
    note=np.repeat(np.arange(nn),end-m.starts)
    past=(obs_dates[note]<=dates[:,None]).sum(axis=1)
    # Order by remaining schedule to reuse deterministic transition matrices.
    base=np.full(len(dates),np.nan)
    annuity=base.copy()
    today=m.dates.to_numpy('datetime64[D]').astype(int)
    sched=m.obs.astype(int)
    ratios=np.log(m.spot[dates]/m.spot[m.starts[note]])
    for elapsed in range(6):
        take=np.flatnonzero(past==elapsed)
        if not len(take): continue
        combos,groups=np.unique(np.diff(sched[:,elapsed:],axis=1),axis=0,return_inverse=True)
        if elapsed==5:
            combos=[()]
            groups=np.zeros(nn,int)
        ids=groups[note[take]]
        order=np.argsort(ids)
        for block in np.split(order,np.where(np.diff(ids[order]))[0]+1):
            gaps=tuple(combos[ids[block[0]]])
            for piece in range(0,len(block),4096):
                rows=take[block[piece:piece+4096]]
                obs=sched[note[rows],elapsed:]-today[dates[rows],None]
                df=m.discount(dates[rows],obs)
                hits,loss=probabilities(ratios[rows],obs[:,0],gaps,n)
                assert np.min(hits)>-1e-8 and np.max(hits.sum(axis=1)+loss)<1+1e-8
                # Redeem at a call or the sixth date, less any final loss.
                base[rows]=(hits[:,:-1]*df[:,:-1]).sum(axis=1)+(1-hits[:,:-1].sum(axis=1)-loss)*df[:,-1]
                annuity[rows]=(df*hits*np.arange(1+elapsed,7)).sum(axis=1)
    new=dates==m.starts[note]
    coupons=(TARGET-base[new])/annuity[new]
    assert np.isfinite(coupons).all() and (coupons>0).all()
    mark=base+annuity*coupons[note]
    assert np.isfinite(mark).all() and np.max(abs(mark[new]-TARGET))<1e-12
    mark[new]=1.
    return Book(dates,note,past,coupons,mark,end,count,kind,logs,base,annuity)

