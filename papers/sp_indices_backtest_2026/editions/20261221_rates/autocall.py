"""Direct discounting for the existing US autocall book. No changes to observed cash flows."""
import sys,os
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np,pandas as pd
P=Path(sys.argv[1]).resolve()
O=Path(sys.argv[2]).resolve()
assert not O.is_relative_to(P)
O.mkdir(exist_ok=True,parents=True)
B=P/'editions/20261221_benchmarks'
sys.path.insert(0,str(B/'autocall/historical'))
import account,market,engine
c=pd.read_csv(B/'inputs/comparison.csv',parse_dates=True,index_col=0,float_precision='round_trip')
m=market.load(c.SOUS20RC)
b=engine.generate(m)
r=account.replay(m,b)
np.testing.assert_allclose(r.nav.model,c.loc[m.dates,'SOLATCLU'],rtol=0,atol=2e-8)
print('NAV replicated',len(b.mark),flush=True)
today=m.dates.to_numpy('datetime64[D]').astype(int);sched=m.obs.astype(int)
spot=np.log(m.spot[b.dates]/m.spot[m.starts[b.note]])
rowsums=np.zeros((len(b.mark),5))
for elapsed in range(6):
    take=np.flatnonzero((b.missed==elapsed)&(m.dates[b.dates]>=pd.Timestamp('2010-10-29')))
    if elapsed<5:combos,groups=np.unique(np.diff(sched[:,elapsed:],axis=1),axis=0,return_inverse=True)
    else:combos,groups=[()],np.zeros(len(m.starts),int)
    ids=groups[b.note[take]];order=np.argsort(ids)
    for block in np.split(order,np.where(np.diff(ids[order]))[0]+1):
        gaps=tuple(combos[ids[block[0]]])
        for i in range(0,len(block),4096):
            k=take[block[i:i+4096]];d=b.dates[k]
            T=sched[b.note[k],elapsed:]-today[d,None]
            hit,loss=engine.probabilities(spot[k],T[:,0],gaps,120)
            cf=hit*(1+b.coupons[b.note[k],None]*np.arange(elapsed+1,7))
            cf[:,-1]+=1-hit.sum(axis=1)-loss
            pv=cf*m.discount(d,T)
            np.testing.assert_allclose(pv.sum(axis=1),b.base[k]+b.annuity[k]*b.coupons[b.note[k]],atol=1e-10,rtol=0)
            tau=T/365.
            rowsums[k,0]=np.sum(pv*tau,axis=1)
            rowsums[k,1]=np.sum(pv*np.expm1(-.01*tau),axis=1)
            rowsums[k,2]=np.sum(pv-cf*m.discount(d-1,T),axis=1)
            rowsums[k,3]=(spot[k]<0)*b.mark[k]
            rowsums[k,4]=(b.missed[k]>0)*b.mark[k]
nav=r.nav.model
df=pd.DataFrame(index=m.dates)
def agg(units,k):return np.bincount(b.dates,weights=units*rowsums[:,k],minlength=len(nav))/nav
df['duration']=agg(r.units,0)
df['plus100']=agg(r.units,1)
df['curve']= -np.log1p(-agg(r.opening,2))
df['below']=agg(r.units,3)
df['extended']=agg(r.units,4)
df['spot']=m.spot
df=df.loc['2010-10-29':]
df.to_csv(O/'auto_curve.csv')
assert np.isfinite(df.to_numpy()).all()



