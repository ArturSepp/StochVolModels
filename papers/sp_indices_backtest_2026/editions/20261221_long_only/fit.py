"""Constrained production MATF refits. Only a BRC family and a US autocall family are refit."""
from pathlib import Path
import sys,json,hashlib,dataclasses
import pandas as pd
import numpy as np
P,O=map(lambda a:Path(a).resolve(),sys.argv[1:])
S=P/'editions/20261206_review_stage5'
A=P/'editions/20261221_benchmarks'
oldrun=P/'editions/20261221_autocall_cma/evidence'
sys.path.insert(0,str(S))
from matf import setup,navs
from factorlasso.covariance._alpha_uncertainty import estimate_alpha_uncertainty
prior,books,prices,inputs,refs=setup(P)
factors=prior.old.FACTORS
sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import family_fit


path=A/'inputs/comparison.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((A/'verification.json').read_bytes())['edition_files']['inputs/comparison.csv']
auto=pd.read_csv(path,index_col='date',parse_dates=['date'],float_precision='round_trip').SOLATCLU
cases=navs(P,O,books,'all')
brc=prior.old.FAMILIES['BRC']
nav=cases['main'].loc[inputs.index,brc].copy()
nav['autocall']=auto.loc[inputs.index]
assert len(nav)==193 and nav.notna().all().all()
log=np.log(nav).diff().sub(inputs.usd_log_cash,axis=0)
log.join(inputs).join(nav.add_prefix('nav_')).to_csv(O/'monthly.csv')
groups={'BRC':brc,'US autocall':['autocall']}
signs=prior.old.compute_beta_loading_signs_for_matf(pd.Series(True,index=nav.columns),pd.Series(False,index=nav.columns),prior.old.PRODUCTION_CMA_MODEL.factor_model)
print(signs.to_string(),flush=True)
signs.to_csv(O/'signs.csv')
rounds=refs[['holding_year','anchor_date','fit_date','beta_span']].drop_duplicates().sort_values(['holding_year','beta_span'])
assert len(rounds)==22
rows=[];hold=[];boot=[];variants=[]
def run(sc,group,yr,start,end,span,rets,dest):
    names=groups[group]
    ix=inputs.loc[start:end].index
    x=inputs.loc[ix,factors].copy();x.iloc[0]=np.nan
    y=rets.loc[ix,names].copy();y.iloc[0]=np.nan
    assert y.iloc[1:].notna().all().all()
    beta,res,alpha=family_fit(prior,prices.loc[start:end],y,span)
    errors=(y-x@beta.T).iloc[1:]
    np.testing.assert_allclose(res.dropna().values,12*errors,atol=1e-7,rtol=0)
    w=(1-2/(1+span))**np.arange(len(errors)-1,-1,-1);w/=w.sum()
    r2=1-w@((errors-w@errors)**2)/(w@((y.iloc[1:]-w@y.iloc[1:])**2))
    hac={lag:estimate_alpha_uncertainty(res,span,calendar=res.index.to_period('M').asi8,bandwidth=lag+1) for lag in (0,3,5,12)}
    np.testing.assert_allclose(alpha,hac[5].estimates,atol=1e-10)
    for k in names:
        diag=hac[5].diagnostics.loc[k]
        dest.append(dict(scenario=sc,series=k,family=group,year=yr,span=span,anchor=start,cutoff=end,
             r2=r2[k],alpha=alpha[k],low=diag.lower,high=diag.upper,se=diag.standard_error,
             n=diag.observations,ess=diag.effective_n,mass=diag.weight_mass,
             **{'se_lag'+str(l):hac[l].diagnostics.loc[k,'standard_error'] for l in (0,3,12)},**beta.loc[k].to_dict()))
        if sc!='main':continue
        nx=inputs.loc[inputs.index.year==yr,factors].dropna()
        for date,v in (nx@beta.loc[k]).items():
            assert date>end
            hold.append(dict(series=k,year=yr,span=span,date=date,realized=rets.at[date,k],predicted=v+alpha[k]/12,factor_only=v))
    return y,x,beta,alpha
latest={}
for yr,start,end,span in rounds.itertuples(index=False,name=None):
    for group in groups:latest[group]=run('main',group,yr,start,end,span,log,rows)
fits=pd.DataFrame(rows)
assert len(fits)==110 and yr==2026 and span==120
fits.to_csv(O/'annual.csv',index=False)
print(fits.tail(5)[['series','alpha','r2',*factors]].to_string(index=False),flush=True)
h=pd.DataFrame(hold)
assert len(h)==1300 and not h.duplicated(['series','date','span']).any() and h.notna().all().all()
h.to_csv(O/'heldout.csv',index=False)
summary=[]
for (k,s),g in h.groupby(['series','span']):
    error=g.realized-g.predicted
    summary.append(dict(series=k,span=s,months=len(g),realized=12*g.realized.mean(),explained=12*g.predicted.mean(),
        rmse=np.sqrt(error.pow(2).mean()),oos_r2_zero=1-error.pow(2).sum()/g.realized.pow(2).sum()))
pd.DataFrame(summary).to_csv(O/'heldout_stats.csv',index=False)
before=pd.concat([pd.read_csv(S/'evidence/annual_estimates.csv').query("scenario=='main' and family=='BRC'"),pd.read_csv(oldrun/'annual.csv')])
compare=fits.merge(before,on=['series','year','span'],validate='1:1',suffixes=('','_prev'))
assert len(compare)==110
compare[['series','year','span']+sum(([k+'_prev',k] for k in [*factors,'r2','alpha']),[])].to_csv(O/'compare.csv',index=False)
for sc,v in cases.items():
    if sc=='main' or not set(brc)<=set(v):continue
    ret=np.log(v.reindex(inputs.index)[brc]).diff().sub(inputs.usd_log_cash,axis=0)
    run(sc,'BRC',yr,start,end,span,ret,variants)
pd.DataFrame(variants).to_csv(O/'variants.csv',index=False)
print('BRC variants',sorted(set(r['scenario'] for r in variants)),flush=True)
for group,(y,x,beta,alpha) in latest.items():
    rng=np.random.default_rng(20261206)
    n=len(y)-1
    assert n==120
    for draw in range(-1,400):
        order=(rng.integers(0,n,(n+5)//6)[:,None]+np.arange(6))%n if draw>=0 else np.arange(n)
        ii=order.ravel()[:n]+1
        ys=y.copy();ys.iloc[1:]=y.iloc[ii].values
        steps=np.vstack([np.zeros(len(factors)),x.iloc[ii].values])
        synthetic=pd.DataFrame(100*np.exp(steps.cumsum(axis=0)),index=y.index,columns=factors)
        b,_,a=family_fit(prior,synthetic,ys,120)
        if draw==-1:
            np.testing.assert_allclose(b,beta,atol=1e-6)
            np.testing.assert_allclose(a,alpha,atol=1e-7)
            continue
        for k in groups[group]:boot.append(dict(draw=draw,series=k,alpha=a[k],**b.loc[k].to_dict()))
        if draw%100==99:print(group,'refits',draw+1,flush=True)
pd.DataFrame(boot).to_csv(O/'bootstrap.csv',index=False)
print('Bootstrap refits complete.')

