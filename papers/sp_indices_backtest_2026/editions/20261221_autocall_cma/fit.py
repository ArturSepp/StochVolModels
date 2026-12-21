"""Add the futures-based autocall to the common-date, constrained annual MATF study."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
P,O=map(lambda a:Path(a).resolve(),sys.argv[1:])
O.mkdir(parents=True,exist_ok=True)
S=P/'editions/20261206_review_stage5'
A=P/'editions/20261221_benchmarks'
sys.path.insert(0,str(S))
from matf import setup,family_fit
from factorlasso.covariance._alpha_uncertainty import estimate_alpha_uncertainty
prior,books,prices,inputs,refs=setup(P)
factors=prior.old.FACTORS
path=A/'inputs/comparison.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((A/'verification.json').read_bytes())['edition_files']['inputs/comparison.csv']
z=pd.read_csv(path,index_col='date',parse_dates=['date'],float_precision='round_trip')
k='autocall'
nav=z.SOLATCLU.loc[inputs.index].rename(k)
assert nav.notna().all() and len(nav)==193
Y=np.log(nav).diff().sub(inputs.usd_log_cash).to_frame(name=k)
Y.join(inputs).assign(nav=nav).to_csv(O/'monthly.csv')
rows=[]; hold=[]; boot=[]
rounds=refs[['holding_year','anchor_date','fit_date','beta_span']].drop_duplicates().sort_values(['holding_year','beta_span'])
assert len(rounds)==22
for yr,start,end,span in rounds.itertuples(index=False,name=None):
    ix=inputs.loc[start:end].index
    y=Y.loc[ix].copy();y.iloc[0]=np.nan
    x=inputs.loc[ix,factors].copy();x.iloc[0]=np.nan
    beta,res,alpha=family_fit(prior,prices.loc[start:end],y,span)
    errors=(y-x@beta.T).iloc[1:]
    np.testing.assert_allclose(res.dropna().values,12*errors,atol=1e-7,rtol=0)
    w=(1-2/(1+span))**np.arange(len(errors)-1,-1,-1);w/=w.sum()
    r2=1-w@((errors-w@errors)**2)/(w@((y.iloc[1:]-w@y.iloc[1:])**2))
    hac=estimate_alpha_uncertainty(res,span,calendar=res.index.to_period('M').asi8,bandwidth=6)
    np.testing.assert_allclose(alpha,hac.estimates,atol=1e-10)
    diag=hac.diagnostics.loc[k]
    rows.append(dict(series=k,family='US autocall',year=yr,span=span,anchor=start,cutoff=end,
        r2=r2[k],alpha=alpha[k],low=diag.lower,high=diag.upper,se=diag.standard_error,n=diag.observations,
        ess=diag.effective_n,mass=diag.weight_mass,**beta.loc[k].to_dict()))
    nx=inputs.loc[inputs.index.year==yr,factors].dropna()
    for date,v in (nx@beta.loc[k]).items():
        assert date>end
        hold.append(dict(year=yr,span=span,date=date,realized=Y.at[date,k],predicted=v+alpha[k]/12,factor_only=v))
fits=pd.DataFrame(rows)
assert fits['Private Equity'].eq(0).all() and fits['Rates Vol'].le(0).all()
fits.to_csv(O/'annual.csv',index=False)
print(fits.tail(2).T)
h=pd.DataFrame(hold)
assert len(h)==260 and not h.duplicated(['date','span']).any() and h.notna().all().all()
h.to_csv(O/'heldout.csv',index=False)
summary=[]
for span,g in h.groupby('span'):
    error=g.realized-g.predicted
    summary.append(dict(span=span,months=len(g),realized=12*g.realized.mean(),explained=12*g.predicted.mean(),
        rmse=np.sqrt(error.pow(2).mean()),oos_r2_zero=1-error.pow(2).sum()/g.realized.pow(2).sum()))
pd.DataFrame(summary).to_csv(O/'heldout_stats.csv',index=False)
assert yr==2026 and span==120 and len(x)==121
rng=np.random.default_rng(20261206)
for draw in range(-1,400):
    n=len(ix)-1
    order=(rng.integers(0,n,(n+5)//6)[:,None]+np.arange(6))%n if draw>=0 else np.arange(n)
    ii=order.ravel()[:n]+1
    ys=y.copy();ys.iloc[1:]=y.iloc[ii].values
    steps=np.vstack([np.zeros(len(factors)),x.iloc[ii].values])
    synthetic=pd.DataFrame(100*np.exp(steps.cumsum(axis=0)),index=ix,columns=factors)
    b,_,a=family_fit(prior,synthetic,ys,120)
    if draw==-1:
        np.testing.assert_allclose(b,beta,atol=1e-6)
        np.testing.assert_allclose(a,alpha,atol=1e-7)
        continue
    boot.append(dict(draw=draw,series=k,alpha=a[k],**b.loc[k].to_dict()))
    if draw%100==99:print('Bootstrap refits',draw+1,flush=True)
boot=pd.DataFrame(boot)
boot.to_csv(O/'bootstrap.csv',index=False)
print('Refit 95% interval',boot.alpha.quantile([.025,.975]).values)

