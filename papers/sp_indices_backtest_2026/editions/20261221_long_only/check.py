"""Reconcile market series, exposures, expected returns, risk budgets and solver controls."""
from pathlib import Path
import json,hashlib,sys
import pandas as pd
import numpy as np
P,R=map(Path,sys.argv[1:3])
def read(k):return pd.read_csv(R/(k+'.csv'))
def close(x,y,tol=1e-9):np.testing.assert_allclose(x,y,rtol=0,atol=tol)
A=P/'editions/20261221_benchmarks'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
source=A/'inputs/comparison.csv'
assert sha(source)==json.loads((A/'verification.json').read_bytes())['edition_files']['inputs/comparison.csv']
nav=pd.read_csv(source,index_col='date').SOLATCLU
monthly=read('monthly').set_index('date')
close(nav.loc[monthly.index],monthly.nav_autocall)
close(np.log(monthly.nav_autocall).diff()-monthly.usd_log_cash,monthly.autocall)
assert monthly.index.is_unique and monthly.index.is_monotonic_increasing
fit=read('annual')
fac=fit.columns[-11:].tolist()
assert set(fit.span)=={60,120} and not fit.duplicated(['series','year','span']).any()
assert len(fit)==110 and fit['Private Equity'].eq(0).all() and fit['Rates Vol'].le(0).all()
for _,r in fit.iterrows():
    sample=monthly.loc[r.anchor:r.cutoff].iloc[1:]
    assert int(r.cutoff[:4])==r.year-1 and r.cutoff[5:7]=='12' and r.n==len(sample)
    y=sample[r.series].to_numpy()
    err=y-sample[fac].values@r[fac].to_numpy(dtype=float)
    decay=1-2/(1+r.span)
    q=(1-decay)*decay**np.arange(len(err)-1,-1,-1)
    close(q@err*12,r.alpha,1e-7)
    w=q/q.sum()
    close(1-w@(err-w@err)**2/(w@(y-w@y)**2),r.r2,1e-8)
hold=read('heldout')
assert len(hold)==1300 and not hold.duplicated(['series','date','span']).any()
assert (hold.merge(fit,on=['series','year','span']).eval('date > cutoff',engine='python')).all()
a=read('asset_inputs').set_index('asset')
b=pd.read_csv(R/'betas.csv',index_col=0).loc[a.index,fac]
latest=fit.query("year==2026 and span==120 and series=='autocall'").iloc[0]
close(b.loc['autocall'].values,latest[fac].to_numpy(dtype=float))
close(a.loc['autocall','sp_alpha'],latest.alpha)
w=read('weights');g=read('frontiers')
keys=list(g.columns[:7])
assert w[keys].equals(g[keys]) and len(g)==945 and g.status.eq('optimal').all()
assert g.max_violation.max()<3e-7 and not g.duplicated(keys).any()
assert set(g.admission)=={0.,.5,1.} and set(g.universe)=={'none','original','expanded'}
W=w[a.index].to_numpy()
assert W.min()>-3e-7
close(W.sum(axis=1),1,3e-7)
sp=W[:,a.group=='Structured products'].sum(axis=1)
assert sp.max()<=.1+3e-7 and a.group.eq('Structured products').sum()==4
close(g.sp_weight,sp)
close(g.autocall,W[:,-1])
close(sp[g.universe=='none'],0)
close(g.autocall[g.universe!='expanded'],0)
close(g.autocall[(g.model=='main')&(g.admission==0)],0,1e-7)
mu=W@a.mu0.values+g.admission*(W@a.sp_alpha.values)
close(g.expected_return,mu)
for case,file in [('main','covariance'),('correlated','covariance_sensitivity')]:
    C=pd.read_csv(R/(file+'.csv'),index_col=0).loc[a.index,a.index].values
    assert np.linalg.eigvalsh(C).min()>-1e-10
    sub=g[g.model==case]
    for k,d in [('volatility',0.),('tracking_error',a.benchmark.to_numpy())]:
        z=W[sub.index]-d
        close(np.sqrt(((z@C)*z).sum(axis=1)),sub[k])
    risk=np.where(sub.measure=='vol',sub.volatility,sub.tracking_error)
    assert np.max(risk-sub.target)<=3e-7
matched=read('matched')
pd.testing.assert_frame_equal(g.dropna(subset='point').reset_index(drop=True),matched)
attr=read('attribution')
for q,d in attr.groupby('quantity'):
    joined=d.merge(matched,on=keys,validate='1:1')
    assert len(joined)==63
    if q=='exposure':
        ww=d[keys].merge(w,on=keys,validate='1:1')
        close(ww[a.index].values@b.values,d[fac].values)
    else:
        close(d.iloc[:,8:].sum(axis=1),joined['expected_return' if q=='return' else q])
q=matched.query("model=='main' and point=='S3_TE' and admission==1").set_index('universe')
close(1e4*(q.at['expanded','expected_return']-q.at['original','expected_return']),1.443602,.00001)
control=read('native')
assert len(control)==21 and control.status.eq('optimal').all()
assert control.return_difference_bp.abs().max()<.001
assert control.largest_weight_difference_pp.abs().max()<.01
assert read('bootstrap').draw.nunique()==400
stats=json.loads((R/'checks.json').read_bytes())
assert stats['prior_grid_comparisons']==288 and stats['prior_grid_max_bp']<.001
positive=['Equity','Rates','Credit IG','Credit HY','Credit EM','Carry FX']
for group in (fit,read('bootstrap'),read('variants'),read('break_even')):
    assert group[positive].ge(0).all().all()
    assert group['Rates Vol'].le(0).all() and group['Private Equity'].eq(0).all()
assert read('bootstrap').groupby('series').size().eq(400).all()
assert len(read('bootstrap'))==2000 and len(read('variants'))==44
assert abs(read('break_even').iloc[-1].alpha)<1e-6
brc=fit.query("year==2026 and span==120 and series=='medium_70'").iloc[0]
close(b.loc['medium_70'].values,brc[fac].to_numpy(dtype=float))
close(a.loc['medium_70','sp_alpha'],brc.alpha)
prior=P/'editions/20261221_autocall_cma/evidence'
base=pd.read_csv(prior/'betas.csv',index_col=0)
fixed=base.index.difference(['autocall','medium_70'])
close(b.loc[fixed],base.loc[fixed])
old=pd.read_csv(prior/'matched.csv')
close(old.query("universe=='none'").expected_return,matched.query("universe=='none'").expected_return)
print('Verified all 110 regressions, 945 solves, 21 native checks, attribution sums and four-product cap.')



