"""Discount sensitivity of four funded BRC books at reported marks and fixed equity inputs."""
from pathlib import Path
import pandas as pd, numpy as np, sys
P,O=[Path(p).resolve() for p in sys.argv[1:]]
assert not O.is_relative_to(P)
O.mkdir(exist_ok=True,parents=True)
v=P/'replication/validation_candidates'
ref=v/'20261128/estimated_6m_replay/estimated_6m'
dest=v/'20261203/embedded_fee_2pct/estimated_6m'
out=[]
for name in ['medium_70','low_60','high_80','maturity_70']:
    p=pd.read_parquet(ref/'brc_position_values.parquet').query("series==@name").copy()
    q=pd.read_parquet(dest/'brc_issues.parquet').query("label==@name and issued==True").set_index("day")
    d=pd.read_parquet(dest/'daily.parquet').query("series==@name and basis=='cash_backed' and composition=='individual'").set_index("date").sort_index()
    for c in ['date','payment','issue']:p[c]=pd.to_datetime(p[c])
    q.index=pd.to_datetime(q.index)
    t=(p.payment-p.date).dt.days/365
    life=(p.payment-p.issue).dt.days/365
    frac=1-t/life
    face=p.issue.map(d.principal_invested)
    locked=p.issue.map(q.fee_coupon)
    assert face.gt(0).all()
    value=p.unit_pv+frac*(locked-p.coupon)
    np.testing.assert_allclose(p.unit_pv,1+p.unit_redemption-((1-frac)*p.initial_redemption+frac)+frac*p.coupon,atol=1e-12,rtol=0)
    nav=d.nav
    def agg(v):return v.groupby(p.date).sum().reindex(nav.index,fill_value=0)/nav
    print('max nav diff',abs((face*value).groupby(p.date).sum()+d.cash-nav).max())
    np.testing.assert_allclose(agg(face*value)+d.cash/nav,1,atol=2e-10,rtol=0)
    y=-np.log(p.discount)/t
    rate=y.groupby(p.date).median()
    print('rate spread max',np.max(abs(y-p.date.map(rate))))
    delta=p.date.map(rate.diff()).fillna(0)
    assert t.min()>0 and np.max(abs(y-p.date.map(rate)))<1e-9
    f=pd.DataFrame(index=nav.index)
    f['duration']=agg(face*t*p.unit_redemption)
    f['plus100']=agg(face*np.expm1(-.01*t)*p.unit_redemption)
    f['curve']= -np.log1p(agg(face*np.expm1(delta*t)*p.unit_redemption*(p.issue<p.date)))
    f['contractual']=agg(face*t*(p.unit_redemption+p.discount*locked))/(d.cash/nav+agg(face*(p.unit_redemption+p.discount*locked)))
    f['clean_nav']=d.cash+nav*agg(face*(p.unit_redemption+p.discount*locked))
    f['rate']=rate
    
    out.append(f.add_prefix(name+'_'))
    print(name,f.loc['2016':'2025'].duration.mean(),f.loc['2016':'2025'].plus100.mean())
pd.concat(out,axis=1).to_csv(O/'brcs.csv')



