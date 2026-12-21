"""Read the three exact issue dates from the adopted fee book and verify the archived input digests."""
import hashlib,json,pickle,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
DAYS=('2010-10-29','2020-03-31','2026-10-30')
NAMES=('SPX','SX5E','NKY')
SIDES=('accumulator','decumulator')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
    old=p/'editions/20261206_review_stage7'
    receipt=json.loads((old/'qualification.json').read_bytes())
    z=p/'private/review_stage3_20261206/numerical_run.zip'
    assert sha(z)==receipt['inputs']['pilot_zip_sha256']
    with zipfile.ZipFile(z) as f:jobs={j['day']:j for j in json.loads(f.read('jobs.json')) if j['day'] in DAYS}
    z=p/'private/review_stage7_20261206/fee_control.zip'
    assert sha(z)==json.loads((old/'private_files.json').read_bytes())[z.name]
    with zipfile.ZipFile(z) as f:
        snaps,terms=pickle.loads(f.read('market.pkl'))
        ids=pickle.loads(f.read('mapping.pkl'))['estimated_6m']
    rows=pd.read_parquet(p/'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/accrual_issues.parquet')
    rows=rows.loc[rows.issued & rows.issue.astype(str).isin(DAYS)].copy()
    assert len(rows)==18 and not rows.duplicated(['issue','name','side']).any()
    return jobs,rows,snaps,terms,ids

def inputs(data,day,name):
    jobs,rows,snaps,terms,ids=data;j=jobs[day]
    pair=rows[(rows.issue.astype(str)==day)&(rows.name==name)].set_index('side')
    rr=pair.loc['accumulator'];i=ids[pd.Timestamp(day),name];snapshot=snaps[i]
    ts=[terms[pair.loc[side,'trade_id']][0] for side in SIDES]
    t=ts[0];assert snapshot[0]==day and snapshot[1]==name and np.isclose(rr.spot,t.original_spot)
    assert (pair.market_id==i).all() and (pair.fit_status=='ok').all()
    for s in ts:
        np.testing.assert_array_equal(s.fixing_times,t.fixing_times);np.testing.assert_array_equal(s.payment_times,t.payment_times)
        np.testing.assert_array_equal(s.payment_indices,t.payment_indices);assert s.notional==100
    curve_days=np.array([0,7,30,90,180,360],float)
    from stochvolmodels.models.basket import extend_forward_curve
    # Extend using the issuance constructor's exact contractual maturity in whole calendar days.
    horizon=(pd.Timestamp(rr.maturity)-pd.Timestamp(day)).days
    d,f=extend_forward_curve(curve_days,np.asarray(snapshot[2]),horizon)
    ratios=np.exp(np.interp(t.fixing_times,d/365,np.log(f)))/t.original_spot
    k=np.array([.8,.9,1.,1.1,1.2])*t.original_spot/f[4]
    iv=np.array([j['quotes'][name]['180'][str(s)]/100 for s in (80,90,100,110,120)])
    rate=snapshot[5];q=snapshot[3]*snapshot[4]
    np.testing.assert_allclose(pair.rate,rate,atol=1e-14)
    np.testing.assert_allclose(pair.fx_vol*pair.equity_fx,q,atol=1e-14)
    np.testing.assert_allclose(snapshot[2][0],t.original_spot)
    return j,ts,pair,k,iv,ratios,np.exp(-rate*t.payment_times[t.payment_indices]),q

