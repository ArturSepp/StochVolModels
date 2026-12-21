"""Reconcile published row counts, numerical differences, and the independent estimate and recovery flags."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_brc import sha,read,write,BASE,BOOK,R21
from funded_brc import mismatch,DAILY_FLAGS,LABELS
FILES=('results.json','units.json','strict_identity.json','frozen.json','by_index.csv','flags.csv',
       'coupon_target_pilot.csv','recovery_fits.csv','funded.json','issue_coupons.parquet','position_marks.parquet',
       'settlements.parquet','recovery_marks.parquet','brc_daily_comparison.parquet','funded_histories.parquet','inputs.json')

def certify(p,ev):
    r=read(ev/'results.json');sig=read(ev/'strict_identity.json');f=read(ev/'frozen.json')
    totals=pd.read_csv(ev/'by_index.csv').set_index('series')
    a=pd.read_parquet(ev/'issue_coupons.parquet');v=pd.read_parquet(ev/'position_marks.parquet')
    daily=pd.read_parquet(ev/'brc_daily_comparison.parquet')
    rec=pd.read_parquet(ev/'recovery_marks.parquet');pay=pd.read_parquet(ev/'settlements.parquet')
    h=pd.read_parquet(ev/'funded_histories.parquet')
    orig=pd.read_parquet(p/BOOK/'daily.parquet')
    keys=['series','composition','basis','date']
    h,orig=(df.set_index(keys).sort_index() for df in (h,orig))
    assert h.index.is_unique and h.index.equals(orig.index) and len(h)==119968
    allgaps={c:int(mismatch(h[c],orig[c]).sum()) for c in h}
    assert allgaps==r['all_conventions']['differences_by_column']
    assert len(a)==r['issue_attempts']==772 and len(v)==r['positions']==172032 and len(pay)==r['payment_rows']==712
    assert a.index.is_unique and v.index.is_unique and daily.index.is_unique and pay.index.is_unique
    assert v.candidate_fee_value.notna().all() and len(rec)==r['recovered']==int(v.candidate_unit_reconstructed.sum())
    assert np.array_equal(a.candidate_issued,a.candidate_fee_coupon.notna()) and int(a.candidate_issued.sum())==r['issued']
    assert len(daily)==r['brc_rows']==14996 and set(totals.index)==set(LABELS) and len(rec.index.unique('date'))==r['recovery_dates']
    for k,col in [('fee_value','max_mark_gap_per_100'),('fee_contractual_pv',None),('unit_redemption',None)]:
        d=v['candidate_'+k]-v['frozen_'+k]
        assert d.equals(v[k+'_difference'])
        if col:np.testing.assert_allclose(100*d.abs().groupby(level='series').max().sort_index(),totals[col].sort_index(),rtol=1e-13,atol=1e-15)
    for col in DAILY_FLAGS+['nav','cash','daily_return']:
        for side,frame in [('candidate',h),('frozen',orig)]:
            ref=frame.xs(('individual','cash_backed'),level=['composition','basis'])[col].reindex(daily.index)
            assert not mismatch(daily[side+'_'+col],ref).any(),col
    cash=read(ev/'funded.json')
    assert not any(cash['accounting_mismatches'].values())
    pilot=pd.read_csv(ev/'coupon_target_pilot.csv')
    assert len(pilot)==12 and pilot.absolute_error_per_100.max()<2e-10
    assert sig['wheel']==r['wheel'] and f['files_verified']==3362 and f['series']==r['main_case']
    inputs=sig['inputs']|r['source_sha256']
    for k,d in inputs.items():assert sha(p/k)==d
    write(ev/'inputs.json',dict(inputs=inputs))
    exact={k:not any(r[k].values()) for k in ('issue_differences','position_differences','payment_differences','recovery_differences','strict_differences')}
    q=dict(status='complete',wheel=sig['wheel'],main_case=r['main_case'],issue_attempts=len(a),issued=r['issued'],
        positions=len(v),recovered=len(rec),settlements=len(pay),pilot=len(pilot),days=3749,brc_rows=len(daily),
        main_rows=r['all_main']['rows'],all_rows=len(h),exact=exact,
        all_main_fields_exact=r['all_main']['differing_cells']==0,all_funded_fields_exact=not any(allgaps.values()),
        frozen_files=f['files_verified'],max_coupon_gap_bp=float(totals.max_coupon_gap_bp.max()),
        max_mark_gap_per_100=float(totals.max_mark_gap_per_100.max()),max_brc_nav_gap=float(totals.max_nav_gap.max()),
        brc_flag_mismatch_rows=int(totals.flag_rows_changed.sum()),evidence_sha256={k:sha(ev/k) for k in FILES})
    write(ev/'qualification.json',q)
    return q

def check(evidence,reviewed,sha):
    q=read(evidence/'qualification.json')
    for k,d in q['evidence_sha256'].items():
        if sha(evidence/k)!=d:raise ValueError('Evidence hash mismatch '+k)
    if q!=read(reviewed/'qualification.json'):raise ValueError('Evidence differs from the reviewed BRC comparison')
if __name__=='__main__':certify(*map(Path,sys.argv[1:]))

