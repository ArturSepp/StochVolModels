"""Replay the adopted funded indices and compare both coupon and position books at identical keys."""
import json
import shutil
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_brc import BASE,BOOK,R21,PAIR,sha,read,write

LABELS=['low_60','medium_70','high_80','maturity_70']
DAILY_FLAGS=['nky_input_basis','nky_estimated','qualified_nky_date','return_endpoint_has_nky_estimate',
             'funded_contracts_issued_on_estimate','nav_reconstructed','return_uses_recovery']
def mismatch(a,b):
    return ~(a.eq(b).fillna(False)|(a.isna()&b.isna()))
def align(a,b,keys):
    a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
    if not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index):
        raise ValueError('Candidate and frozen key coverage differs for '+str(keys))
    return a,b
def gap(a,b):
    return float((a-b).abs().max()) if a.notna().any() else None
def compare(a,b,fields):
    return {k:int(mismatch(a[k],b[k]).sum()) for k in fields}

def run(p,pricing,book,work,ev):
    if work.is_relative_to(p) or ev.is_relative_to(p):raise ValueError('Use a separate output folder')
    work.mkdir(parents=True,exist_ok=False);ev.mkdir(parents=True,exist_ok=True)
    rep=p/'replication';control=p/BASE
    verified=read(p/R21/'evidence/qualification.json')
    assert verified['all_daily_fields_exact'] and verified['all_mark_values_exact']
    for k in ['candidate_marks.parquet','marks.json','funded_histories.parquet']:
        assert sha(p/R21/'evidence'/k)==verified['evidence_sha256'][k]
    assert sha(p/BOOK/'daily.parquet')==sha(p/R21/'evidence/funded_histories.parquet')
    full=read(book/'units.json');assert full['closes']==3749
    for name,d in full['source_sha256'].items():assert sha(book/name)==d
    # Apply the same embedded fee to a freshly repriced gross coupon and its daily carrying value.
    sys.path[:0]=[str(p/'editions/20261206_review_stage7/driver'),str((p/BOOK).parent/'code'),
                  str(rep/'validation_candidates/20261127/stage5/paired_exhibits/code'),str(rep),str(p/R21)]
    import replay_fee
    from funded_history import replay
    fresh_units=replay_fee.unit_brc
    fresh_out=work/'new';reference=work/'reference';fresh_out.mkdir();reference.mkdir()
    q,pay,v=fresh_units(book,fresh_out);oq,opay,ov=fresh_units(control,reference)
    assert sha(p/BOOK/'brc_issues.parquet')==read(p/'editions/20261206_bridge_qualification/evidence/funded.json')['tables']['brc_issues']['control_sha256']
    pd.testing.assert_frame_equal(oq,pd.read_parquet(p/BOOK/'brc_issues.parquet'),check_exact=True)
    qa,qb=align(q,oq,['label','day']);pa,pb=align(pay,opay,['series','day','issue'])
    va,vb=align(v,ov,['series','date','issue'])
    strict,oldstrict=align(pd.read_parquet(book/'brc_positions.parquet'),pd.read_parquet(control/'brc_positions.parquet'),['label','day','issue'])
    rs,os=align(pd.read_parquet(book/'brc_recovery.parquet'),pd.read_parquet(control/'brc_recovery.parquet'),['product','date','issue'])
    # Keep the original arbitrary face and its current index carrying convention distinct from contractual PV.
    for x in (va,vb):x['fee_contractual_pv']=x.unit_redemption+x.discount*x.fee_coupon
    for x in (qa,qb):x['issue_value']=x.initial_redemption+x.discount*x.fee_coupon
    residual=float((qa.loc[qa.issued,'issue_value']-.98).abs().max())
    assert residual<1e-12 and pa.observed_redemption.notna().all()
    qfields=['status','issued','coupon','fee_coupon','initial_redemption','discount','coupon_se','width_bp']
    vfields=['status','touch','refinement','se','width_bp','unit_reconstructed','unit_redemption','unit_pv','fee_value','fee_contractual_pv']
    def side_by_side(left,right,fields,numbers):
        df=left[fields].add_prefix('candidate_').join(right[fields].add_prefix('frozen_'),validate='1:1')
        for k in numbers:df[k+'_difference']=left[k]-right[k]
        return df
    side_by_side(qa,qb,qfields,['fee_coupon','initial_redemption']).to_parquet(ev/'issue_coupons.parquet')
    side_by_side(va,vb,vfields,['fee_value','unit_redemption','fee_contractual_pv']).to_parquet(ev/'position_marks.parquet')
    side_by_side(pa,pb,['coupon','observed_redemption','payout'],['payout']).to_parquet(ev/'settlements.parquet')
    rs=rs.join(os[['mark','method']].rename(columns={'mark':'frozen_mark','method':'frozen_method'}))
    rs['mark_difference']=rs.mark-rs.frozen_mark
    rs.to_parquet(ev/'recovery_marks.parquet')
    # The previously qualified six accruals use their bridge valuations. Supply only newly built BRC books.
    harness=work/'accrual';harness.mkdir()
    with zipfile.ZipFile(p/'private/review_stage7_20261206/fee_control.zip') as src:
        with src.open('mapping.pkl') as source,(harness/'mapping.pkl').open('wb') as dst:shutil.copyfileobj(source,dst)
    audit=work/'funded-evidence';audit.mkdir()
    for name in ('candidate_marks.parquet','marks.json'):shutil.copyfile(p/R21/'evidence'/name,audit/name)
    replay_fee.unit_brc=lambda source,dest:fresh_units(book,dest)
    try:receipt=replay(p,harness,audit,work/'funded')
    finally:replay_fee.unit_brc=fresh_units
    hist=pd.read_parquet(audit/'funded_histories.parquet')
    shutil.copyfile(audit/'funded_histories.parquet',ev/'funded_histories.parquet')
    hist=hist[(hist.basis=='cash_backed')&(hist.composition=='individual')]
    all_daily=pd.read_parquet(audit/'daily_comparison.parquet')
    brc_daily=all_daily[all_daily.index.get_level_values('series').isin(LABELS)]
    brc_daily.to_parquet(ev/'brc_daily_comparison.parquet')
    by=[];lineage=pd.read_csv(control/'smile_lineage.csv',index_col='date',parse_dates=['date'])
    for label in LABELS:
        c,f=qa.xs(label),qb.xs(label);a,b=va.xs(label),vb.xs(label)
        daily=brc_daily.xs(label);new=hist[hist.series==label].set_index('date').sort_index()
        estimates=lineage.loc[new.index,'nky_estimated']
        held=c[c.issued].copy()
        originated=pd.to_datetime(held.index)
        used=estimates.reindex(originated).to_numpy(dtype=bool)
        endings=pd.to_datetime(held.payment).to_numpy()[used]
        counts=np.searchsorted(np.sort(originated.to_numpy()[used]),new.index,side='right')-np.searchsorted(np.sort(endings),new.index,side='right')
        expected=(estimates|estimates.shift(fill_value=False)).astype('boolean').where(new.daily_return.notna())
        assert np.array_equal(new.funded_contracts_issued_on_estimate,counts)
        assert not mismatch(new.nky_input_basis,lineage.loc[new.index,'nky_input_basis']).any()
        assert not mismatch(new.nky_estimated,estimates).any() and not mismatch(new.return_endpoint_has_nky_estimate,expected).any()
        assert not new.qualified_nky_date.any()
        assert np.array_equal(new.nav_reconstructed,a.unit_reconstructed.groupby('date').any().reindex(new.index.strftime('%Y-%m-%d'),fill_value=False))
        delta_counts={field:int(daily[field+'_mismatch'].sum()) for field in DAILY_FLAGS}
        by.append(dict(series=label,opportunities=len(c),issued=int(c.issued.sum()),skipped=int((~c.issued).sum()),
            max_coupon_gap_bp=gap(c.fee_coupon,f.fee_coupon)*10000,coupon_differences=int(mismatch(c.fee_coupon,f.fee_coupon).sum()),
            position_marks=len(a),reconstructed_positions=int(a.unit_reconstructed.sum()),settlements=len(pa.xs(label)),
            max_mark_gap_per_100=gap(a.fee_value,b.fee_value)*100,mark_differences=int(mismatch(a.fee_value,b.fee_value).sum()),
            closes=len(daily),max_nav_gap=float(daily.nav_difference.abs().max()),max_return_gap_bp=float(daily.daily_return_difference.abs().max()*10000),
            max_cash_gap=float(daily.cash_difference.abs().max()),nav_differences=int(mismatch(daily.candidate_nav,daily.frozen_nav).sum()),
            flag_rows_changed=int(daily[[k+'_mismatch' for k in DAILY_FLAGS]].any(axis=1).sum()),estimated_closes=int(estimates.sum()),
            reconstructed_closes=int(new.nav_reconstructed.sum()),terminal_nav=float(new.nav.iloc[-1]),**delta_counts))
    pd.DataFrame(by).to_csv(ev/'by_index.csv',index=False)
    shutil.copyfile(audit/'flags.csv',ev/'flags.csv')
    shutil.copyfile(book/'recovery_fits.csv',ev/'recovery_fits.csv')
    shutil.copyfile(audit/'replay.json',ev/'funded.json')
    shutil.copyfile(pricing/'strict_identity.json',ev/'strict_identity.json')
    shutil.copyfile(book/'units.json',ev/'units.json')
    purchase=compare(qa,qb,qfields)
    result=dict(status='complete',wheel=verified['wheel'],main_case=receipt['main_case'],dates=receipt['dates'],
        paths=4096,seed=481,issue_attempts=len(qa),issued=int(qa.issued.sum()),issue_differences=purchase,
        skipped_dates=sorted(set(qa[~qa.issued].index.get_level_values('day'))),
        skipped_status={str(k):int(v) for k,v in qa.loc[~qa.issued,'status'].value_counts().items()},
        issue_98_target_max_residual=residual,positions=len(va),position_differences=compare(va,vb,vfields),
        payment_rows=len(pa),payment_differences=compare(pa,pb,['coupon','observed_redemption','payout']),
        all_strict_position_rows=len(strict),strict_differences=compare(strict,oldstrict,['touch','status','redemption_pv','report_value','se','width_bp','refinement']),
        recovered=len(rs),recovery_differences=compare(rs,os,['mark','level','groups_per_block','width_bp']),
        recovery_dates=full['recovery_dates'],brc_rows=len(brc_daily),all_main=receipt['compared']['main'],
        all_conventions=receipt['compared']['all_conventions'],source_sha256={f.relative_to(p).as_posix():sha(f) for f in
        [control/(n+'.parquet') for n in ('brc_issues','brc_positions','brc_position_values','brc_recovery','brc_payments')]+[
            control/'smile_lineage.csv',p/BOOK/'daily.parquet',p/BOOK/'brc_issues.parquet',(p/BOOK).parent/'code/replay_fee.py',
            p/PAIR/'stage4_indices.py',rep/'svm_brc_settlements.py',rep/'validation_candidates/20261127/stage5/paired_exhibits/code/cash_books.py',
            rep/'validation_candidates/20261127/stage5/paired_exhibits/inputs/bil_total_return.csv',p/R21/'evidence/candidate_marks.parquet']})
    write(ev/'results.json',result)
    print('Compared',len(qa),'coupon opportunities,',len(va),'position marks and',len(brc_daily),'BRC closes.',flush=True)
if __name__=='__main__':run(*map(lambda a:Path(a).resolve(),sys.argv[1:]))

