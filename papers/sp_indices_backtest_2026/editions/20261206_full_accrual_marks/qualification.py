"""Check the reconstructed histories against the signed inputs and record exact comparison counts."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_marks import BRIDGE,QUAL,STAGE7,CASE,FEE_BOOK,KEY,sha,write,read
from mark_comparison import frozen_table
from funded_history import FLAGS,NUMBERS,mismatch,numeric_summary

DATA=('candidate_marks.parquet','daily_comparison.parquet','funded_histories.parquet','marks_by_product.csv','mark_exceptions.csv',
      'marks.json','histories.csv','flags.csv','replay.json','frozen.json')

def certify(project,evidence):
    m,r,f=(read(evidence/(name+'.json')) for name in ('marks','replay','frozen'))
    assert f['files_verified']==3362 and r['main_case']==f['series']
    assert r['archived_future_marks_used']==0 and r['fresh_marks']==m['total']['marks']==115135
    prior=read(project/QUAL/'evidence/qualification.json')
    assert r['main_case']==prior['funded']['main_case'] and m['wheel']==prior['wheel']
    assert r['history_sha256']==sha(frozen_table(project,'daily'))
    assert m['source_sha256']==sha(frozen_table(project,'accrual_marks'))
    assert m['candidate_sha256']==sha(evidence/'candidate_marks.parquet')
    assert r['daily_comparison_sha256']==sha(evidence/'daily_comparison.parquet')
    assert r['candidate_daily_sha256']==sha(evidence/'funded_histories.parquet')
    fresh=pd.read_parquet(evidence/'candidate_marks.parquet')
    reference=pd.read_parquet(frozen_table(project,'accrual_marks'))
    reference=reference.loc[reference.live].rename(columns={'fee_strike':'strike'}).set_index(KEY).sort_index()
    fresh=fresh.set_index(KEY).sort_index()
    assert fresh.index.is_unique and fresh.index.equals(reference.index)
    assert fresh['date'].equals(reference['date']) and np.isfinite(fresh[['future','change_bp']]).all().all()
    for subset,stats in [(fresh,m['total'])]+[(fresh.loc[fresh.priority==value],m['cohorts'][label])
            for value,label in ((True,'previously tested endpoints'),(False,'previously archived marks'))]:
        control=reference.loc[subset.index]
        assert stats['marks']==len(subset)
        for field,count_key,gap_key in [('future','pv_differences','max_abs_pv_difference'),('change_bp','grid_differences','max_abs_grid_difference_bp')]:
            diff=subset[field]-control[field]
            assert int(diff.ne(0).sum())==stats[count_key] and float(diff.abs().max())==stats[gap_key]
        assert int(subset.deep.ne(control.deep).sum())==stats['refinement_flag_differences']
    assert set(fresh['side'])=={'accumulator','decumulator'}
    assert fresh.groupby(['side','name']).ngroups==6
    daily=pd.read_parquet(evidence/'daily_comparison.parquet').sort_index()
    control=pd.read_parquet(frozen_table(project,'daily'))
    control=control.loc[(control.composition==r['main_case']['composition'])&(control.basis==r['main_case']['basis'])].set_index(['series','date']).sort_index()
    assert daily.index.is_unique and daily.index.equals(control.index) and len(daily)==37490
    history=pd.read_csv(evidence/'histories.csv').set_index('series')
    flag_counts=pd.read_csv(evidence/'flags.csv').set_index(['series','flag'])
    assert len(flag_counts)==70 and len(history)==10
    for col in FLAGS+NUMBERS:
        assert not mismatch(daily['frozen_'+col],control[col]).any()
        diff=mismatch(daily['candidate_'+col],control[col])
        by_series=diff.groupby(level='series').sum()
        if col in FLAGS:
            assert diff.equals(daily[col+'_mismatch'])
            assert by_series.eq(flag_counts.xs(col,level='flag').mismatches).all()
        else:
            assert by_series.eq(history[col+'_mismatches']).all()
        assert int(diff.sum())==r['compared']['main']['differences_by_column'][col]
    assert r['compared']['all_conventions']['rows']==119968
    inputs=[QUAL+'/verification.json',QUAL+'/evidence/qualification.json',QUAL+'/evidence/funded.json',
        STAGE7+'/qualification.json',STAGE7+'/driver/price_fee.py',FEE_BOOK+'/code/replay_fee.py',
        BRIDGE+'/wheel.json',BRIDGE+'/wheels/'+read(project/BRIDGE/'wheel.json')['wheel'],
        'private/review_stage7_20261206/fee_control.zip',FEE_BOOK+'/manifest.json',
        'replication/whole_paper/frozen_inventory_20261206.json',
        'replication/validation_candidates/20261127/stage5/paired_exhibits/code/cash_books.py',
        'replication/validation_candidates/20261127/stage5/paired_exhibits/inputs/bil_total_return.csv']
    write(evidence/'inputs.json',dict(inputs={k:sha(project/k) for k in inputs}))
    status=m['total']
    q=dict(status='complete',wheel=m['wheel'],main_case=r['main_case'],cohorts=m['cohorts'],
        daily=r['compared']['main'],all_conventions=r['compared']['all_conventions'],
        all_mark_values_exact=status['pv_differences']==0,
        all_mark_diagnostics_exact=status['grid_differences']==0 and status['refinement_flag_differences']==0,
        all_daily_fields_exact=all(x['differing_cells']==0 for x in r['compared'].values()),
        all_supporting_books_exact=all(not any(x['differences_by_column'].values()) for x in r['book_tables'].values()),
        frozen_files_verified=f['files_verified'],evidence_sha256={k:sha(evidence/k) for k in (*DATA,'inputs.json')})
    write(evidence/'qualification.json',q)
    return q

def check(evidence,reviewed,sha):
    q=read(evidence/'qualification.json')
    for k,d in q['evidence_sha256'].items():
        if sha(evidence/k)!=d:raise ValueError('Changed evidence '+k)
    if q!=read(reviewed/'qualification.json'):
        raise ValueError('Candidate evidence differs from the reviewed release')

if __name__=='__main__':certify(*map(Path,sys.argv[1:]))

