"""Rebuild the adopted books from candidate marks and compare daily NAVs and flags on common keys."""
from pathlib import Path
import shutil
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_marks import CASE,KEY,FEE_BOOK,QUAL,STAGE7,read,write,sha
from mark_comparison import frozen_table

DAILY_KEY=['series','composition','basis','date']
FLAGS=['nky_input_basis','nky_estimated','return_endpoint_has_nky_estimate','funded_contracts_issued_on_estimate',
       'nav_reconstructed','return_uses_recovery','qualified_nky_date']
NUMBERS=['nav','cash','daily_return']

def mismatch(left,right):
    return ~((left.eq(right).fillna(False)) | (left.isna() & right.isna()))

def numeric_summary(a,b,col):
    mask=mismatch(a[col],b[col])
    delta=(a[col]-b[col]).abs()
    return {'different':int(mask.sum()),'missing_mismatches':int((a[col].isna()^b[col].isna()).sum()),
            'maximum':float(delta.max()) if delta.notna().any() else None}

def replay(project,pricing,evidence,out):
    if out.resolve().is_relative_to(project.resolve()):raise ValueError('Choose a separate replay folder')
    out.mkdir(parents=True,exist_ok=False)
    inputs=out/'inputs';inputs.mkdir()
    marks=read(evidence/'marks.json')
    if sha(evidence/'candidate_marks.parquet')!=marks['candidate_sha256']:
        raise ValueError('Candidate mark file digest mismatch')
    source=read(project/STAGE7/'qualification.json')['inputs']['stage6_fee_inputs']
    if sha(pricing/'mapping.pkl')!=source['mapping.pkl']:raise ValueError('Changed market ID map')
    shutil.copyfile(pricing/'mapping.pkl',inputs/'mapping.pkl')
    cols=['trade_id','market_id','fee_strike','residual','change_bp','strike_change_bp','nodes','gross_pv']
    booked=pd.read_parquet(frozen_table(project,'accrual_issues'))
    quotes=booked.loc[booked.issued,cols].rename(columns={'fee_strike':'strike'}).copy()
    quotes['nodes']=quotes.nodes.astype('int64')
    assert quotes.index.is_unique and not quotes.duplicated(KEY[:2]).any() and len(quotes)==1152
    # Only fresh bridge valuations supply future, grid diagnostics and deep-refinement flags to the replay.
    fresh=pd.read_parquet(evidence/'candidate_marks.parquet',columns=KEY+['future','change_bp','deep'])
    with sqlite3.connect(inputs/'fee.sqlite') as db:
        quotes.to_sql('quotes',db,index=False,if_exists='fail')
        fresh.to_sql('marks',db,index=False,if_exists='fail')
    rep=project/'replication';book=project/FEE_BOOK
    cash=rep/'validation_candidates/20261127/stage5/paired_exhibits/code'
    sys.path[:0]=[str(project/STAGE7/'driver'),str(book/'code'),str(cash),str(rep)]
    import replay_fee
    estimated=replay_fee.roots(rep)[CASE]
    replay_fee.roots=lambda unused:{CASE:estimated}
    replay_fee.unit_ledgers(rep,inputs,out)
    needed=pd.read_parquet(inputs/'mark_jobs.parquet')
    assert fresh.set_index(KEY).sort_index().index.equals(needed.set_index(KEY).sort_index().index)
    replay_fee.build(rep,inputs,out)

    candidate=pd.read_parquet(out/CASE/'daily.parquet').set_index(DAILY_KEY).sort_index()
    frozen=pd.read_parquet(frozen_table(project,'daily')).set_index(DAILY_KEY).sort_index()
    assert candidate.index.is_unique and candidate.index.equals(frozen.index) and candidate.columns.equals(frozen.columns)
    assert len(frozen)==119968
    case=read(project/QUAL/'verification.json')['series']
    choose=(case['composition'],case['basis'])
    a,b=(f.xs(choose,level=['composition','basis']).sort_index() for f in (candidate,frozen))
    prior=read(project/QUAL/'evidence/funded.json')
    assert len(a)==prior['main_rows']==37490 and set(prior['flags'])<=set(FLAGS)
    prior_nav=a.nav.groupby(level='series').shift()
    prior_flag=a.nav_reconstructed.groupby(level='series').shift(fill_value=False)
    recovered=(a.nav_reconstructed|prior_flag).astype('boolean').where(prior_nav.notna())
    accounting={
        'nav_equals_cash_plus_positions':int(mismatch(a.nav,a.cash+a.position_value).sum()),
        'returns_from_consecutive_navs':int(mismatch(a.daily_return,a.nav/prior_nav-1).sum()),
        'reconstruction_from_funded_units':int(mismatch(a.nav_reconstructed,a.reconstructed_units.gt(0)).sum()),
        'recovery_from_return_endpoints':int(mismatch(a.return_uses_recovery,recovered).sum())}
    if any(accounting.values()):raise ValueError(f'Funded accounting identity failed {accounting}')
    reports=[];per_flag=[];phase={}
    main_gaps=pd.DataFrame(index=a.index)
    for col in NUMBERS+FLAGS:
        main_gaps['candidate_'+col]=a[col]
        main_gaps['frozen_'+col]=b[col]
        if col in NUMBERS:main_gaps[col+'_difference']=a[col]-b[col]
        else:main_gaps[col+'_mismatch']=mismatch(a[col],b[col])
    main_gaps.to_parquet(evidence/'daily_comparison.parquet')
    for series in a.index.unique('series'):
        new,old=(f.xs(series,level='series') for f in (a,b))
        assert len(new)==prior['sessions']==3749
        row=dict(series=series,closes=len(new),terminal_candidate_nav=float(new.nav.iloc[-1]),
                 terminal_frozen_nav=float(old.nav.iloc[-1]))
        for col in ('nky_estimated','nav_reconstructed','return_uses_recovery'):
            row['candidate_'+col+'_closes']=int(new[col].fillna(False).sum())
            row['frozen_'+col+'_closes']=int(old[col].fillna(False).sum())
        for col in NUMBERS:
            stat=numeric_summary(new,old,col)
            row[col+'_mismatches']=stat['different'];row['max_abs_'+col+'_difference']=stat['maximum']
        flags_here=pd.DataFrame({col:mismatch(new[col],old[col]) for col in FLAGS})
        row['days_with_flag_mismatch']=int(flags_here.any(axis=1).sum())
        reports.append(row)
        for col in FLAGS:per_flag.append(dict(series=series,flag=col,closes=len(new),
            frozen_missing=int(old[col].isna().sum()),candidate_missing=int(new[col].isna().sum()),
            mismatches=int(flags_here[col].sum())))
    pd.DataFrame(reports).to_csv(evidence/'histories.csv',index=False)
    pd.DataFrame(per_flag).to_csv(evidence/'flags.csv',index=False)
    for label,(new,old) in [('main',(a,b)),('all_conventions',(candidate,frozen))]:
        differences={col:int(mismatch(new[col],old[col]).sum()) for col in new}
        phase[label]=dict(rows=len(new),columns=len(new.columns),differences_by_column=differences,
            differing_cells=sum(differences.values()),numerical={col:numeric_summary(new,old,col) for col in NUMBERS},
            differing_flag_days=int(pd.DataFrame({col:mismatch(new[col],old[col]) for col in FLAGS}).any(axis=1).sum()))
    supplemental={}
    for stem in ('accrual_issues','accrual_payments','accrual_marks','brc_issues','rolls'):
        new,old=pd.read_parquet(out/CASE/(stem+'.parquet')),pd.read_parquet(frozen_table(project,stem))
        assert new.shape==old.shape and new.columns.equals(old.columns)
        supplemental[stem]=dict(rows=len(new),columns=len(new.columns),differences_by_column={
            col:int(mismatch(new[col],old[col]).sum()) for col in new})
    shutil.copyfile(out/CASE/'daily.parquet',evidence/'funded_histories.parquet')
    receipt=dict(main_case=case,closes=prior['sessions'],series=len(reports),funded_strikes=len(quotes),
        dates=prior['dates'],flags=FLAGS,fresh_marks=len(fresh),archived_future_marks_used=0,
        compared=phase,accounting_mismatches=accounting,book_tables=supplemental,history_sha256=sha(frozen_table(project,'daily')),
        candidate_daily_sha256=sha(out/CASE/'daily.parquet'),daily_comparison_sha256=sha(evidence/'daily_comparison.parquet'))
    write(evidence/'replay.json',receipt)
    print('Replayed',len(fresh),'fresh marks and compared',len(a),'main-case rows.',flush=True)
    return receipt

if __name__=='__main__':replay(*map(Path,sys.argv[1:]))

