"""Rebuild the estimated-six-month fee and cash books with candidate quotes and scoped marks."""
import shutil
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired import read,sha,write


def open_readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)


def combine_prices(project,control,candidate,work):
    """Take every new quote and endpoint mark. Restore the other certified daily marks."""
    stage=project/'editions/20261206_review_stage7'
    prior=read(stage/'qualification.json')
    for name,digest in prior['inputs']['stage6_fee_inputs'].items():
        if sha(control/name)!=digest:
            raise ValueError('Fee control differs at '+name)
    identity=read(candidate/'wheel.json')
    wheel=read(project/'editions/20261206_upper_bridge/wheel.json')
    assert identity['wheel_sha256']==wheel['sha256']
    counts={}
    with open_readonly(candidate/'fee.sqlite') as trial,open_readonly(control/'fee.sqlite') as reference,sqlite3.connect(work/'fee.sqlite') as db:
        for table,keys,jobs in [('quotes',['trade_id','market_id'],'quote_jobs.parquet'),
                                ('marks',['trade_id','market_id','strike'],'mark_jobs.parquet')]:
            a,b=(pd.read_sql_query('select * from '+table,conn).set_index(keys).sort_index()
                 for conn in (trial,reference))
            required=pd.read_parquet(control/jobs)
            if table=='marks':required=required[required.priority]
            assert a.index.is_unique and b.index.is_unique and a.index.equals(required.set_index(keys).sort_index().index)
            pd.testing.assert_frame_equal(a,b.loc[a.index],check_exact=True)
            untouched=b.loc[~b.index.isin(a.index)]
            merged=pd.concat([a,untouched]).sort_index()
            pd.testing.assert_frame_equal(merged,b,check_exact=True)
            merged.reset_index().to_sql(table,db,index=False,if_exists='fail')
            counts[table]={'fresh':len(a),'archived':len(untouched),'total':len(merged)}
    assert counts['quotes']['fresh']==1466 and counts['marks']['fresh']==243
    assert counts['quotes']['archived']==0
    shutil.copyfile(control/'mapping.pkl',work/'mapping.pkl')
    return counts


def replay(project,control,candidate,out):
    out.mkdir(parents=True,exist_ok=False)
    work=out/'inputs';work.mkdir()
    counts=combine_prices(project,control,candidate,work)
    rep=project/'replication'
    published=rep/'validation_candidates/20261203/embedded_fee_2pct'
    cashcode=rep/'validation_candidates/20261127/stage5/paired_exhibits/code'
    sys.path[:0]=[str(project/'editions/20261206_review_stage7/driver'),str(published/'code'),str(cashcode),str(rep)]
    import replay_fee
    case='estimated_6m'
    source=replay_fee.roots(rep)[case]
    replay_fee.roots=lambda unused:{case:source}
    replay_fee.unit_ledgers(rep,work,out)
    replay_fee.build(rep,work,out)
    manifest=read(published/'manifest.json')['output_sha256']
    table_counts={}
    for stem in ('accrual_issues','accrual_payments','accrual_marks','brc_issues','daily','rolls'):
        base=published/case/(stem+'.parquet')
        assert sha(base)==manifest[case+'/'+base.name]
        a,b=(pd.read_parquet(f) for f in (out/case/base.name,base))
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        table_counts[stem]=dict(rows=len(a),columns=len(a.columns),control_sha256=sha(base))
    panel=pd.read_parquet(out/case/'daily.parquet')
    main=panel[(panel.basis=='cash_backed')&(panel.composition=='individual')].copy()
    assert not main.duplicated(['date','series']).any()
    assert len(main)==37490 and main.date.nunique()==3749 and main.series.nunique()==10
    flags=read(project/'editions/20261206_upper_bridge/verification.json')['flags']
    assert set(flags)<=set(main.columns) and not main.qualified_nky_date.any()
    issue_book=pd.read_parquet(out/case/'accrual_issues.parquet')
    marks_book=pd.read_parquet(out/case/'accrual_marks.parquet')
    used=(marks_book.loc[marks_book.live,['trade_id','market_id','fee_strike']]
          .rename(columns={'fee_strike':'strike'}).drop_duplicates())
    with open_readonly(candidate/'fee.sqlite') as trial:
        fresh=pd.read_sql_query('select trade_id,market_id,strike from marks',trial)
    used_fresh=len(used.merge(fresh,on=list(used),validate='1:1'))
    used_prices=dict(issued_strikes=int(issue_book.issued.sum()),fresh_marks=used_fresh,
                     retained_marks=len(used)-used_fresh,distinct_live_marks=len(used))
    rows=[]
    for name,book in main.groupby('series',sort=True):
        book=book.sort_values('date')
        last=book.iloc[-1]
        assert len(book)==3749 and book.nav.notna().all()
        rows.append(dict(series=name,closes=len(book),terminal_nav=last.nav,terminal_cash=last.cash,
                max_abs_nav_difference=0.,max_abs_cash_difference=0.,max_abs_return_difference=0.,
                estimate_closes=int(book.nky_estimated.sum()),reconstructed_closes=int(book.nav_reconstructed.sum()),
                recovered_returns=int(book.return_uses_recovery.sum())))
    pd.DataFrame(rows).to_csv(out/'histories.csv',index=False)
    result=dict(status='pass',prices=counts,tables=table_counts,dates=[str(main.date.min().date()),str(main.date.max().date())],
        main_case=read(project/'editions/20261206_upper_bridge/verification.json')['series'],
        sessions=3749,main_rows=len(main),series=10,all_variant_daily_rows=len(panel),flags=flags,estimated_case_prices=used_prices,
        max_abs_nav_difference=0.,max_abs_return_difference=0.,max_abs_cash_difference=0.)
    write(out/'funded.json',result)
    print('Exact funded history comparison:',result['main_rows'],'primary observations;',len(panel),'across all conventions.')
if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))

