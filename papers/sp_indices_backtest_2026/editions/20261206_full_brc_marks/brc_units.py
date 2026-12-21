"""Construct BRC holdings from fresh prices, revalue every uncertified holding, and verify final fixings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_brc import BASE,PAIR,read,write,sha,ro,load_sources

def recovery_jobs(p,db,key,market,risk,fit_key,pos,issued):
    from svm_brc_inputs import NAMES,STRIKES
    gaps=pos[(pos.day<pos.payment)&pos.report_value.isna()]
    coverage=pd.read_csv(p/'replication/accumulator_stage4/input_coverage.csv',parse_dates=['date']).set_index(['date','name'])
    risk_days=pd.DatetimeIndex(sorted(risk))
    held=issued.loc[issued.issued].rename(columns={'day':'issue'})
    with closing(ro(p/BASE/'checkpoints/replay.sqlite3')) as fits:
        for day,group in gaps.groupby('day'):
            date=pd.Timestamp(day);row=market.panel.loc[date].copy()
            marginal=json.loads(fits.execute('select data from fits where key=? and day=?',(fit_key,day)).fetchone()[0])
            cov=coverage.loc[[date]].copy()
            nky=row[[f'NKY_180_{k}' for k in STRIKES]].to_numpy(float)
            cov.at[(date,'NKY'),'smile_ok']=bool(np.isfinite(nky).all() and (nky>0).all())
            cov.at[(date,'NKY'),'fit_status']=marginal['NKY']['status']
            snap=json.loads(db.execute('select data from marks where key=? and day=?',(key,day)).fetchone()[0])['rows']
            original={r['issue']:market.raw.loc[r['issue'],list(NAMES)].to_numpy(float) for r in snap}
            holdings=group[['issue','label']].merge(held,on=['issue','label'],validate='1:1')
            assert len(holdings)==len(group)
            extra=(risk[risk_days[risk_days.searchsorted(date,side='right')-1]],snap,holdings,original)
            yield day,'brc',row,marginal,cov,[],extra

def build(p,pricing,book,workers,through=None):
    if book.is_relative_to(p) or p.is_relative_to(book):raise ValueError('Use a separate candidate output')
    market,dates,notes,risk,sig=load_sources(p)
    assert read(pricing/'strict_identity.json')==sig
    sys.path[:0]=[str(p/PAIR),str(p/'replication')]
    from svm_brc_ledger import run_ledger
    from svm_brc_inputs import read_panel
    from svm_brc_settlements import audit_settlements
    from stage4_recovery import price_day
    from stage4_indices import brc
    book.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect((pricing/'strict.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        keys=db.execute('select distinct key from marks').fetchall()
        assert len(keys)==1
        key=keys[0][0]
        if through:dates=dates[dates<=pd.Timestamp(through)]
        else:
            complete=read(pricing/'strict_complete.json')
            assert complete['key']==key and complete['dates']==len(dates)==3749
            assert complete['identity_sha256']==sha(pricing/'strict_identity.json')
        daily,pos,issued=run_ledger(db,key,dates,set(market.rolls))
        payments,settlements=audit_settlements(market,read_panel(p/'replication/.market_cache/local_closes_lows.csv'),pos,issued)
        if payments.empty:
            payments=payments.astype({'independent_payment':'float64'})
        for name,table in [('brc_daily',daily),('brc_positions',pos),('brc_issues',issued),('brc_payments',payments)]:
            table.to_parquet(book/(name+'.parquet'),index=False)
        gaps=pos[(pos.day<pos.payment)&pos.report_value.isna()]
        results=[];adjustments=[]
        print('Strict pass:',len(pos),'position observations,',int(issued.issued.sum()),'issues,',len(gaps),'recovery requests.',flush=True)
        jobs=recovery_jobs(p,db,key,market,risk,sig['fit_key'],pos,issued)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(day,values,logs) in enumerate(pool.map(price_day,jobs),1):
                if any(v.get('mark') is None for v in values):raise ValueError((day,values))
                results.extend(dict(**v,date=day,method='bridge_reprice') for v in values)
                adjustments.extend(logs)
                if i%25==0:print('Repriced recovery date',i,day,flush=True)
    rec=pd.DataFrame(results,columns=['date','product','issue','status','level','groups_per_block','width_bp','mark','method'])
    assert set(rec.set_index(['date','product','issue']).index)==set(gaps.set_index(['day','label','issue']).index)
    assert len(rec)==len(gaps) and np.isfinite(rec.mark).all() and rec.width_bp.between(0,1).all()
    rec.sort_values(['date','product','issue']).to_parquet(book/'brc_recovery.parquet',index=False)
    pd.DataFrame(adjustments,columns=['date','name','method','max_adjustment_iv_bp','refined_error_iv_bp']).to_csv(book/'recovery_fits.csv',index=False)
    # Established reporting convention reconstructs a missing redemption leg before the coupon accrual.
    _,gross_check=brc(book)
    write(book/'units.json',dict(strict_key=key,closes=len(dates),position_rows=len(pos),payments=settlements,
        issue_opportunities=len(issued),issued=int(issued.issued.sum()),recovered=len(rec),recovery_dates=rec.date.nunique(),
        gross_cash=gross_check,source_sha256={f.name:sha(f) for f in sorted(book.glob('brc_*.parquet'))}))
    print('Finished BRC position and independent settlement checks.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('project','pricing','book'):a.add_argument(k,type=Path)
    a.add_argument('--workers',default=6,type=int);a.add_argument('--through')
    v=a.parse_args();build(v.project.resolve(),v.pricing.resolve(),v.book.resolve(),v.workers,v.through)

