"""Compare candidate valuations with the frozen input book by trade, market and contractual strike."""
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_marks import CASE,KEY,FEE_BOOK,BRIDGE,QUAL,STAGE7,read,write,sha

def readonly(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)

def frozen_table(project,stem):
    path=project/FEE_BOOK/CASE/(stem+'.parquet')
    expected=read(project/QUAL/'evidence/funded.json')['tables'][stem]['control_sha256']
    if sha(path)!=expected:
        raise ValueError('Frozen '+stem+' digest differs from the signed main case')
    return path

def compare_marks(project,work,evidence):
    evidence.mkdir(parents=True,exist_ok=True)
    identity=read(work/'run_identity.json')
    assert identity['jobs_sha256']==sha(work/'mark_jobs.parquet')
    assert identity['wheel']==read(project/QUAL/'evidence/qualification.json')['wheel']
    assert identity['pricing_driver_sha256']==sha(project/STAGE7/'driver/price_fee.py')
    assert sha(work/'market.pkl')==identity['market_sha256']
    jobs=pd.read_parquet(work/'mark_jobs.parquet')
    with readonly(work/'fee.sqlite') as db:
        sig=read_signature(db)
        assert sig['wheel']==identity['wheel'] and sig['terms_and_surfaces']==identity['market_sha256']
        assert sig['quotes']==sha(work/'quote_jobs.parquet') and sig['fee']==.02
        candidate=pd.read_sql_query('select trade_id,market_id,strike,future,change_bp,deep from marks',db)
    candidate=candidate.merge(jobs,on=KEY,validate='1:1',how='outer',indicator=True)
    if not candidate.pop('_merge').eq('both').all() or len(candidate)!=identity['jobs']:
        raise ValueError('Incomplete or unexpected candidate mark keys')
    assert np.isfinite(candidate[['future','change_bp']]).all().all() and candidate.deep.isin([0,1]).all()
    candidate=candidate.sort_values(KEY).reset_index(drop=True)

    originals=pd.read_parquet(frozen_table(project,'accrual_marks'),
        columns=['trade_id','date','live','market_id','fee_strike','future','change_bp','deep'])
    originals=originals.loc[originals.live].drop(columns='live').rename(columns={'fee_strike':'strike'})
    assert originals[KEY].drop_duplicates().shape[0]==len(originals)==len(candidate)
    joined=candidate.merge(originals,on=KEY,how='outer',validate='1:1',suffixes=('','_frozen'),indicator=True)
    assert joined.pop('_merge').eq('both').all()
    trades=pd.read_parquet(frozen_table(project,'accrual_issues'),columns=['trade_id','name','side','issued'])
    joined=joined.merge(trades.loc[trades.issued,['trade_id','name','side']],on='trade_id',validate='m:1',how='left')
    assert joined[['date','name','side','future_frozen','change_bp_frozen','deep_frozen']].notna().all().all()
    joined['cohort']=np.where(joined.priority,'previously tested endpoints','previously archived marks')
    joined['pv_difference']=joined.future-joined.future_frozen
    joined['grid_difference_bp']=joined.change_bp-joined.change_bp_frozen
    joined['deep_mismatch']=joined.deep.ne(joined.deep_frozen)
    joined[['date',*KEY,'side','name','priority','future','change_bp','deep']].sort_values(KEY).to_parquet(
        evidence/'candidate_marks.parquet',index=False)
    def metrics(group):
        return dict(marks=len(group),pv_differences=int(group.pv_difference.ne(0).sum()),
            max_abs_pv_difference=float(group.pv_difference.abs().max()),
            grid_differences=int(group.grid_difference_bp.ne(0).sum()),
            max_abs_grid_difference_bp=float(group.grid_difference_bp.abs().max()),
            refinement_flag_differences=int(group.deep_mismatch.sum()),extra_refinements=int(group.deep.sum()),
            max_candidate_grid_change_bp=float(group.change_bp.abs().max()))
    cohorts={label:metrics(group) for label,group in joined.groupby('cohort')}
    summary=[]
    for (cohort,side,name),group in joined.groupby(['cohort','side','name']):
        summary.append(dict(cohort=cohort,product=side,underlying=name,**metrics(group)))
    pd.DataFrame(summary).to_csv(evidence/'marks_by_product.csv',index=False)
    keys=joined[['date',*KEY,'side','name','cohort','future','future_frozen','pv_difference',
                 'change_bp','change_bp_frozen','grid_difference_bp','deep','deep_frozen','deep_mismatch']]
    keys.loc[(keys.pv_difference!=0)|(keys.grid_difference_bp!=0)|keys.deep_mismatch].to_csv(
        evidence/'mark_exceptions.csv',index=False)
    all_metrics=metrics(joined)
    if len(joined)!=115135 or cohorts['previously archived marks']['marks']!=114943 or cohorts['previously tested endpoints']['marks']!=192:
        raise ValueError('Unexpected mark coverage')
    receipt=dict(status='complete',wheel=identity['wheel'],key=KEY,cohorts=cohorts,total=all_metrics,
          source_sha256=identity['frozen_mark_file_sha256'],issue_count=joined.trade_id.nunique(),
          first_mark=str(joined.date.min().date()),last_mark=str(joined.date.max().date()),
          candidate_sha256=sha(evidence/'candidate_marks.parquet'),run_identity=identity)
    write(evidence/'marks.json',receipt)
    return receipt

def read_signature(db):
    import json
    row=db.execute('select signature from identity where id=1').fetchone()
    if row is None:raise ValueError('Missing candidate checkpoint provenance')
    return json.loads(row[0])

if __name__=='__main__':compare_marks(*map(Path,sys.argv[1:]))

