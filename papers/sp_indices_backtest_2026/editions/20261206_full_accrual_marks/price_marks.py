"""Reprice every live estimated-six-month accrual mark at the approved contractual strike."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import zipfile

import pandas as pd

CASE='estimated_6m'
KEY=['trade_id','market_id','strike']
FEE_BOOK='replication/validation_candidates/20261203/embedded_fee_2pct'
BRIDGE='editions/20261206_upper_bridge'
QUAL='editions/20261206_bridge_qualification'
STAGE7='editions/20261206_review_stage7'

def sha(path):
    with path.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(path,data):
    dest=path.with_suffix(path.suffix+'.tmp')
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
    dest.replace(path)

def prepare(project,work):
    if work.is_relative_to(project) or project.is_relative_to(work):
        raise ValueError('Use a separate output folder')
    work.mkdir(parents=True,exist_ok=True)
    stage=project/STAGE7
    prior=read(project/QUAL/'evidence/qualification.json')
    sys.path.insert(0,str(project/'replication'))
    from accumulator_inputs import verify_wheel
    wheel=project/BRIDGE/'wheels'/read(project/BRIDGE/'wheel.json')['wheel']
    identity=verify_wheel(wheel,installed=True)
    assert identity==prior['wheel'] and prior['status']=='pass'
    archive=project/'private/review_stage7_20261206/fee_control.zip'
    assert sha(archive)==read(stage/'private_files.json')[archive.name]
    names=('market.pkl','mapping.pkl','quote_jobs.parquet','mark_jobs.parquet')
    expected=read(stage/'qualification.json')['inputs']['stage6_fee_inputs']
    with zipfile.ZipFile(archive) as src:
        for name in names:
            dst=work/('all_mark_jobs.parquet' if name=='mark_jobs.parquet' else name)
            if not dst.exists():
                tmp=dst.with_suffix(dst.suffix+'.tmp')
                with src.open(name) as content,tmp.open('wb') as buf:shutil.copyfileobj(content,buf)
                tmp.replace(dst)
            assert sha(dst)==expected[name]
    book=project/FEE_BOOK
    existing=book/CASE/'accrual_marks.parquet'
    assert sha(existing)==read(book/'manifest.json')['output_sha256'][CASE+'/'+existing.name]
    # The job extractor reads identifiers and live status only. mark_job receives no archived PV.
    keys=pd.read_parquet(existing,columns=['trade_id','market_id','fee_strike','live'])
    keys=keys.loc[keys.live,['trade_id','market_id','fee_strike']].rename(columns={'fee_strike':'strike'}).drop_duplicates()
    source=pd.read_parquet(work/'all_mark_jobs.parquet')
    jobs=keys.merge(source[KEY+['priority']],on=KEY,how='left',validate='1:1')
    jobs=jobs.sort_values(['market_id','trade_id','strike']).reset_index(drop=True)
    scope=prior['funded']['estimated_case_prices']
    assert jobs.priority.notna().all() and not jobs.duplicated(KEY).any()
    assert (len(jobs),int(jobs.priority.sum()),int((~jobs.priority).sum()))==(
        scope['distinct_live_marks'],scope['fresh_marks'],scope['retained_marks'])
    path=work/'mark_jobs.parquet'
    if path.exists():pd.testing.assert_frame_equal(pd.read_parquet(path),jobs,check_exact=True)
    else:
        temp=work/'mark_jobs.pending.parquet';jobs.to_parquet(temp,index=False);temp.replace(path)
    manifest=dict(wheel=identity,scenario=CASE,jobs=len(jobs),previous_endpoints=int(jobs.priority.sum()),
        remaining=int((~jobs.priority).sum()),jobs_sha256=sha(path),market_sha256=sha(work/'market.pkl'),
        frozen_mark_file_sha256=sha(existing),preceding_qualification_sha256=sha(project/QUAL/'evidence/qualification.json'),
        pricing_driver_sha256=sha(stage/'driver/price_fee.py'))
    if (work/'run_identity.json').exists():
        assert read(work/'run_identity.json')==manifest
    else:
        assert not (work/'fee.sqlite').exists()
        write(work/'run_identity.json',manifest)
    write(work/'wheel.json',identity)
    return manifest

def run(project,work,workers):
    identity=prepare(project,work)
    print('Verified input universe',identity,flush=True)
    sys.path.insert(0,str(project/STAGE7/'driver'))
    import price_fee
    price_fee.run_jobs(work,'marks',workers)
    with sqlite3.connect((work/'fee.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        priced=pd.read_sql_query('select trade_id,market_id,strike from marks',db)
    jobs=pd.read_parquet(work/'mark_jobs.parquet')
    assert priced.set_index(KEY).sort_index().index.equals(jobs.set_index(KEY).sort_index().index)
    print('All',len(priced),'candidate marks certified.',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('project',type=Path);ap.add_argument('work',type=Path)
    ap.add_argument('--workers',type=int,default=16)
    args=ap.parse_args();run(args.project.resolve(),args.work.resolve(),args.workers)

