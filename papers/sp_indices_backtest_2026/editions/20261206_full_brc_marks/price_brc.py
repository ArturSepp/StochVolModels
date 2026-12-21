"""Reprice every dated BRC basket using only the adopted market, calibration and historical touch inputs."""
import argparse
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

R21='editions/20261206_full_accrual_marks'
BASE='replication/validation_candidates/20261128/estimated_6m_replay/estimated_6m'
BOOK='replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m'
BRIDGE='editions/20261206_upper_bridge'
PAIR='replication/validation_candidates/20261127/stage4/paired_history/code'
def read(f):return json.loads(f.read_bytes())
def sha(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def write(f,v):
    f.parent.mkdir(parents=True,exist_ok=True)
    temp=f.with_name(f.name+'.pending')
    temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(f)
def ro(f):return sqlite3.connect(f.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)

def load_sources(p):
    rep=p/'replication'
    sys.path.insert(0,str(rep))
    from accumulator_inputs import verify_wheel
    from svm_brc_inputs import load_market,read_panel
    from svm_brc_pricing import vintages
    base=p/BASE
    spec=read(base.parent/'spec.json')
    wheel=p/BRIDGE/'wheels'/read(p/BRIDGE/'wheel.json')['wheel']
    verified=verify_wheel(wheel,installed=True)
    assert verified==read(p/R21/'evidence/qualification.json')['wheel']
    lows=rep/'.market_cache/local_closes_lows.csv'
    assert sha(lows)==read(rep/'svm_results/run_manifest.json')['lows_sha256']
    market=load_market(base/'market_cache')
    assert market.cache_hash==spec['candidate_market_sha256']
    dates=pd.DatetimeIndex(pd.read_csv(rep/'svm_results/coverage.csv').day)
    notes=vintages(market,read_panel(lows),dates[0],dates[-1],0)
    files=list((base/'checkpoints').glob('weekly_risk_*.npz'))
    assert len(files)==1
    with np.load(files[0],allow_pickle=False) as src:
        risk=dict(zip(pd.to_datetime(src['days']),zip(src['correlation'],src['fx_vol'],src['equity_fx'])))
    cfg=read(base/'fit_manifest.json')
    input_files=[base/'checkpoints/replay.sqlite3',files[0],lows,rep/'svm_results/coverage.csv',base/'fit_manifest.json',
       base.parent/'spec.json',base/'market_cache/market.csv',rep/'svm_brc_pricing.py',rep/'svm_brc_inputs.py',
       rep/'svm_brc_ledger.py',rep/'audit_stress_marks.py',p/PAIR/'stage4_recovery.py',
       rep/'svm_brc_fits.py',wheel,p/R21/'evidence/qualification.json']
    identity=dict(wheel=verified,inputs={f.relative_to(p).as_posix():sha(f) for f in input_files},
        fit_key=cfg['fit_key'],dates=len(dates),seed=spec['seed'],paths=spec['paths'],steps_per_year=252,
        algorithm=sha(Path(__file__)),payment_lag=0)
    assert len(dates)==3749 and (spec['paths'],spec['seed'])==(4096,481)
    return market,dates,notes,risk,identity

def jobs(p,market,dates,notes,risk,identity):
    from svm_brc_pricing import snapshot_notes
    from svm_brc_inputs import NAMES,FWD_COLS
    rdates=pd.DatetimeIndex(sorted(risk))
    fields=[*NAMES,*FWD_COLS,'rate']
    panel=market.panel[fields]
    with closing(ro(p/BASE/'checkpoints/replay.sqlite3')) as db:
        for date in dates:
            day=date.date().isoformat()
            row=db.execute('select data from fits where key=? and day=?',(identity['fit_key'],day)).fetchone()
            if row is None:raise ValueError('Missing fitted surface '+day)
            j=rdates.searchsorted(date,side='right')-1
            yield day,panel.loc[date].to_dict(),risk[rdates[j]] if j>=0 else None,json.loads(row[0]),snapshot_notes(notes,date,market.raw),identity['paths'],identity['seed']

def run(p,out,workers):
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError('Use an independent output folder')
    out.mkdir(parents=True,exist_ok=True)
    market,dates,notes,risk,identity=load_sources(p)
    from svm_brc_pricing import price_day
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    sig=out/'strict_identity.json'
    if sig.exists():assert read(sig)==identity
    else:
        assert not (out/'strict.sqlite').exists()
        write(sig,identity)
    with closing(sqlite3.connect(out/'strict.sqlite')) as db:
        db.execute('pragma journal_mode=wal')
        db.execute('create table if not exists marks (key text,day text,data text,primary key(key,day))')
        done={d for k,d in db.execute('select key,day from marks') if k==key}
        assert len(done)==db.execute('select count(*) from marks').fetchone()[0]
        all_days=set(dates.strftime('%Y-%m-%d'))
        assert done<=all_days
        remain=dates[~dates.strftime('%Y-%m-%d').isin(done)]
        print(f'Bridge {identity["wheel"]["version"]}, {len(remain)} dates pending, {workers} workers',flush=True)
        it=iter(jobs(p,market,remain,notes,risk,identity))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending=set()
            while True:
                while len(pending)<workers*2:
                    task=next(it,None)
                    if task is None:break
                    pending.add(pool.submit(price_day,task))
                if not pending:break
                complete,pending=wait(pending,return_when=FIRST_COMPLETED)
                for f in complete:
                    d,rec=f.result()
                    with db:db.execute('insert into marks values(?,?,?)',(key,d,json.dumps(rec)))
                    done.add(d)
                    if len(done)%50==0 or len(done)==1:print(len(done),'of',len(dates),'dates, latest result',d,flush=True)
        assert done==all_days
    write(out/'strict_complete.json',dict(key=key,dates=len(done),identity_sha256=sha(sig)))
    print('Completed every strict valuation date.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('project',type=Path);a.add_argument('out',type=Path);a.add_argument('--workers',type=int,default=12)
    args=a.parse_args();run(args.project.resolve(),args.out.resolve(),args.workers)

