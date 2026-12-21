"""Reproduce two Stage 4 research books from the frozen sources and candidate checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import sys

import numpy as np
import pandas as pd

from accumulator_inputs import verify_wheel
from svm_brc_inputs import STRIKES, NAMES, file_hash, load_market, read_panel
from svm_brc_fits import database, fit_one, fingerprint
from svm_brc_pricing import mark_dates, pricing_key
from svm_brc_ledger import run_ledger
from svm_brc_settlements import audit_settlements

REP=next(p for p in Path(__file__).resolve().parents if (p/"svm_results/run_manifest.json").is_file())
ROOT=Path(__file__).resolve().parents[1]
CACHE=REP/".market_cache"
BASE=ROOT/"baseline"
ALT=ROOT/"substitution_90d"
COLS=[f"NKY_180_{k}" for k in STRIKES]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,default=str),encoding="utf-8")
    temp.replace(path)


def ro(path):
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)


def verify_runtime(which):
    from importlib import metadata
    m=read(REP/"accumulator_results/run_manifest.json")
    ver=m["source_packages"]["svm"] if which=="brc" else m["feature_wheel"]["version"]
    result=verify_wheel(REP/"wheels"/f"stochvolmodels-{ver}-py3-none-any.whl",installed=True)
    assert result["wheel_sha256"]==(m["source_packages"] if which=="brc" else m["feature_wheel"])["wheel_sha256"]
    assert all(metadata.version(n)==v for n,v in m["feature_packages"].items())
    return result


def setup():
    orig=read(REP/"svm_results/run_manifest.json")
    frozen=read(REP/"validation_candidates/20261127/stage0/20261127T064812680963Z/baseline_audit.json")["files"]
    for name in [".market_cache/market.csv",".market_cache/local_closes_lows.csv",".svm_work/replay.sqlite3",
                 ".accumulator_work/valuations.sqlite3","recovered_history/recovery_marks.csv",
                 "recovered_history/daily_indices.csv","accumulator_results/marks.csv","accumulator_results/issues.csv"]:
        if name in frozen and file_hash(REP/name)!=frozen[name]["sha256"]:
            raise ValueError("Changed frozen input "+name)
    pilot=read(REP/"validation_candidates/20261127/stage3/baseline_90d_pilot/audit.json")
    assert pilot["qualified_6m_attempts"]==0 and pilot["accepted_pairs"]==114
    for root in (BASE,ALT):
        root.mkdir(parents=True,exist_ok=True)
    cache=ALT/"market_cache"
    cache.mkdir(exist_ok=True)
    if not (cache/"market.csv").exists():
        tmp=cache/"market.tmp"
        with (CACHE/"market.csv").open(newline="",encoding="utf-8-sig") as src,tmp.open("w",newline="",encoding="utf-8") as dst:
            reader=csv.reader(src); writer=csv.writer(dst); cols=next(reader);writer.writerow(cols)
            indices=[(cols.index(f"NKY_90_{k}"),cols.index(f"NKY_180_{k}")) for k in STRIKES]
            for row in reader:
                for i,j in indices:
                    row[j]=row[i]
                writer.writerow(row)
        tmp.replace(cache/"market.csv")
    original=read_panel(CACHE/"market.csv")
    candidate=read_panel(cache/"market.csv")
    pd.testing.assert_frame_equal(original.drop(columns=COLS),candidate.drop(columns=COLS))
    np.testing.assert_array_equal(candidate[COLS],original[[f"NKY_90_{k}" for k in STRIKES]])
    spec=dict(source_market_sha256=orig["market_sha256"],candidate_market_sha256=file_hash(cache/"market.csv"),
              calendar="frozen joint sessions",carry_days=5,qualified_six_month="pending",fit_key=orig["fit_key"],
              baseline_price_key=orig["price_key"],frozen_closes_sha256=orig["lows_sha256"],
              substitution="five native NKY 90D IVs at 180D model maturity; frozen 180D forward; replace before carry")
    if (ROOT/"spec.json").exists() and spec!=read(ROOT/"spec.json"):
        raise ValueError("Existing run specification differs")
    write(ROOT/"spec.json",spec)


def market_for(root):
    return load_market(CACHE if root==BASE else ALT/"market_cache")


def fit_task(job):
    d,spot,forward,iv=job
    if not np.isfinite([spot,forward,*iv]).all() or min(spot,forward,*iv)<=0:
        return d,{"status":"missing_marginal"}
    try:
        return d,fit_one(spot,forward,iv)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
        return d,{"status":"fit_error","detail":str(exc)}


def calibrations(workers):
    wheel=verify_runtime("brc")
    setup()
    s=read(ROOT/"spec.json"); b=market_for(BASE); a=market_for(ALT)
    ma=read(REP/"svm_results/run_manifest.json")
    ds=pd.to_datetime(pd.read_csv(REP/"svm_results/coverage.csv").day)
    fit_key=fingerprint([s,wheel,"stage4-substitution-v1",file_hash(REP/"svm_brc_fits.py")])
    price_key=pricing_key(fit_key,ma["lows_sha256"],ds.iloc[0],0,4096,481)
    w=ALT/"checkpoints"
    with ro(REP/".svm_work/replay.sqlite3") as source,database(w) as db:
        bv={d:json.loads(v) for d,v in source.execute("select day,data from fits where key=?",(ma["fit_key"],))}
        ids={r[0] for r in db.execute("select day from fits where key=?",(fit_key,))}
        same=(b.panel.loc[ds,COLS].eq(a.panel.loc[ds,COLS])|(b.panel.loc[ds,COLS].isna()&a.panel.loc[ds,COLS].isna())).all(axis=1)
        jobs=[]
        for date,equal in same.items():
            d=str(date.date())
            if equal:
                db.execute("insert or ignore into fits values(?,?,?)",(fit_key,d,json.dumps(bv[d])))
                if not db.execute("select 1 from marks where key=? and day=?",(price_key,d)).fetchone():
                    payload=source.execute("select data from marks where key=? and day=?",(ma["price_key"],d)).fetchone()[0]
                    db.execute("insert into marks values(?,?,?)",(price_key,d,payload))
            elif d not in ids:
                row=a.panel.loc[date]
                jobs.append((d,row.NKY,row.NKY_180_F,row[COLS].to_numpy(float)/100))
        db.commit()
        print(f"{same.sum()} identical daily valuation inputs, {len(jobs)} NKY refits required",flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(d,fit) in enumerate(pool.map(fit_task,jobs,chunksize=3)):
                with db:
                    db.execute("insert into fits values(?,?,?)",(fit_key,d,json.dumps(dict(bv[d],NKY=fit))))
                if (i+1)%100==0: print("refits",i+1,flush=True)
        assert db.execute("select count(*) from fits where key=?",(fit_key,)).fetchone()[0]==len(ds)
    diag=pd.DataFrame(dict(date=ds.to_numpy(),same_effective_inputs=same.to_numpy()))
    for k in STRIKES:
        diag[f"iv90_{k}"]=a.panel.loc[ds,f"NKY_180_{k}"].to_numpy()
        diag[f"source_{k}"]=a.sources.loc[ds,f"NKY_180_{k}"].to_numpy()
    diag.to_csv(ALT/"smile_lineage.csv",index=False)
    write(ALT/"fit_manifest.json",dict(fit_key=fit_key,price_key=price_key,identical=int(same.sum()),
                                        changed=int((~same).sum()),days=len(ds),wheel=wheel))


def brc_replay(root,workers):
    verify_runtime("brc")
    ma=read(REP/"svm_results/run_manifest.json")
    market=market_for(root); lows=read_panel(CACHE/"local_closes_lows.csv")
    dates=pd.DatetimeIndex(pd.read_csv(REP/"svm_results/coverage.csv").day)
    rolls=set(market.rolls)
    if root==ALT:
        cfg=read(ALT/"fit_manifest.json")
        key=mark_dates(market,lows,ma["lows_sha256"],ALT/"checkpoints",cfg["fit_key"],dates[0],dates,0,4096,481,workers,False)
        assert key==cfg["price_key"]
        path=ALT/"checkpoints/replay.sqlite3"
    else:
        key=ma["price_key"];path=REP/".svm_work/replay.sqlite3"
    with ro(path) as db:
        daily,pos,issues=run_ledger(db,key,dates,rolls)
    payments,stats=audit_settlements(market,lows,pos,issues)
    for name,table in [("brc_daily",daily),("brc_positions",pos),("brc_issues",issues),("brc_payments",payments)]:
        table.to_parquet(root/(name+".parquet"),index=False)
    if root==BASE:
        refs=pd.read_csv(REP/"svm_results/daily_attribution.csv").set_index(["day","label"]).sort_index()
        ours=daily.set_index(["day","label"]).sort_index()
        np.testing.assert_allclose(refs.nav,ours.nav,atol=1e-10,rtol=1e-12,equal_nan=True)
    write(root/"brc_receipt.json",dict(price_key=key,days=len(dates),settlements=stats,issues=int(issues.issued.sum())))
    print(root.name,"BRC funded issues",issues.issued.sum(),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["fit","baseline","substitution_90d"])
    p.add_argument("--workers",type=int,default=4);args=p.parse_args()
    if args.stage=="fit": calibrations(args.workers)
    else: brc_replay(ROOT/args.stage,args.workers)
