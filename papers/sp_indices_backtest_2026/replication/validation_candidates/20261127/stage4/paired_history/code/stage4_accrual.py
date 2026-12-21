"""Requote and fund the two accrual books with native events and full-key checkpoints."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import json
import shutil

import numpy as np
import pandas as pd

from stage4_books import BASE,ALT,CACHE,REP,COLS,ROOT,market_for,read,ro,verify_runtime,write
from accumulator_funding import funded_indices
from accumulator_history_inputs import load_inputs
from accumulator_history_pricing import Checkpoints, historical_trades,issue_book
from run_accumulator_indices import WHEEL
from svm_brc_inputs import file_hash


def inputs(root):
    h=load_inputs(CACHE, REP/"svm_results/run_manifest.json", WHEEL)
    if root==BASE:
        return h
    m=market_for(ALT); cfg=read(ALT/"fit_manifest.json")
    assert m.cache_hash==read(ROOT/"spec.json")["candidate_market_sha256"]
    with ro(ALT/"checkpoints/replay.sqlite3") as db:
        fits={pd.Timestamp(day):json.loads(payload) for day,payload in db.execute("select day,data from fits where key=?",(cfg["fit_key"],))}
    assert set(fits)==set(h.dates)
    cov=h.coverage.copy()
    ix=pd.MultiIndex.from_product([h.dates,["NKY"]],names=cov.index.names)
    for k,c in zip((80,90,100,110,120),COLS):
        cov.loc[ix,f"180_{k}_source"]=m.sources.loc[h.dates,c].dt.strftime("%Y-%m-%d").to_numpy()
    cov.loc[ix,"fit_status"]=[fits[d]["NKY"]["status"] for d in h.dates]
    v=m.panel.loc[h.dates,COLS]
    cov.loc[ix,"smile_ok"]=(np.isfinite(v)&v.gt(0)).all(axis=1).to_numpy()
    cov.loc[ix,"inputs_ok"]=(cov.loc[ix,"fit_status"].eq("ok") & cov.loc[ix,["spot_ok","forwards_ok","smile_ok","discount_ok","quanto_ok"]].all(axis=1)).to_numpy()
    return replace(h,market=m,fits=fits,coverage=cov)


def fund(root,rates,dates):
    get=lambda name:pd.read_parquet(root/("accrual_"+name+".parquet"))
    q,e,marks=map(get,("issues","events","marks"))
    tables=funded_indices(q,e,marks,dates,rates)
    for name,data in tables.items():
        data.to_parquet(root/("accrual_"+name+".parquet"),index=False)
    if root==BASE:
        keys=["date","side","tier","composition"]
        frozen=pd.read_csv(REP/"accumulator_results/daily.csv",parse_dates=["date"]).set_index(keys).sort_index()
        replay=tables["daily"].set_index(keys).sort_index()
        assert frozen.index.equals(replay.index)
        for col in ("cash","nav","paid","issued_notional"):
            np.testing.assert_allclose(frozen[col],replay[col],atol=1e-10,rtol=1e-11,equal_nan=True)


def run(root,workers):
    verify_runtime("accrual")
    h=inputs(root)
    if root==BASE:
        for name,cols in (("issues",["issue","maturity"]),("marks",["date"]),("payments",["payment_date"]),
                         ("events",["date","fixing_date","payment_date","source_date"])):
            src=REP/"accumulator_results"/(name+".csv")
            assert file_hash(src)==read(REP/"accumulator_results/run_manifest.json")["outputs"][src.name]
            frame=pd.read_csv(src,parse_dates=cols,float_precision="round_trip",low_memory=False)
            frame.to_parquet(root/("accrual_"+name+".parquet"),index=False)
        receipt=dict(source="frozen unit valuation and event checkpoints")
    else:
        work=root/"checkpoints/valuations.sqlite3"
        if not work.exists():
            temp=work.with_suffix(".tmp")
            shutil.copyfile(REP/".accumulator_work/valuations.sqlite3",temp)
            temp.replace(work)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            store=Checkpoints(work,h.identity,pool)
            try:
                q,contracts=issue_book(h,store)
                print("scenario accepted issues",int(q.issued.sum()),flush=True)
                e,paid,marks=historical_trades(h,store,q,contracts)
                receipt=dict(solved=store.solved,hits=store.hits,identity=h.identity,fit_key=read(root/"fit_manifest.json")["fit_key"])
            finally:
                store.db.close()
        for name,frame in (("issues",q),("events",e),("payments",paid),("marks",marks)):
            frame.to_parquet(root/("accrual_"+name+".parquet"),index=False)
    fund(root,h.market.panel.rate,h.dates)
    write(root/"accrual_receipt.json",receipt)
    if not (root/"accrual_initial_receipt.json").exists():
        write(root/"accrual_initial_receipt.json",receipt)
    print(root.name,"accrual funding complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("leg",choices=["baseline","substitution_90d"])
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();run(ROOT/a.leg,a.workers)
