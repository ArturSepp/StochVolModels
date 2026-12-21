"""Fit and checkpoint dated SVM marginals from the private bbg-fetch cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from importlib import metadata
from inspect import getsource
import json
from pathlib import Path
import sqlite3

import numpy as np

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.fitters.sparse_local_vol import fit_sparse_local_vol
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from svm_brc_inputs import NAMES, STRIKES, load_market

T = 180/365.


def package_identity():
    dist = metadata.distribution("stochvolmodels")
    url = json.loads(dist.read_text("direct_url.json") or "{}")
    return {"svm": dist.version, "wheel_sha256": url.get("archive_info",{}).get("hashes",{}).get("sha256"),
            **{n: metadata.version(n) for n in ("numpy","scipy","pandas","numba","vanilla-option-pricers",
                                                  "qis","pandas-market-calendars")}}


def fingerprint(data):
    return sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


@contextmanager
def database(work):
    work = Path(work)
    work.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(work/"replay.sqlite3", timeout=90)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS fits (key TEXT, day TEXT, data TEXT, PRIMARY KEY(key,day))")
        db.execute("CREATE TABLE IF NOT EXISTS marks (key TEXT, day TEXT, data TEXT, PRIMARY KEY(key,day))")
        yield db
    finally:
        db.close()


def parallel(fn, tasks, workers):
    if workers <= 1:
        yield from map(fn,tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(fn,tasks,chunksize=1)


def calibration_key(market,carry_days):
    return fingerprint([market.cache_hash,package_identity(),carry_days,getsource(fit_one),
                        getsource(load_market),getsource(fit_day)])


def fit_one(spot,forward,iv):
    strikes = spot*np.asarray(STRIKES)/100
    chain = OptionChain(ttms=np.array([T]),forwards=np.array([forward]),discfactors=np.ones(1),
                        ids=np.array(["180D"]),strikes_ttms=[strikes],
                        optiontypes_ttms=[np.where(strikes<forward,"P","C")],mid_ivs=[iv])
    for size in (401,801):
        fit = fit_sparse_local_vol(chain,spot=spot,grid_size=size)
        if fit.status != "refinement_failed":
            break
    return {"status":fit.status,"grid":fit.grid_size,"x":fit.surface.grid.nodes.tolist(),
            "vol":fit.surface.values[0].tolist(),"base_iv_bp":float(np.max(np.abs(fit.residual_iv_bp))),
            "fine_iv_bp":float(np.max(np.abs(fit.refined_iv_bp))),
            "condition":fit.condition_number}


def fit_day(job):
    day, inputs = job
    result = {}
    for n,(s,f,iv) in zip(NAMES,inputs):
        if not np.isfinite([s,f,*iv]).all() or min(s,f,*iv)<=0:
            result[n]={"status":"missing_marginal"}
            continue
        try:
            result[n]=fit_one(s,f,np.asarray(iv))
        except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
            result[n]={"status":"fit_error","detail":str(exc)}
    return day,result


def surfaces(fits):
    return tuple(LocalVolSurface(np.array([T]),Grid1D(np.array(fits[n]["x"])),
                                 np.array([fits[n]["vol"]])) for n in NAMES)


def calibrate(market,work,dates,workers,carry_days):
    key=calibration_key(market,carry_days)
    with database(work) as db:
        done={r[0] for r in db.execute("SELECT day FROM fits WHERE key=?",(key,))}
        tasks=[]
        for date in dates:
            day=date.date().isoformat()
            if day in done:
                continue
            row=market.panel.loc[date]
            tasks.append((day,[(row[n],row[f"{n}_180_F"],
                                [row[f"{n}_180_{k}"]/100 for k in STRIKES]) for n in NAMES]))
        for count,(day,result) in enumerate(parallel(fit_day,tasks,workers),1):
            with db:
                db.execute("INSERT OR IGNORE INTO fits VALUES(?,?,?)",(key,day,json.dumps(result)))
            if count==1 or count%100==0 or count==len(tasks):
                print(f"calibration {count}/{len(tasks)} through {day}",flush=True)
    return key


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--work",type=Path,default=Path(".svm_work"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--carry-days",type=int,default=5)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args=parser.parse_args()
    market=load_market(args.cache,args.carry_days)
    dates=market.panel.loc[args.start or market.first_smile:args.end].index
    calibrate(market,args.work,dates,args.workers,args.carry_days)
