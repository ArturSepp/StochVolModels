"""Reprice the original three-date diagnostics from the frozen inputs and installed BRC wheel."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

PILOT=["2010-10-29","2020-03-31","2026-10-30"]

def archived_risk(checkpoints):
    with np.load(next(checkpoints.glob("weekly_risk_*.npz"))) as data:
        return dict(zip(pd.to_datetime(data["days"]),zip(data["correlation"],data["fx_vol"],data["equity_fx"])))

def run(project,out):
    rep=project/"replication"
    sys.path.insert(0,str(rep))
    from svm_brc_sensitivity import diagnostics,load_market,BrcConfig,LSVMonteCarloConfig
    inputs=load_market(rep/".market_cache")
    root=rep/".svm_work"
    risk=archived_risk(root)
    manifest=json.loads((rep/"svm_results/run_manifest.json").read_bytes())
    cfg=BrcConfig(mc=LSVMonteCarloConfig(paths=4096,seed=481,steps_per_year=252),groups_per_block=2048,keep_groups=True)
    out.mkdir(parents=True,exist_ok=True)
    quotes,checks=[],[]
    with sqlite3.connect((root/"replay.sqlite3").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        for day in PILOT:
            a,b=diagnostics(pd.Timestamp(day),inputs,risk,db,manifest["fit_key"],cfg)
            quotes.extend(a);checks.extend(b)
            print("Archived diagnostics",day,flush=True)
    result={}
    for name,rows,keys in (("extrapolation_coupons",quotes,["day","scenario","label"]),
                           ("held_out_smiles",checks,["day","scenario","name","measure","tenor_days","strike_pct"])):
        ref=pd.read_csv(rep/"svm_results"/(name+".csv")).set_index(keys).sort_index()
        df=pd.DataFrame(rows).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(ref,df[ref.columns],check_dtype=False,atol=1e-7,rtol=1e-9)
        df.to_csv(out/(name+".csv"))
        result[name]=len(df)
    (out/"control.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.project,a.out)

