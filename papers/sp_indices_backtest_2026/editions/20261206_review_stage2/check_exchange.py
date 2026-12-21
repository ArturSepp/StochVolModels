"""Independently reproduce the stored exchange diagnostics from local JPX files and official SQ calendars."""
import argparse
import csv
from datetime import date
import hashlib
import importlib.util
import json
from math import exp,log
from pathlib import Path
from statistics import mean

import pandas as pd

def run(project,raw):
    rep=project/"replication"
    derived=rep/"validation_candidates/20261127/stage1/bounded_20261127/derived"
    checker=rep/"verify_nky_tenor_sample.py"
    spec=importlib.util.spec_from_file_location("checker",checker)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check=mod.check_exchange(raw,derived)
    references=pd.read_csv(derived/"jpx_expiry_checks.csv").query("horizon=='180d'").groupby("date").first()
    gaps=[]
    for day,row in references.iterrows():
        path=raw/row.source_file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row.product_sha256
        with path.open(encoding="cp932",newline="") as f:
            records=list(csv.reader(f))
        fwd=[]
        for expiry in (row.expiry_low,row.expiry_high):
            month=expiry.replace("-","")[:6]
            near=[(float(v[3]),float(v[13])-float(v[8])) for v in records
                  if v[0].strip()=="NK225E" and v[2].strip()==month and float(v[8])>0 and float(v[13])>0
                  and abs(log(float(v[3])/row.spot))<=.08]
            x,y=zip(*near)
            xa,ya=mean(x),mean(y)
            slope=sum((k-xa)*(premium-ya) for k,premium in near)/sum((k-xa)**2 for k in x)
            fwd.append(xa-ya/slope)
        upper_days=(date.fromisoformat(row.expiry_high)-date.fromisoformat(day)).days-7.75/24
        lower_days=(date.fromisoformat(row.expiry_low)-date.fromisoformat(day)).days-7.75/24
        w=(180-lower_days)/(upper_days-lower_days)
        value=exp(log(fwd[0])+(log(fwd[1])-log(fwd[0]))*w)
        gaps.append(abs(value-row.jpx_ols_forward))
    assert max(gaps)<.01 and check["jpx_max_abs_vol_point_difference"]<.01
    return dict(session_count=len(references),fixed_180_day_nodes=5*len(references),
                maximum_forward_difference_index_points=max(gaps),**check,
                forward_type="theoretical put-call parity; arithmetic cross-check only",
                raw_sha256={r.source_file:r.product_sha256 for _,r in references.iterrows()},
                calendar_sha256={v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in (raw/"expiry_2026.xlsx",raw/"expiry_2027.xlsx")})
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("project","raw","out"): ap.add_argument(k,type=Path)
    args=ap.parse_args()
    args.out.write_text(json.dumps(run(args.project,args.raw),indent=2)+"\n",encoding="utf-8")

