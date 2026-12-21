"""Bounded installed-wheel replay of the estimated six-month Nikkei scenario."""
import argparse
import csv
import hashlib
import io
import json
import sqlite3
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


CASE = "estimated_6m"
CARRY = "2014-04-11"
VINTAGES = {CARRY:"2014-03-31","2020-03-31":"2020-01-31"}
DEFAULT = ("2010-10-29",CARRY,"2020-01-31","2020-03-31","2024-05-31","2026-09-30")
OLD = Path("validation_candidates/20261127")
NEW = Path("validation_candidates/20261128")


def setup(rep):
    code3 = rep/OLD/"stage3/baseline_90d_pilot/code"
    code6 = rep/OLD/"stage6/wheel_qualification/code"
    sys.path.extend(map(str,(rep,code3,code6)))
    import pilot_engine_v1 as engine
    import stage3_paired_pilot as pricing
    return engine, pricing


def fixture_paths(rep):
    return rep/NEW/"estimated_6m_replay", rep/OLD/"stage3/baseline_90d_pilot"


def clean_record(row):
    return {k:(None if pd.isna(v) else v) for k,v in row.items()}


def csv_bytes(frame):
    return frame.to_csv(index=False,lineterminator="\n").encode()


def prepare(rep, dest, wheel):
    engine, pricing = setup(rep)
    from accumulator_inputs import verify_wheel
    from svm_brc_inputs import load_market,read_panel,NAMES,STRIKES
    from svm_brc_pricing import vintages,snapshot_notes
    from svm_brc_fits import fit_one
    import stochvolmodels
    assert Path(stochvolmodels.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    rt=verify_wheel(wheel,installed=True)
    replay,stage3=fixture_paths(rep)
    case=replay/CASE
    s3=engine.read(stage3/"inputs_manifest.json")
    s4=engine.read(replay/"audit.json")
    fit=engine.read(case/"fit_manifest.json")
    spec=engine.read(replay/"spec.json")
    for name,expected in s4["outputs"].items():
        assert engine.sha(replay/name)==expected,name
    assert s4["official_qualified_dates"]==0 and s4["estimated_methods"]=={"carry":6,"market_model":2891}
    assert engine.sha(rep/".market_cache/market.csv")==s3["market"]==spec["source_market_sha256"]
    lows_file=rep/".market_cache/local_closes_lows.csv"
    assert engine.sha(lows_file)==s3["closes"]
    market=load_market(case/"market_cache")
    assert market.cache_hash==spec["candidate_market_sha256"]
    risk_file,=list((case/"checkpoints").glob("weekly_risk_*.npz"))
    with np.load(risk_file) as risk:
        risks={str(d):[c.tolist(),v.tolist(),ef.tolist()] for d,c,v,ef in zip(
            risk["days"],risk["correlation"],risk["fx_vol"],risk["equity_fx"])}
    covfile=rep/"accumulator_stage4/input_coverage.csv"
    coverage=pd.read_csv(covfile).set_index(["date","name"])
    source=pd.read_csv(case/"smile_lineage.csv").set_index("date")
    qs=pd.read_parquet(case/"accrual_issues.parquet")
    qs["day"]=qs.issue.dt.strftime("%Y-%m-%d")
    qs=qs.set_index(["day","name","side"])
    path=case/"checkpoints/replay.sqlite3"
    deps=engine.pinned(rep.parent)
    identity={"source_audit":engine.sha(replay/"audit.json"),"source_spec":engine.sha(replay/"spec.json"),
              "fixture_builder":engine.sha(Path(__file__)),"fit_key":fit["fit_key"],"price_key":fit["price_key"],
              "stage3_manifest":engine.sha(stage3/"inputs_manifest.json"),"risk_sha256":engine.sha(risk_file),
              "coverage_sha256":engine.sha(covfile),"market_sha256":market.cache_hash,"native_sha256":s3["closes"],
              "stage4_inputs":{n:engine.sha(case/n) for n in ("accrual_issues.parquet","daily_indices.csv",
                  "all_three_daily.csv","smile_lineage.csv","fit_manifest.json","checkpoints/replay.sqlite3")},
              "code_sha256":{p.name:engine.sha(p) for p in [Path(pricing.__file__),Path(engine.__file__),
                  *(rep/n for n in ("svm_brc_inputs.py","svm_brc_pricing.py","svm_brc_fits.py","svm_brc_ledger.py",
                                      "accumulator_events.py","accumulator_inputs.py"))]},
              "builder_wheel":rt,"dependencies":deps,"parquet_reader":metadata.version("pyarrow")}
    assert identity["code_sha256"][Path(pricing.__file__).name]==s3["code_sha256"]
    files={}; checks=[]
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        for day in sorted(set(DEFAULT)|set(VINTAGES.values())):
            t=pd.Timestamp(day)
            ref=input_file=None
            if day!=CARRY:
                input_file=stage3/"inputs"/(day+".json")
                assert engine.sha(input_file)==s3["inputs"][day]
                ref=engine.read(input_file)
            row=clean_record(market.panel.loc[t].to_dict())
            raw_fit=json.loads(db.execute("select data from fits where key=? and day=?",(fit["fit_key"],day)).fetchone()[0])
            fits={n:f if f["status"]=="ok" else {"status":f["status"],"detail":f.get("detail")} for n,f in raw_fit.items()}
            risk_day=max(d for d in risks if d<=day)
            prov=clean_record(source.loc[day].to_dict())
            vols=np.array([row[f"NKY_180_{k}"] for k in STRIKES])
            np.testing.assert_allclose(vols,[prov[f"iv_{k}_pct"] for k in STRIKES],rtol=0,atol=1e-12)
            if prov["nky_estimated"]:
                fresh=fit_one(row["NKY"],row["NKY_180_F"],vols/100)
                assert fresh["status"]==fits["NKY"]["status"]=="ok"
                for name in ("x","vol"):
                    np.testing.assert_allclose(fresh[name],fits["NKY"][name],rtol=1e-12,atol=1e-12)
                checks.append(day)
            rec=dict(day=day,row=row,risk=risks[risk_day],risk_date=risk_day,baseline_fits=fits,
                     provenance=prov,coverage={n:clean_record(coverage.loc[(day,n)].to_dict()) for n in NAMES})
            if ref is not None:
                for k in set(row)-{f"NKY_180_{s}" for s in STRIKES}:
                    assert ref["row"][k]==row[k],(day,k)
                assert ref["risk"]==rec["risk"]
                rec.update({k:ref[k] for k in ("maturity","brc_clock","schedules")})
                rec["stage3_fixture_sha256"]=engine.sha(input_file)
            if day in VINTAGES.values():
                rec["frozen_accrual"]={}
                for n in NAMES:
                    rec["frozen_accrual"][n]={}
                    for side in ("accumulator","decumulator"):
                        q=qs.loc[(day,n,side)]
                        assert q.issued
                        rec["frozen_accrual"][n][side]={"strike_ratio":float(q.strike_ratio)}
            if day==CARRY:
                notes=vintages(market,read_panel(lows_file),pd.Timestamp(DEFAULT[0]),t,0)
                rec["notes"]=snapshot_notes(notes,t,market.raw)
                assert not any(n["issue"]==day for n in rec["notes"])
            f=dest/(day+".json")
            engine.save(f,engine.pack(rec));files[f.name]=engine.sha(f)
    export=[]
    for name in ("daily_indices.csv","all_three_daily.csv"):
        df=pd.read_csv(case/name,dtype=str,keep_default_na=False)
        selected=df[df.date.isin(set(DEFAULT)|set(VINTAGES.values()))]
        export.append(selected)
    flags=pd.concat(export).sort_values(["date","composition","series"])
    assert not flags.duplicated(["date","series","composition"]).any()
    assert flags.qualified_nky_date.eq("False").all() and set(flags.nky_input_basis)=={"carry","market_model","frozen_provisional"}
    engine.save(dest/"flags.csv",csv_bytes(flags))
    files["flags.csv"]=engine.sha(dest/"flags.csv")
    manifest=dict(identity=identity,files=files,refits=checks,dates=DEFAULT)
    engine.save(dest/"manifest.json",engine.pack(manifest))
    print(f"Prepared {len(files)-1} dated fixtures and {len(flags)} history rows; {len(checks)} estimate refits verified.")


def prices(rep,inputs,out,wheel,role,dates,mc=False):
    eng,m=setup(rep)
    from accumulator_inputs import verify_wheel
    import stochvolmodels
    assert Path(stochvolmodels.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    rt=verify_wheel(wheel,installed=True)
    versions={"candidate":"2.21.0.dev7","dev5":"2.21.0.dev5","prepared":"2.21.0.dev6+stage6.1","dev6":"2.21.0.dev6"}
    assert rt["version"]==versions[role]
    src=eng.read(inputs/"manifest.json")
    for n,v in src["files"].items():
        assert eng.sha(inputs/n)==v,n
    for p in [Path(__file__),Path(eng.__file__),Path(m.__file__)]:
        assert eng.sha(p)==(src["identity"]["fixture_builder"] if p.name==Path(__file__).name else src["identity"]["code_sha256"][p.name])
    native=rep/".market_cache/local_closes_lows.csv"
    assert eng.sha(native)==src["identity"]["native_sha256"]
    closes=pd.read_csv(native,index_col="date",parse_dates=True)
    identity=dict(fixture_manifest=eng.sha(inputs/"manifest.json"),wheel=rt,versions=eng.pinned(rep.parent),
                  python=sys.version.split()[0],role=role,seed=m.SEED,paths=m.PATHS)
    cases=("brc","accrual") if role=="candidate" else (("brc",) if role=="dev5" else ("accrual",))
    tasks=[];rows=[];group_hashes={};hits=0
    for day in sorted(dates):
        rec=eng.read(inputs/(day+".json"))
        prov=rec["provenance"]
        for side in cases:
            task=dict(**identity,date=day,engine=side,fixture=src["files"][day+".json"],
                      issue_fixture=src["files"][VINTAGES[day]+".json"] if day in VINTAGES else None)
            key=eng.key(task)
            cp=out/"checkpoints"/(key+".json")
            if cp.exists():
                ticket=eng.read(cp)
                if ticket["identity"]!=task or eng.key(ticket["payload"])!=ticket["digest"]:
                    raise ValueError("Invalid checkpoint "+str(cp))
                values=ticket["payload"];hits+=1
            else:
                values={}
                if side=="brc" and day==CARRY:
                    from svm_brc_pricing import price_day
                    _,batch=price_day((day,rec["row"],tuple(map(np.asarray,rec["risk"])),rec["baseline_fits"],rec["notes"],m.PATHS,m.SEED))
                    values["position_mark"]={v["issue"]+"_"+v["label"]:clean_record(v) for v in batch["rows"]}
                elif side=="brc":
                    with TemporaryDirectory(dir=out.parent) as tmp:
                        values["issue"]=m.brc_prices(rec,CASE,Path(tmp))
                        values["groups"]={f.stem:eng.group_hash(f) for f in sorted(Path(tmp).glob("*.npz"))}
                else:
                    if day!=CARRY:
                        # The existing pilot uses "baseline" to request regional controls on its two control rolls.
                        # All three surfaces in this fixture already belong to the estimated scenario.
                        values["issue"]=m.accrual_prices(rec,"baseline")
                    if day in VINTAGES:
                        issue=eng.read(inputs/(VINTAGES[day]+".json"))
                        marks=eng.locked_marks(m,issue,rec,CASE,closes)
                        for v in marks.values():
                            v["issue_basis"]=issue["provenance"]["nky_input_basis"]
                        values["locked_mark"]=marks
                eng.save(cp,eng.pack(dict(identity=task,payload=values,digest=eng.key(values))))
            tasks.append(dict(key=key,digest=eng.key(values)))
            for kind,records in values.items():
                if kind=="groups":
                    group_hashes.update(records);continue
                for contract,record in sorted(records.items()):
                    rows.append(dict(date=day,engine=side,kind=kind,contract=contract,scenario=CASE,
                                     market_input_basis=prov["nky_input_basis"],estimate_anchor=prov["anchor_date"],
                                     quote_status=prov["quote_status"],qualified_nky_date=False,checkpoint=key,**record))
    frame=pd.DataFrame(rows).sort_values(["date","engine","kind","contract"])
    lead=["date","engine","scenario","kind","contract","market_input_basis","quote_status","estimate_anchor"]
    eng.save(out/"prices.csv",csv_bytes(frame[lead+sorted(set(frame)-set(lead))]))
    flags=pd.read_csv(inputs/"flags.csv",dtype=str,keep_default_na=False)
    eng.save(out/"history_flags.csv",csv_bytes(flags[flags.date.isin(dates)]))
    eng.save(out/"group_hashes.json",eng.pack(group_hashes))
    outputs={n:eng.sha(out/n) for n in ("prices.csv","history_flags.csv","group_hashes.json")}
    result=dict(identity=identity,dates=sorted(dates),tasks=tasks,new=len(tasks)-hits,reused=hits,outputs=outputs)
    eng.save(out/"manifest.json",eng.pack(result))
    print(role,len(rows),"rows;",result["new"],"new,",hits,"reused.",flush=True)
    if mc:
        import check_stage3_mc as check
        mcrows=[]
        with TemporaryDirectory(dir=out.parent) as tmp:
            tmp=Path(tmp)
            for sub in ("inputs","accrual_"+CASE,"mc"):
                (tmp/sub).mkdir()
            for day in check.PILOTS:
                rec=eng.read(inputs/(day+".json"))
                eng.save(tmp/"inputs"/(day+".json"),eng.pack(rec))
                candidates=[t for t in tasks if eng.read(out/"checkpoints"/(t["key"]+".json"))["identity"]["date"]==day]
                for t in candidates:
                    cp=eng.read(out/"checkpoints"/(t["key"]+".json"))
                    if cp["identity"]["engine"]=="accrual":
                        eng.save(tmp/("accrual_"+CASE)/(day+".json"),eng.pack(dict(values=cp["payload"]["issue"])))
                for seed in check.SEEDS:
                    check.job((tmp,day,"NKY",CASE,seed))
                    points=eng.read(tmp/"mc"/f"{day}_NKY_{CASE}_{seed}.json")
                    mcrows.extend(points)
        eng.save(out/"independent_mc.csv",csv_bytes(pd.DataFrame(mcrows)))
        print("Independent MC:",len(mcrows),"rows",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["prepare","price"])
    ap.add_argument("--paper",type=Path,required=True)
    ap.add_argument("--fixtures",type=Path,required=True)
    ap.add_argument("--wheel",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--role",choices=["candidate","dev5","dev6","prepared"],default="candidate")
    ap.add_argument("--date",action="append",choices=DEFAULT)
    ap.add_argument("--mc",action="store_true")
    args=ap.parse_args()
    rep=args.paper.resolve()/"replication"
    if args.stage=="prepare":
        prepare(rep,args.fixtures.resolve(),args.wheel.resolve())
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        prices(rep,args.fixtures.resolve(),args.out.resolve(),args.wheel.resolve(),args.role,sorted(set(args.date or DEFAULT)),args.mc)
