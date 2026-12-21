"""Independently reconcile wheel payloads, candidate prices, restart hashes and a displayed NAV."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+"\n",encoding="utf-8")


def members(path):
    with ZipFile(path) as z:
        result={}
        for name in z.namelist():
            content=z.read(name)
            if ".dist-info/" in name:
                name="DIST-INFO/"+name.split(".dist-info/")[1]
            result[name]=hashlib.sha256(content).hexdigest()
        return result


def wheel_diff(rep,out,wheel):
    candidate=members(wheel)
    wheels={}
    for old in sorted((rep/"wheels").glob("*.whl")):
        prior=members(old)
        diffs={n:dict(archived=prior.get(n),candidate=candidate.get(n))
               for n in sorted(prior.keys()|candidate.keys()) if prior.get(n)!=candidate.get(n)}
        with ZipFile(wheel) as fresh, ZipFile(old) as previous:
            for n,row in diffs.items():
                if n.startswith("stochvolmodels/") and n in prior and n in candidate:
                    row["line_endings_only"]=fresh.read(n).replace(b"\r\n",b"\n")==previous.read(n).replace(b"\r\n",b"\n")
        wheels[old.name]=dict(sha256=sha(old),same=len(prior.keys()&candidate.keys())-
                              sum(n in prior and n in candidate for n in diffs),differences=diffs)
    write(out/"wheel_comparison.json",dict(candidate=sha(wheel),members=len(candidate),references=wheels))


def display(rep,out):
    sm=out/"runs/funded_smoke"
    source=rep/"validation_candidates/20261127/stage4/paired_history"
    hist=read(sm/"run_manifest.json")
    for path, digest in hist["outputs"].items():
        assert sha(sm/path)==digest,path
    date="2010-11-04"
    series="accumulator_medium"
    funded=pd.read_csv(sm/"daily.csv")
    daily=funded.query("side=='accumulator' and tier=='medium' and composition=='individual'").set_index("date").sort_index()
    row=daily.loc[date]
    prev=daily.index[daily.index.get_loc(date)-1]
    flags=pd.read_csv(source/"baseline/daily_indices.csv",dtype={"return_uses_recovery":"boolean"})
    pair=flags.query("series==@series and composition=='individual'").set_index("date").loc[[prev,date]]
    np.testing.assert_allclose(pair.nav,daily.loc[[prev,date],"nav"],atol=1e-12,rtol=0)
    assert not pair.nav_reconstructed.any() and not pair.return_uses_recovery.iloc[-1]
    alloc=pd.read_csv(sm/"allocations.csv").query("side=='accumulator' and tier=='medium' and composition=='individual'")
    issues=pd.read_csv(sm/"issues.csv").set_index("trade_id")
    marks=pd.read_csv(sm/"marks.csv").query("date==@date").set_index("trade_id")
    values=[]
    for a in alloc.itertuples():
        m=marks.loc[a.trade_id]
        q=issues.loc[a.trade_id]
        values.append(dict(trade=a.trade_id,issue_valuation_key=q.valuation_key,
                mark_valuation_key=m.valuation_key,status=m.status,history_complete=bool(m.history_complete),
                stopped=bool(m.stopped),locked_strike=q.strike_ratio,notional=q.notional,
                allocation=a.issued_notional,unit_pv=m.value,contribution=a.issued_notional*m.value/q.notional))
    calc=row.cash+sum(v["contribution"] for v in values)
    np.testing.assert_allclose(calc,row.nav,atol=1e-12,rtol=0)
    np.testing.assert_allclose(row.nav/pair.nav.iloc[0]-1,row.daily_return,atol=1e-14,rtol=0)
    write(out/"displayed_value.json",dict(date=date,series=series,composition="individual",basis="frozen_provisional",
            nav=row.nav,independent_nav=calc,cash=row.cash,prior_date=prev,prior_nav=pair.nav.iloc[0],
            daily_return=row.daily_return,nav_reconstructed=False,prior_nav_reconstructed=False,
            return_uses_recovery=False,qualified_nky_date=False,source_wheel=hist["feature_wheel"],
            source_market=hist["market_sha256"],native_fixings=hist["closes_sha256"],fit_key=hist["fit_key"],
            fits_sha256=hist["fit_rows_sha256"],funding_manifest_sha256=sha(sm/"run_manifest.json"),
            history_flags_sha256=sha(source/"baseline/daily_indices.csv"),tables=hist["outputs"],positions=values))


def equivalent(left,right):
    if isinstance(left,(int,float)) and not isinstance(left,bool):
        np.testing.assert_allclose(left,right,rtol=1e-10,atol=1e-9)
    else:
        assert left==right,(left,right)


def prices(rep,out):
    base=rep/"validation_candidates/20261127/stage3/baseline_90d_pilot"
    goldhash=read(base/"audit.json")["sha256"]
    goldhash={n.replace(chr(92),"/"):v for n,v in goldhash.items()}
    marks=pd.read_csv(rep/"accumulator_results/marks.csv")
    frozen=marks[(marks.date=="2020-03-31") & marks.trade_id.str.startswith("2020-01-31")].set_index("trade_id")
    ref={}
    statuses=Counter()
    groups=0
    deltas=[]
    issuance=[]
    for variant in ("dev5","prepared","dev6","candidate"):
        manifest=read(out/"runs"/variant/"manifest.json")
        index={}
        for item in manifest["checkpoints"]:
            k=item["key"]
            cp=read(Path(manifest["work"])/k[:2]/(k+".json"))
            task=cp["identity"]
            day, side, leg=task["day"],task["engine"],task["leg"]
            fname=f"{side}_{leg}/{day}.json"
            assert sha(base/fname)==goldhash[fname]
            golden=read(base/fname)["values"]
            payload=cp["payload"]
            assert set(golden)==set(payload["issue"])
            for contract, row in payload["issue"].items():
                assert row.keys()==golden[contract].keys()
                for name,value in row.items():
                    equivalent(value,golden[contract][name])
                if variant=="candidate" and leg=="baseline" and row["status"]=="ok":
                    fixture=read(base/"inputs"/(day+".json"))
                    if side=="brc":
                        frozen_value=fixture["frozen_brc"][contract]["coupon"]
                        fresh=row["coupon"]
                    else:
                        name, direction=contract.split("_")
                        frozen_value=fixture["frozen_accrual"][name][direction]["strike_ratio"]
                        fresh=row["strike"]
                    assert abs(fresh-frozen_value)*10000 < 1e-7
                    issuance.append(abs(fresh-frozen_value)*10000)
            if "locked_mark" in payload and leg=="baseline":
                for contract,row in payload["locked_mark"].items():
                    benchmark=frozen.loc["2020-01-31_"+contract]
                    for col in ("value","future_fixings_pv","fixed_unpaid_pv"):
                        equivalent(row[col],benchmark[col])
                    assert row["status"]==benchmark.status and row["stopped"]==benchmark.stopped
            for kind, data in payload.items():
                for contract, row in data.items():
                    idx=day,side,leg,kind,contract
                    index[idx]=row
                    if variant!="candidate":
                        continue
                    old_versions=("dev5",) if side=="brc" else ("dev6","prepared")
                    for old in old_versions:
                        prior=ref[old][idx]
                        if kind=="groups":
                            assert row==prior
                            groups+=1
                            continue
                        assert row.keys()==prior.keys()
                        for col, value in row.items():
                            equivalent(value,prior[col])
                        unit,col=(100,"value") if kind=="locked_mark" else (10000,"coupon" if side=="brc" else "strike")
                        diff=None if row.get(col) is None else unit*(row[col]-prior[col])
                        deltas.append(dict(date=day,engine=side,scenario=leg,kind=kind,contract=contract,
                              old_wheel=old,status=row["status"],metric=col,delta_bp=diff))
                    if kind!="groups":
                        statuses[kind+"/"+row["status"]]+=1
        ref[variant]=index
    df=pd.DataFrame(deltas)
    df.to_csv(out/"paired_prices.csv",index=False)
    return dict(counts=dict(statuses),brc_group_arrays_matched=groups,
                frozen_issued_terms=len(issuance),maximum_frozen_issued_term_difference_bp=max(issuance),
                maximum_abs_difference_bp={k:float(v) for k,v in df.groupby("metric").delta_bp.apply(lambda x:x.abs().max()).items()})


def main(rep,out):
    wheel,=(out/"dist").glob("*.whl")
    wheel_diff(rep,out,wheel)
    display(rep,out)
    tests=ET.parse(out/"logs/installed_otc.xml")
    cases=tests.findall(".//testcase")
    assert not tests.findall(".//failure") and not tests.findall(".//error")
    nacc=sum(".test_accumulator_" in c.get("classname") for c in cases)
    nprep=sum(".test_prepared_forward" in c.get("classname") for c in cases)
    assert nacc==22 and nprep==3
    clean=read(out/"runs/clean/manifest.json")
    first=read(out/"logs/clean_first.json")
    restarted=read(out/"runs/resumed/manifest.json")
    assert first["new"]==8 and clean["new"]==0 and clean["reused"]==8
    assert restarted["new"]==4 and restarted["reused"]==4
    assert first["outputs"]==clean["outputs"]==restarted["outputs"]
    assert first["checkpoints"]==clean["checkpoints"]==restarted["checkpoints"]
    mc=read(out/"mc/receipt.json")
    integrity=read(out/"integrity.json")
    paired=prices(rep,out)
    assert mc["rows"]==32 and mc["wheel"]["wheel_sha256"]==sha(wheel)
    skipped=[c.get("name") for c in cases if c.find("skipped") is not None]
    rebuild=(out/"logs/rebuild.txt").read_text(encoding="utf-8-sig")
    assert rebuild.lower().count(sha(wheel))>=2
    flat=[(float(k),float(v)) for k,v in re.findall(r"strike_bp=([-\d.]+), pv_bp=([-\d.]+)",
            (out/"logs/flat_reference.txt").read_text())]
    assert len(flat)==12
    assert max(abs(k) for k,v in flat)<=.5 and max(abs(v) for k,v in flat)<=.25
    controls=read(out/"negative_controls.json")
    assert len(controls)==3
    write(out/"acceptance.json",dict(wheel=wheel.name,wheel_sha256=sha(wheel),
        source_commit="5ef133be8e2b08bd85aed169d30c71a22a052bea",source_bundle_sha256=sha(out/"otc-stage6.bundle"),
        deterministic_wheel_rebuild=True,installed_tests=dict(passed=len(cases)-len(skipped),skipped=skipped,
        archived_accumulator=nacc,prepared_solver=nprep),paired_pilot=paired,skew_quanto_mc_rows=mc["rows"],
        flat_reference=dict(cases=len(flat),max_strike_bp=max(abs(k) for k,v in flat),
                            max_pv_bp=max(abs(v) for k,v in flat)),negative_controls=list(controls),
        clean_restart=dict(outputs=clean["outputs"],full_reuse=clean["reused"],partial_reuse=restarted["reused"],
                           partial_new=restarted["new"]),preserved_files=integrity["unchanged"],
        qualified_nky_dates=0,qualified_six_month="pending",funded_smoke=read(out/"displayed_value.json")["nav"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rep",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    main(a.rep.resolve(),a.out.resolve())
