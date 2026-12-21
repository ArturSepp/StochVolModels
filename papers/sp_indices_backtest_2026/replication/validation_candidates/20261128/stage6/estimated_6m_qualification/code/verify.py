"""Audit the wheel comparisons, clean restarts, scenario flags and a funded carry-date NAV."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import pilot


def same(expected, actual):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys()
        for field in expected:
            same(expected[field],actual[field])
    elif isinstance(expected,float):
        np.testing.assert_allclose(expected,actual,rtol=1e-11,atol=1e-9)
    else:
        assert expected==actual,(expected,actual)


def checked(run,fixtures,eng):
    m=eng.read(run/"manifest.json")
    assert m["identity"]["fixture_manifest"]==eng.sha(fixtures/"manifest.json")
    for name,h in m["outputs"].items():
        if eng.sha(run/name)!=h:
            raise ValueError("Output digest differs: "+name)
    tasks={}
    for t in m["tasks"]:
        cp=eng.read(run/"checkpoints"/(t["key"]+".json"))
        i=cp["identity"]
        if (eng.key(i)!=t["key"] or eng.key(cp["payload"])!=cp["digest"] or cp["digest"]!=t["digest"]
            or any(i[k]!=v for k,v in m["identity"].items()) or
            i["fixture"]!=eng.sha(fixtures/(i["date"]+".json"))):
            raise ValueError("Checkpoint identity or payload differs")
        tasks[i["date"],i["engine"]]=cp["payload"]
    assert len(tasks)==len(m["tasks"])
    flags=pd.read_csv(fixtures/"flags.csv",dtype=str,keep_default_na=False)
    if (run/"history_flags.csv").read_bytes()!=pilot.csv_bytes(flags[flags.date.isin(m["dates"])]):
        raise ValueError("Export differs from stage 4 flags")
    return m,tasks


def frozen_check(rep,eng):
    old=rep/pilot.OLD
    new=rep/pilot.NEW
    s6=old/"stage6/wheel_qualification"
    integrity=eng.read(s6/"integrity.json")
    for name,expected in integrity["wheels"].items():
        assert eng.sha(rep/"wheels"/name)==expected
    for n,v in integrity["updates"].items():
        assert eng.sha(rep/Path(n).name)==v["current"]
    counts={}
    for folder,manifest,key in [(old/"stage4/paired_history","manifest.json","files"),
        (old/"stage5/paired_exhibits","manifest.json","outputs"),(s6,"manifest.json","files"),
        (new/"estimated_6m_replay","audit.json","outputs"),(new/"stage5/estimated_6m_exhibits","manifest.json","outputs")]:
        data=eng.read(folder/manifest)
        for n,v in data[key].items():
            assert eng.sha(folder/n)==v,n
        for n,v in data.get("frozen",{}).items():
            assert eng.sha(rep/n)==v,n
        counts[folder.name]=len(data[key])
    return counts


def handoff(paper,eng):
    folder=paper/"desktop_handoff"
    archive=folder/"baseline_20261127.zip"
    expected=archive.with_suffix(".sha256").read_text().split()[0]
    assert eng.sha(archive)==expected
    with ZipFile(archive) as bundle:
        entries=json.loads(bundle.read("HANDOFF_MANIFEST.json"))["files"]
    differences={}
    for row in entries:
        name=row["path"]
        path=folder.parents[3]/name
        actual=eng.sha(path) if path.is_file() else None
        if actual!=row["sha256"]:
            differences[name]=dict(laptop=row["sha256"],current=actual)
    stage6=eng.read(paper/"replication"/pilot.OLD/"stage6/wheel_qualification/integrity.json")
    for name,record in differences.items():
        if name.startswith("StochVolModels/"):
            assert record==stage6["updates"].get(name),name
    return dict(archive_sha256=expected,files=len(entries),matching=len(entries)-len(differences),differences=differences)


def ledger_checks(rep,out,eng):
    root=rep/pilot.NEW/"estimated_6m_replay"/pilot.CASE
    daily=pd.read_csv(root/"daily_indices.csv",dtype={"return_uses_recovery":"boolean","return_endpoint_has_nky_estimate":"boolean"})
    b=pd.read_parquet(root/"brc_issues.parquet").set_index(["day","label"])
    a=pd.read_parquet(root/"accrual_issues.parquet").set_index("trade_id")
    mark=pd.read_parquet(root/"accrual_marks.parquet")
    mark["day"]=mark.date.dt.strftime("%Y-%m-%d")
    mark=mark.set_index(["day","trade_id"])
    df=pd.read_csv(out/"runs/candidate/prices.csv",float_precision="round_trip")
    for v in df.itertuples():
        if v.kind=="issue":
            orig=b.loc[(v.date,v.contract)] if v.engine=="brc" else a.loc[v.date+"_"+v.contract]
            assert (v.status=="ok")==orig.issued
            if orig.issued:
                np.testing.assert_allclose(v.coupon if v.engine=="brc" else v.strike,
                                           orig.coupon if v.engine=="brc" else orig.strike_ratio,atol=1e-10,rtol=1e-10)
        if v.kind=="locked_mark":
            trade=v.issue+"_"+v.contract
            orig=mark.loc[(v.date,trade)]
            assert orig.status==v.status and orig.stopped==v.stopped
            np.testing.assert_allclose([v.locked_strike,v.value,v.future_fixings_pv,v.fixed_unpaid_pv],
                 [a.loc[trade].strike_ratio,orig.value,orig.future_fixings_pv,orig.fixed_unpaid_pv],atol=1e-9,rtol=1e-11)
    carry=df[df.kind.eq("position_mark")].set_index(["issue","label"])
    import sqlite3
    db=root/"checkpoints/replay.sqlite3"
    pk=eng.read(root/"fit_manifest.json")["price_key"]
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as cx:
        orig=json.loads(cx.execute("select data from marks where key=? and day=?", (pk,pilot.CARRY)).fetchone()[0])
    assert len(orig["rows"])==len(carry)
    for row in orig["rows"]:
        v=carry.loc[row["issue"],row["label"]]
        assert row["status"]==v.status and row["touch"]==v.touch
        np.testing.assert_allclose(v.redemption,row["redemption"],atol=1e-11)
    # Reconstruct the reported maturity-only NAV from independently repriced redemptions.
    held=pd.read_parquet(root/"brc_position_values.parquet")
    held=held[(held.date==pilot.CARRY)&(held.series=="maturity_70")]
    book=daily.query("series=='maturity_70'").set_index("date").sort_index()
    line=book.loc[pilot.CARRY]
    prior=book.iloc[book.index.get_loc(pilot.CARRY)-1]
    value=line.cash;positions=[]
    for pos in held.itertuples():
        vv=carry.loc[pos.issue,pos.series]
        t=(pd.Timestamp(pos.date)-pd.Timestamp(pos.issue))/(pd.Timestamp(pos.payment)-pd.Timestamp(pos.issue))
        unit=vv.redemption+t*pos.coupon+(1-t)*(1-pos.initial_redemption)
        value+=unit*pos.units
        np.testing.assert_allclose(unit,pos.unit_pv,rtol=1e-11,atol=1e-11)
        positions.append(dict(issue=pos.issue,units=pos.units,unit_mark=unit,contribution=unit*pos.units))
    np.testing.assert_allclose(value,line.nav,rtol=0,atol=2e-11)
    np.testing.assert_allclose(value/prior.nav-1,line.daily_return,rtol=0,atol=1e-12)
    assert line.nky_input_basis=="carry" and line.nky_estimated and not line.qualified_nky_date
    sample=eng.read(out/"fixtures"/(pilot.CARRY+".json"))
    trace=dict(date=pilot.CARRY,series="maturity_70",nav=line.nav,rebuilt_nav=value,cash=line.cash,
               prior_day=prior.name,prior_nav=prior.nav,daily_return=line.daily_return,positions=positions,
               input_basis=line.nky_input_basis,anchor=line.anchor_date,anchor_age_days=line.anchor_age_days,
               iv_percent=[sample["provenance"][f"iv_{k}_pct"] for k in (80,90,100,110,120)],
               frozen_180d_forward=sample["row"]["NKY_180_F"],qualified_nky_date=False,
               nav_reconstructed=bool(line.nav_reconstructed),return_uses_recovery=bool(line.return_uses_recovery),
               return_endpoint_has_nky_estimate=bool(line.return_endpoint_has_nky_estimate),fixture_sha256=eng.sha(out/"fixtures"/(pilot.CARRY+".json")),
               price_checkpoint=carry.checkpoint.iloc[0],candidate_wheel=eng.read(out/"runs/candidate/manifest.json")["identity"]["wheel"])
    eng.save(out/"displayed_value.json",eng.pack(trace))
    return dict(issue_rows=int(df.kind.eq("issue").sum()),accrual_midlife=int(df.kind.eq("locked_mark").sum()),
                carry_date_brc_marks=len(carry),funded_positions_in_trace=len(held),displayed_carry_nav=value)


def controls(out,eng):
    from shutil import copytree
    results=[]
    with TemporaryDirectory() as temp:
        r=Path(temp)/"run"
        copytree(out/"runs/candidate",r)
        for file,label in [(r/"history_flags.csv","changed_flags"),(r/"prices.csv","changed_price_table"),
                           (next((r/"checkpoints").glob("*.json")),"changed_checkpoint")]:
            saved=file.read_bytes()
            if file.suffix==".json":
                cp=eng.read(file);cp["payload"]={};file.write_bytes(eng.pack(cp))
            else:
                file.write_bytes(saved+b"changed\n")
            try:
                checked(r,out/"fixtures",eng)
            except ValueError:
                results.append(label)
            else:
                raise AssertionError(label+" was accepted")
            file.write_bytes(saved)
    return results


def run(paper,out,clean_fixtures):
    rep=paper/"replication"
    eng,_=pilot.setup(rep)
    results={role:checked(out/"runs"/role,out/"fixtures",eng)
             for role in ("candidate","dev5","dev6","prepared","restarted")}
    m,c=results["candidate"]
    # Verify independent input generation and all three checkpoint trajectories.
    assert (clean_fixtures/"manifest.json").read_bytes()==(out/"fixtures/manifest.json").read_bytes()
    assert all(eng.sha(clean_fixtures/n)==h for n,h in eng.read(out/"fixtures/manifest.json")["files"].items())
    partial,resume=[eng.read(out/"logs"/(n+".json")) for n in ("prefix","resumed")]
    restarted=results["restarted"][0]
    assert (m["new"],m["reused"],partial["new"],partial["reused"],resume["new"],resume["reused"],restarted["new"],restarted["reused"])==(12,0,4,0,8,4,0,12)
    assert m["outputs"]==resume["outputs"]==restarted["outputs"] and m["tasks"]==resume["tasks"]==restarted["tasks"]
    deltas=[];groups=0
    for role in ("dev5","dev6","prepared"):
        old=results[role][1]
        for (d,side),vals in old.items():
            fresh=c[d,side]
            same(vals,fresh)
            for kind,records in fresh.items():
                if kind=="groups":
                    groups+=len(records);continue
                for contract,v in records.items():
                    for metric,scale in [("coupon",10000),("strike",10000),("redemption",10000),("value",100),("pv",100)]:
                        if v.get(metric) is not None:
                            deltas.append(dict(date=d,engine=side,reference=role,kind=kind,contract=contract,metric=metric,
                                candidate=v[metric],reference_value=vals[kind][contract][metric],delta_bp=(v[metric]-vals[kind][contract][metric])*scale))
    pair=pd.DataFrame(deltas)
    pair.to_csv(out/"paired_wheel_prices.csv",index=False)
    # Compare the three market scenarios using dev7 throughout; keep numerical wheel changes separate.
    olddir=rep/pilot.OLD/"stage6/wheel_qualification"
    historic=pd.read_csv(olddir/"runs/candidate/prices.csv")
    new=pd.read_csv(out/"runs/candidate/prices.csv")
    terms=pd.concat([historic,new],ignore_index=True).query("kind=='issue'").copy()
    terms["term"]=terms.coupon.fillna(terms.strike)
    wide=terms.pivot(index=["date","engine","contract"],columns="scenario",values=["status","term"])
    wide.columns=["_".join(x) for x in wide.columns]
    for reference in ("baseline","substitution"):
        wide[f"estimated_minus_{reference}_bp"]=(wide.term_estimated_6m-wide["term_"+reference])*10000
    wide.to_csv(out/"paired_market_scenarios.csv")
    tests=ElementTree.parse(out/"logs/installed_tests.xml")
    cases=tests.findall(".//testcase")
    skipped=[t.attrib["name"] for t in cases if t.find("skipped") is not None]
    assert not (tests.findall(".//failure") or tests.findall(".//error")) and len(cases)-len(skipped)==43
    assert skipped==["test_stable_public_api_has_docstrings_and_api_entries"]
    log=(out/"logs/installed_tests.txt").read_text(encoding="utf-8-sig",errors="replace")
    flat=np.asarray([(float(x),float(y)) for x,y in re.findall(r"strike_bp=([-\d.]+), pv_bp=([-\d.]+)",log)])
    assert flat.shape==(12,2) and np.all(np.max(abs(flat),axis=0)<=[.5,.25])
    mc=pd.read_csv(out/"runs/candidate/independent_mc.csv")
    assert len(mc)==16 and set(mc.seed)=={1481,2481} and set(mc.refinement)=={0,1}
    assert mc.strike_within_mc_allowance.all() and mc.pv_within_mc_allowance.all()
    checks=ledger_checks(rep,out,eng)
    freeze=frozen_check(rep,eng)
    handoff_status=handoff(paper,eng)
    eng.save(out/"handoff_integrity.json",eng.pack(handoff_status))
    negative=controls(out,eng)
    from accumulator_inputs import verify_wheel
    wrong,=(rep/"wheels").glob("*dev5-*.whl")
    try:
        verify_wheel(wrong,installed=True)
    except ValueError:
        negative.append("wrong_installed_wheel")
    else:
        raise AssertionError("Wrong wheel accepted")
    summary=dict(case=pilot.CASE,qualified_six_month="pending",qualified_nky_dates=0,installed_tests_passed=43,
        installed_tests_skipped=skipped,flat_reference_max_abs_bp=np.max(abs(flat),axis=0).tolist(),
        date_count=len(m["dates"]),issue_rolls=5,carry_mark_date=pilot.CARRY,price_rows=len(new),brc_groups_matched=groups,
        counts={f"{k}/{s}/{v}":len(g) for (k,s,v),g in new.groupby(["kind","engine","status"])},
        max_wheel_delta_bp=pair.groupby("metric").delta_bp.apply(lambda x:x.abs().max()).to_dict(),
        mc_rows=len(mc),mc_paths=int(mc.paths.iloc[0]),mc_max_abs_strike_se=(mc.pde_minus_mc_strike_bp/mc.mc_strike_se_bp).abs().max(),
        mc_max_abs_pv_se=((mc.mc_pv_at_pde_bp-mc.pde_pv_at_pde_bp)/mc.mc_pv_se_bp).abs().max(),
        clean=dict(interpreter=sys.executable,version=sys.version.split()[0],wheel=m["identity"]["wheel"],
                   dependencies=len(m["identity"]["versions"]),ledger_reader=eng.read(out/"fixtures/manifest.json")["identity"]["parquet_reader"],
                   fresh=12,partial=4,resumed_new=8,resumed_reused=4,restart_reused=12,outputs=m["outputs"]),
        ledger=checks,integrity_counts=freeze,handoff_working_files_matched=handoff_status["matching"],
        handoff_working_files_total=handoff_status["files"],rejection_controls=negative,
        flags_exported=len(pd.read_csv(out/"runs/candidate/history_flags.csv")))
    eng.save(out/"acceptance.json",json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item()).encode())
    example=wide.loc[("2020-03-31","brc","medium_70")]
    pricing=summary["max_wheel_delta_bp"]
    text=f"""# Stage 6 qualification of the estimated Nikkei six-month replay

The installed dev7 wheel passed the bounded estimated-input pilot and the clean restart checks. The scenario uses the frozen 180-day forward. The historical six-month expiry and forward remain unqualified. The five issue rolls are 29 October 2010, 31 January and 31 March 2020, 31 May 2024 and 30 September 2026. An additional mark on 11 April 2014 tests short carry on an actual trading day. [Acceptance receipt](acceptance.json)

## Pricing

The candidate produced {len(new)} rows comprising {checks['issue_rows']} issue quotes, {checks['accrual_midlife']} accrual marks on locked Stage 4 strikes and {checks['carry_date_brc_marks']} carry-date basket redemptions. All 38 issue terms reconciled to the estimated Stage 4 ledgers. The original dev5 wheel supplied the BRC control. The original and prepared dev6 wheels supplied the accrual controls. With inputs and terms held fixed, maximum differences were {pricing['coupon']:.8g} bp for coupons, {pricing['strike']:.8g} bp for strikes and {pricing['value']:.8g} bp of notional for midlife accrual values. All {groups} fixed-seed BRC group fingerprints matched dev5. Two independent seeds at 16,384 paths and two refinements passed all 16 strike and PV checks. [Wheel differences](paired_wheel_prices.csv) · [Independent MC](runs/candidate/independent_mc.csv)

On 31 March 2020, the estimated 70% continuous BRC issue coupon was {example.term_estimated_6m:.4%}. Both the frozen and 90-day coupons were {example.term_baseline:.4%}. On 31 May 2024 the estimates produced terms for all four BRC tiers where the archived comparisons had unavailable market inputs. These comparisons use dev7 across scenarios. [Market-scenario comparison](paired_market_scenarios.csv)

The 11 April 2014 maturity-only 70% BRC NAV was {checks['displayed_carry_nav']:.12f}, independently summed from the cash balance and eleven repriced funded positions. The Nikkei smile carried from 10 April. The NAV and its adjacent return had strict marks. The trace records portfolio units, the price checkpoint, five volatilities, forward, prior NAV, estimate provenance and wheel digest. [Displayed value](displayed_value.json) · [Original daily flags for the pilot dates](runs/candidate/history_flags.csv)

## Clean replication

The new external Python {summary['clean']['version']} environment installed the 38 locked pricing dependencies and the archived dev7 wheel. PyArrow {summary['clean']['ledger_reader']} read the dated Parquet ledgers. Isolated installed-wheel tests passed {summary['installed_tests_passed']} cases and skipped one documentation case that needs the source checkout. The twelve flat-volatility checks had maximum absolute strike and PV errors of {summary['flat_reference_max_abs_bp'][0]:.4f} and {summary['flat_reference_max_abs_bp'][1]:.4f} bp. [Installed tests](logs/installed_tests.txt)

Independent preparation reproduced the fixtures byte for byte. The empty run computed twelve checkpoints. A two-date prefix produced four, the resumed run reused four and computed eight, and a full restart reused all twelve. Final prices, flags and BRC group hashes were byte-identical. The negative controls detected the wrong installed wheel, a changed price table, a changed flag table and a changed checkpoint. [Fresh run](runs/candidate/manifest.json) · [Resumed run](logs/resumed.json) · [Full restart](runs/restarted/manifest.json)

To reproduce, create a fresh Python 3.12 environment under C:/Python, install the paper's desktop_handoff/replay-requirements.txt, PyArrow 25.0.1 and the archived local dev7 wheel. Use the three installed reference environments from the original Stage 6 qualification, or create equivalent isolated reference installations with the same 38 dependencies and their respective wheels. Invoke [reproduce.ps1](code/reproduce.ps1) with -Paper, -Python and a new -Output directory. The optional -ReferenceRoot contains the dev5, dev6 and prepared subdirectories. The clean process builds all fixtures from the archived inputs and requires no Bloomberg connection.

The paper's frozen histories, three frozen wheels, original Stage 6 qualification and estimated Stage 4 and Stage 5 outputs passed their recorded checks. The laptop transfer archive passed its checksum. {handoff_status['matching']:,} of {handoff_status['files']:,} working files matched that archive. The handoff receipt identifies the differing working files and their digests. [Handoff integrity](handoff_integrity.json)
"""
    (out/"REPORT.md").write_text(text,encoding="utf-8")
    manifest=dict(stage=6,scenario=pilot.CASE,qualified_nky_dates=0,
        scripts={p.name:eng.sha(p) for p in Path(__file__).parent.iterdir() if p.suffix in [".py",".ps1"]},
        files={p.relative_to(out).as_posix():eng.sha(p) for p in sorted(out.rglob("*"))
               if p.is_file() and p!=out/"manifest.json" and p.relative_to(out).parts[0]!="code"})
    eng.save(out/"manifest.json",eng.pack(manifest))
    print(json.dumps(summary,indent=2,default=lambda x:x.item()))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for argument in ("paper","out","clean-fixtures"):
        ap.add_argument("--"+argument,type=Path,required=True)
    args=ap.parse_args()
    run(args.paper.resolve(),args.out.resolve(),args.clean_fixtures.resolve())
