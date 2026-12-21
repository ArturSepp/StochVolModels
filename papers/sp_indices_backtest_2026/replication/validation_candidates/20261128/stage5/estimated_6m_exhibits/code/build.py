"""Build Stage 5 exhibits against the archived comparators for the estimated Nikkei replay."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


CASE = "estimated_6m"
REFS = ("baseline", "substitution_90d")
PROVENANCE = ["nky_input_basis", "nky_estimated", "quote_status", "anchor_date", "anchor_age_days",
              "nky_fit_status", "funded_contracts_issued_on_estimate", "return_endpoint_has_nky_estimate"]


def verify_inputs(rep, reference, replay, cash):
    digest = cash.digest
    frozen = json.loads((reference / "manifest.json").read_text())
    integrity = json.loads((rep / "validation_candidates/20261127/stage6/wheel_qualification/integrity.json").read_text())
    assert digest(reference / "manifest.json") == integrity["stages"]["stage5/paired_exhibits"]["manifest"]
    for folder, mapping in [(reference, frozen["outputs"]), (rep, frozen["replication_inputs"])]:
        for name, expected in mapping.items():
            assert digest(folder / name) == expected, name
    parent = json.loads((replay / "audit.json").read_text())
    for name, expected in parent["outputs"].items():
        assert digest(replay / name) == expected, name
    assert parent["official_qualified_dates"] == 0 and parent["estimated_methods"] == {"carry":6,"market_model":2891}
    files = ["brc_issues","brc_payments","brc_position_values","accrual_allocations","accrual_payments","accrual_unit_values"]
    return {"paired_stage5_manifest":digest(reference/"manifest.json"), "estimated_stage4_audit":digest(replay/"audit.json"),
            "replication_inputs":frozen["replication_inputs"], "reference_outputs_checked":len(frozen["outputs"]),
            "replay_ledger_sha256":{name:digest(replay/CASE/(name+".parquet")) for name in files}}


def tag_daily(root, replay):
    out = root / CASE
    src = pd.read_csv(replay/CASE/"daily_indices.csv", parse_dates=["date","anchor_date"],
                      dtype={"return_endpoint_has_nky_estimate":"boolean","return_uses_recovery":"boolean"})
    keys = ["date","series"]
    cols = keys + PROVENANCE
    daily = pd.read_parquet(out/"daily.parquet").merge(src[cols], on=keys, validate="m:1")
    assert len(daily) == 74980 and daily.nky_input_basis.notna().all()
    rolls = pd.read_parquet(out/"rolls.parquet")
    funding = rolls.pivot(index=["date","series","contract"], columns="basis", values="issued_size")
    assert funding.notna().all().all() and funding.cash_backed.gt(0).equals(funding.zero_carry.gt(0))
    provenance = pd.read_csv(replay/CASE/"issue_input_provenance.csv",parse_dates=["issue","anchor_date"])
    provenance = provenance[provenance.composition.eq("individual")].rename(columns={"issue":"date"})
    basket = provenance.asset.eq("basket")
    provenance.loc[basket,"contract"] = provenance.loc[basket,"date"].dt.strftime("%Y-%m-%d")
    cols = ["date","series","contract","funded","asset","nky_input_basis","nky_estimated","anchor_date"]
    rolls = rolls.merge(provenance[cols],on=["date","series","contract"],validate="m:1",how="left")
    assert rolls.funded.notna().all() and rolls.funded.eq(rolls.issued_size.gt(0)).all()
    rolls.to_parquet(out/"rolls.parquet",index=False)
    daily.to_parquet(out/"daily.parquet",index=False)
    methods = daily.drop_duplicates("date").set_index("date").sort_index().nky_input_basis
    assert methods.value_counts().to_dict()=={"market_model":2891,"frozen_provisional":852,"carry":6}
    for name, group in daily.groupby("basis"):
        g = group.set_index(keys).sort_index()
        s = src.set_index(keys).sort_index()
        assert g.index.equals(s.index)
        for col in ["nav_reconstructed","return_uses_recovery",*PROVENANCE]:
            pd.testing.assert_series_equal(g[col],s[col],check_dtype=False)
    return daily


def tag_intervals(out, daily, rep):
    close = daily.query("basis=='zero_carry' and series=='maturity_70'").set_index("date").sort_index()
    pairs = pd.read_csv(out/"sspa_intervals.csv",parse_dates=["day","previous_day"],float_precision="round_trip")
    for side, day in [("opening","previous_day"),("closing","day")]:
        for col in ["nky_input_basis","anchor_date","funded_contracts_issued_on_estimate"]:
            pairs[f"{side}_{col}"] = pairs[day].map(close[col])
    groups = [close.loc[a:b] for a,b in zip(pairs.previous_day,pairs.day)]
    for method in ["carry","market_model"]:
        pairs[method+"_closes"] = [g.nky_input_basis.eq(method).sum() for g in groups]
    pairs["any_estimate_in_interval"] = (pairs.carry_closes + pairs.market_model_closes).gt(0)
    pairs["any_open_contract_issued_on_estimate"] = [g.funded_contracts_issued_on_estimate.gt(0).any() for g in groups]
    assert pairs.uses_recovery.eq([g.nav_reconstructed.any() for g in groups]).all()
    pairs.to_csv(out/"sspa_intervals.csv",index=False)
    summary = pd.read_csv(out/"sspa_summary.csv",float_precision="round_trip").set_index("basis")
    for basis,g in pairs.query("joint_days==1").groupby("basis"):
        summary.loc[basis,"single_session_with_estimate"] = g.any_estimate_in_interval.sum()
        summary.loc[basis,"single_session_with_estimated_issue_outstanding"] = g.any_open_contract_issued_on_estimate.sum()
        assert len(g)==summary.at[basis,"single_session"]
    summary.to_csv(out/"sspa_summary.csv")
    shape = close[["nky_estimated","nky_input_basis","quote_status","anchor_date","anchor_age_days"]]
    for filename in ("saa_6040_levels","sspa_levels"):
        v = pd.read_csv(out/(filename+".csv"),parse_dates=["date"],float_precision="round_trip")
        v.merge(shape,on="date",how="left",validate="m:1").to_csv(out/(filename+".csv"),index=False)
    bal = pd.read_csv(rep/".market_cache/SPTGGUT_Index_PX_LAST.csv",index_col="date",parse_dates=True).iloc[:,0].reindex(close.index)
    valid = bal.notna() & bal.shift().notna()
    saa = pd.read_csv(out/"saa_6040.csv",float_precision="round_trip").set_index(["basis","series"])
    for key,g in daily.groupby(["basis","series"]):
        g = g.set_index("date").sort_index()
        assert int(valid.sum()) == saa.at[key,"adjacent_pairs"] and g.index.equals(valid.index)
        saa.loc[key,"estimate_endpoint_pairs"] = g.loc[valid,"return_endpoint_has_nky_estimate"].sum()
        leg = g.funded_contracts_issued_on_estimate.gt(0)
        saa.loc[key,"pairs_with_estimated_issue_outstanding"] = (leg | leg.shift(fill_value=False))[valid].sum()
    saa.to_csv(out/"saa_6040.csv")


def compare_tables(root, reference, daily, ex):
    out = root/CASE
    folders = {**{ref:reference/ref for ref in REFS},CASE:out}
    tables = [
        ("performance_stress", ["basis","series","window"], ["cagr","annual_vol","worst_drawdown","total_return","end_nav","flagged_returns"]),
        ("saa_6040", ["basis","series"], ["strategy_cagr","benchmark_cagr","beta","correlation","tracking_error","adjacent_pairs","recovery_pairs"]),
        ("underlying_exposures", ["basis","series","window","factor"], ["beta","correlation","observations"]),
        ("sspa_summary", ["basis"], ["including_cash_te","fully_funded_te","fully_funded_single_session","mean_opening_cash_weight",
                                   "strict_including_cash_te","strict_pairs","reconstructed_single_session","proxy_net_return","sspa_return"]),
        ("covered_decumulator", ["series","window"], ["cagr","total_return","worst_drawdown","annual_vol"])]
    for name, keys, fields in tables:
        data = {case:pd.read_csv(loc/(name+".csv"),float_precision="round_trip").set_index(keys).sort_index() for case,loc in folders.items()}
        e = data[CASE]
        out_table = pd.concat([d[fields].add_prefix(case+"_") for case,d in data.items()],axis=1)
        for ref in REFS:
            assert e.index.equals(data[ref].index)
            for col in ("start","end","first","last","sessions","adjacent_pairs","observations","factor_daily_variance","benchmark_variance","single_session","sspa_return","benchmark_cagr"):
                if col in e:
                    pd.testing.assert_series_equal(e[col],data[ref][col],check_exact=False,rtol=1e-11,atol=1e-13)
            out_table = out_table.join((e[fields]-data[ref][fields]).add_prefix(f"estimated_minus_{ref}_"))
        out_table.to_csv(root/("comparison_"+name+".csv"))
    price = daily.set_index(["basis","series","date"]).sort_index()
    stats=[]; risk=[]
    for ref in REFS:
        old = pd.read_parquet(folders[ref]/"daily.parquet").set_index(price.index.names).sort_index()
        assert old.index.equals(price.index)
        for (basis,series),g in price.groupby(level=["basis","series"]):
            est=g.droplevel(["basis","series"])
            ctrl=old.loc[(basis,series)]
            for window,(start,end) in {"history":(est.index[0],est.index[-1]),**ex.WINDOWS}.items():
                a,b=est.loc[start:end],ctrl.loc[start:end]
                pair = (a.daily_return-b.daily_return).iloc[1:]
                recovered = (a.return_uses_recovery | b.return_uses_recovery).iloc[1:]
                n_est=a.return_endpoint_has_nky_estimate.iloc[1:]
                risk.append(dict(reference=ref,basis=basis,series=series,window=window,pairs=len(pair),
                                 recovery_pairs=int(recovered.sum()),strict_pairs=int((~recovered).sum()),te=ex.te(pair),
                                 strict_te=ex.te(pair[~recovered]),estimate_endpoint_pairs=int(n_est.sum())))
                if ref==REFS[0]:
                    stats.append(dict(basis=basis,series=series,window=window,sessions=len(a),
                                      carry_closes=a.nky_input_basis.eq("carry").sum(),model_closes=a.nky_input_basis.eq("market_model").sum(),
                                      archived_closes=a.nky_input_basis.eq("frozen_provisional").sum(),estimate_endpoint_returns=n_est.sum(),
                                      closes_with_estimated_issue_outstanding=a.funded_contracts_issued_on_estimate.gt(0).sum(),
                                      reconstructed_navs=a.nav_reconstructed.sum(),recovery_returns=a.return_uses_recovery.iloc[1:].sum()))
    pd.DataFrame(risk).to_csv(root/"paired_tracking_error.csv",index=False)
    pd.DataFrame(stats).to_csv(out/"estimate_coverage.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--step",choices=["data","render","all"],default="all")
    args=parser.parse_args()
    rep=args.paper.resolve()/"replication"
    root=args.output.resolve()
    reference=rep/"validation_candidates/20261127/stage5/paired_exhibits"
    replay=rep/"validation_candidates/20261128/estimated_6m_replay"
    if root.exists() and any(root.iterdir()) and not (root/"candidate_inputs.json").is_file():
        parser.error("Select a new output directory or this candidate's previous build")
    sys.path.insert(0,str(reference/"code"))
    import cash_books as cash
    receipt=verify_inputs(rep,reference,replay,cash)
    root.mkdir(parents=True,exist_ok=True)
    receipt_path=root/"candidate_inputs.json"
    if receipt_path.exists():
        assert json.loads(receipt_path.read_text())==receipt
    else:
        cash.save_json(receipt_path,receipt)
    cash.ROOT, cash.PARENT, cash.CASES = root,replay,(CASE,)
    cash.verify_source = lambda: receipt
    import exhibit_data as ex
    import verify_exhibits as verifier
    if args.step in ("data","all"):
        src=reference/"inputs"
        (root/"inputs").mkdir(exist_ok=True)
        for file in ["bil_total_return.csv","cash_source.json"]:
            shutil.copyfile(src/file,root/"inputs"/file)
        cash.run()
        daily=tag_daily(root,replay)
        ex.run(CASE)
        tag_intervals(root/CASE,daily,rep)
        compare_tables(root,reference,daily,ex)
        checks=verifier.verify_cash(CASE,daily)
        cash.save_json(root/CASE/"cash_settlement_checks.json",checks)
        print("Daily books, estimate flags, SAA and benchmark comparisons verified",flush=True)
    if args.step in ("render","all"):
        from assemble import render
        render(root,reference,replay,cash,verifier)


if __name__=="__main__":
    main()
