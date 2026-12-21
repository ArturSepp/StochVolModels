"""Join estimate lineage to funded books and compare the three histories on identical dates."""
from pathlib import Path

import numpy as np
import pandas as pd

from stage4_books import file_hash, read, write


KEY = ["date", "series", "composition"]
FLAGS = ["nav_reconstructed", "return_uses_recovery"]
MEASURES = ["end_nav", "cagr", "volatility", "max_drawdown", "endpoint_return"]


def histories(root):
    return pd.concat([pd.read_csv(root / name, parse_dates=["date"], dtype={"return_uses_recovery": "boolean",
                                                                            "return_endpoint_has_nky_estimate": "boolean"})
                      for name in ("daily_indices.csv", "all_three_daily.csv")]).set_index(KEY).sort_index()


def issue_lineage(root, lineage):
    b = pd.read_parquet(root / "brc_issues.parquet").rename(columns={"label": "series", "day": "issue", "payment": "end"})
    b = b.assign(composition="individual", asset="basket", funded=b.issued,
                 contract=b.issue.astype(str) + "_" + b.series)
    a = pd.read_parquet(root / "accrual_allocations.parquet").rename(
        columns={"date": "issue", "name": "asset", "trade_id": "contract", "maturity": "end"})
    a["series"] = a.side + "_" + a.tier
    a["funded"] = a.issued_notional.gt(0)
    cols = ["issue", "end", "series", "composition", "asset", "contract", "funded"]
    frame = pd.concat([b[cols], a[cols]], ignore_index=True)
    for field in ("issue", "end"):
        frame[field] = pd.to_datetime(frame[field])
    frame = frame.merge(lineage[["nky_input_basis", "nky_estimated", "anchor_date"]], left_on="issue",
                        right_index=True, validate="m:1")
    frame.loc[~frame.asset.isin(["NKY", "basket"]), ["nky_input_basis", "nky_estimated", "anchor_date"]] = [
        "regional_input", False, pd.NaT]
    frame.to_csv(root / "issue_input_provenance.csv", index=False)
    return frame.loc[frame.funded & frame.nky_estimated]


def label_candidate(root):
    dates = pd.read_csv(root / "smile_lineage.csv", parse_dates=["date", "anchor_date"]).set_index("date")
    terms = issue_lineage(root, dates)
    for name in ("daily_indices.csv", "all_three_daily.csv"):
        path = root / name
        d = pd.read_csv(path, parse_dates=["date"], dtype={"return_uses_recovery": "boolean"})
        metadata = ["nky_input_basis", "nky_estimated", "quote_status", "anchor_date", "anchor_age_days", "nky_fit_status"]
        d = d.drop(columns=metadata, errors="ignore").merge(dates[metadata], left_on="date", right_index=True,
                                                           validate="m:1").sort_values(KEY)
        assert not d.qualified_nky_date.any() and d.nky_estimated.eq(~d.same_effective_inputs).all()
        d["funded_contracts_issued_on_estimate"] = 0
        for (series, composition), g in d.groupby(["series", "composition"]):
            subset = terms[(terms.series == series) & (terms.composition == composition)]
            # A contract is counted from funding until payment/maturity, including a stopped accrual.
            opened = np.searchsorted(np.sort(subset.issue.to_numpy()), g.date.to_numpy(), side="right")
            closed = np.searchsorted(np.sort(subset.end.to_numpy()), g.date.to_numpy(), side="right")
            d.loc[g.index, "funded_contracts_issued_on_estimate"] = opened - closed
        assert d.funded_contracts_issued_on_estimate.ge(0).all()
        previous = d.groupby(["series", "composition"]).nky_estimated.shift(fill_value=False)
        d["return_endpoint_has_nky_estimate"] = (d.nky_estimated | previous).astype("boolean").where(d.daily_return.notna())
        temp = path.with_suffix(".tmp")
        d.to_csv(temp, index=False)
        temp.replace(path)


def summarize(scenario, history, windows):
    rows = []
    for label, start, end in windows.itertuples(index=False, name=None):
        subset = history.loc[start:end].reset_index()
        for (series, comp), g in subset.groupby(["series", "composition"]):
            g = g.set_index("date").sort_index()
            assert g.index[0] == start and g.index[-1] == end
            nav = g.nav
            returns = g.daily_return.iloc[1:]
            np.testing.assert_allclose(nav.pct_change(fill_method=None).iloc[1:], returns, atol=1e-13, equal_nan=True)
            total = nav.iloc[-1] / nav.iloc[0] - 1
            if returns.notna().all():
                np.testing.assert_allclose((1+returns).prod()-1, total, atol=1e-12)
            drawdown = nav / nav.cummax() - 1
            rows.append(dict(scenario=scenario, window=label, series=series, composition=comp, start=start, end=end,
                             days=len(nav), missing_navs=nav.isna().sum(), end_nav=nav.iloc[-1], endpoint_return=total,
                             cagr=(1+total)**(365.25/(end-start).days)-1, volatility=returns.std()*np.sqrt(252),
                             max_drawdown=drawdown.min(), trough=drawdown.idxmin(),
                             reconstructed_navs=g.nav_reconstructed.sum(), affected_returns=g.return_uses_recovery.iloc[1:].sum()))
    return pd.DataFrame(rows)


def compare(paper, root, paired):
    rep = paper / "replication"
    destination = root.parent
    label_candidate(root)
    prior = read(paired / "manifest.json")
    integrity = read(rep / "validation_candidates/20261127/stage6/wheel_qualification/integrity.json")
    assert file_hash(paired / "manifest.json") == integrity["stages"]["stage4/paired_history"]["manifest"]
    for name, expected in integrity["wheels"].items():
        assert file_hash(rep / "wheels" / name) == expected, name
    for name, record in integrity["updates"].items():
        assert file_hash(rep / Path(name).name) == record["current"], name
    for name, expected in prior["frozen"].items():
        assert file_hash(rep / name) == expected, name
    source = pd.read_csv(paired / "performance_and_coverage.csv", parse_dates=["start","end"])
    windows = source[["window", "start", "end"]].drop_duplicates()
    frames = {}
    stats = []
    for name, loc in [("baseline", paired/"baseline"), ("substitution_90d", paired/"substitution_90d"), ("estimated_6m", root)]:
        if loc != root:
            for f in ("daily_indices.csv","all_three_daily.csv"):
                assert file_hash(loc / f) == prior["files"][f"{name}/{f}"]
        d = histories(loc)
        assert not d.index.has_duplicates and d.index.get_level_values("date").nunique() == 3749
        if frames:
            assert d.index.equals(frames["baseline"].index)
        frames[name] = d
        stats.append(summarize(name, d, windows))
    summary = pd.concat(stats, ignore_index=True)
    keys = ["scenario", "window", "series", "composition"]
    old = source.set_index(keys).sort_index()
    new = summary[summary.scenario.ne("estimated_6m")].set_index(keys).sort_index()
    assert new.index.equals(old.index)
    for col in MEASURES + ["reconstructed_navs","affected_returns"]:
        np.testing.assert_allclose(new[col], old[col], rtol=1e-11, atol=1e-12, equal_nan=True)
    summary.to_csv(destination / "performance_and_coverage.csv", index=False)
    wide = summary.set_index(keys)[MEASURES + ["reconstructed_navs","affected_returns","missing_navs"]].unstack("scenario")
    wide.columns = [f"{scenario}_{value}" for value, scenario in wide.columns]
    for reference in ("baseline", "substitution_90d"):
        for metric in MEASURES:
            diff = wide[f"estimated_6m_{metric}"] - wide[f"{reference}_{metric}"]
            scale = 1 if metric == "end_nav" else 10000
            units = "points" if metric == "end_nav" else "bp"
            wide[f"estimated_minus_{reference}_{metric}_{units}"] = scale * diff
    wide.reset_index().to_csv(destination / "index_comparison.csv", index=False)
    c = frames["estimated_6m"]
    first = c[c.nky_estimated].index.get_level_values("date").min()
    early = c.index.get_level_values("date") < first
    for col in ["nav", "daily_return", "cash", "strict_nav"]:
        np.testing.assert_allclose(c.loc[early, col], frames["baseline"].loc[early, col], rtol=1e-12, atol=1e-12, equal_nan=True)
    for flag in FLAGS:
        pd.testing.assert_series_equal(c.loc[early, flag], frames["baseline"].loc[early,flag])
    daily = pd.concat([v[["nav","daily_return",*FLAGS]].add_prefix(n + "_") for n,v in frames.items()], axis=1)
    for ref in ("baseline","substitution_90d"):
        daily["nav_difference_vs_" + ref] = c.nav - frames[ref].nav
    daily = daily.join(c[["nky_input_basis", "quote_status", "nky_estimated", "anchor_date",
                          "funded_contracts_issued_on_estimate","return_endpoint_has_nky_estimate"]])
    daily.to_parquet(destination / "daily_comparison.parquet")
    decisions = []
    for name, loc in (("baseline", paired/"baseline"), ("substitution_90d", paired/"substitution_90d"), ("estimated_6m", root)):
        b = pd.read_parquet(loc / "brc_issues.parquet")
        a = pd.read_parquet(loc / "accrual_issues.parquet")
        if name == "baseline":
            regional = a[a.name.ne("NKY")].set_index("trade_id").sort_index()
        else:
            check = a[a.name.ne("NKY")].set_index("trade_id").sort_index()
            pd.testing.assert_frame_equal(regional[["issued","strike_ratio"]], check[["issued","strike_ratio"]], check_dtype=False)
        decisions.append(dict(scenario=name, brc_issues=int(b.issued.sum()), brc_opportunities=len(b),
                              accrual_quotes_accepted=int(a.issued.sum()), accrual_opportunities=len(a),
                              nky_accrual_quotes_accepted=int(a.loc[a.name.eq("NKY"),"issued"].sum())))
    pd.DataFrame(decisions).to_csv(destination / "issuance_comparison.csv", index=False)
    ledger = read(root / "ledger_audit.json")
    lines = ["# Nikkei six-month sensitivity replay", "",
             "The four barrier reverse convertible indices and six accrual indices cover 3,749 joint sessions "
             "from 29 October 2010 to 24 November 2026. The scenario replaces the five duplicate-tenor Nikkei quotes "
             "on 2,897 dates. Six use the previous screened smile and 2,891 use the historical market model. "
             "Both methods retain the frozen 180-day forward. Six-month expiry and forward qualification is pending.", "",
             "| Index | Frozen CAGR | 90-day CAGR | Estimated CAGR | Change vs frozen (bp) | Change vs 90-day (bp) | Estimated max drawdown |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    individual = wide.xs(("full","individual"), level=("window","composition"))
    for s, v in individual.sort_index().iterrows():
        lines.append(f"| {s} | {v.baseline_cagr:.2%} | {v.substitution_90d_cagr:.2%} | {v.estimated_6m_cagr:.2%} "
                     f"| {v.estimated_minus_baseline_cagr_bp:+.1f} | {v.estimated_minus_substitution_90d_cagr_bp:+.1f} "
                     f"| {v.estimated_6m_max_drawdown:.2%} |")
    lines += ["", f"The candidate funded {decisions[-1]['brc_issues']} BRC issues and accepted "
              f"{decisions[-1]['nky_accrual_quotes_accepted']} Nikkei accrual quotes. "
              f"It has {ledger['reconstructed_navs']:,} reconstructed primary NAVs, "
              f"{ledger['affected_returns']:,} returns with a reconstructed endpoint and {ledger['missing_navs']:,} missing NAVs.",
              "", "The daily files identify each estimate, its method and anchor. They also count funded contracts "
              "issued on an estimated input that have yet to reach payment or maturity. This count includes stopped accruals. "
              "The reconstruction flags describe unit-mark recovery. Cash can retain effects of earlier estimates after a contract matures.",
              "", "[Index and stress-window comparison](index_comparison.csv) · [Issuance](issuance_comparison.csv) · "
              "[Three-way daily levels and flags](daily_comparison.parquet) · [Daily quote lineage](estimated_6m/smile_lineage.csv) · "
              "[Replay script](code/run_replay.py)"]
    (destination / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    outputs = [destination / s for s in ("index_comparison.csv","performance_and_coverage.csv","daily_comparison.parquet","spec.json")]
    outputs.extend(destination / s for s in ("issuance_comparison.csv","REPORT.md"))
    outputs.extend(root / s for s in ("daily_indices.csv","all_three_daily.csv","smile_lineage.csv","issue_input_provenance.csv",
                                      "fit_manifest.json","brc_receipt.json","accrual_receipt.json","ledger_audit.json"))
    write(destination / "audit.json",dict(first_estimate=str(first.date()), pre_estimate_series_days_checked=int(early.sum()),
          scenario="estimated_6m", official_qualified_dates=0, frozen_files_checked=len(prior["frozen"]),
          archived_wheels_checked=len(integrity["wheels"]), existing_stage6_file_updates_checked=len(integrity["updates"]),
          primary_series=10, companion_series=6, paired_rows=len(daily), frozen_forward_days=180,
          estimated_methods={"carry":6,"market_model":2891}, ledger=ledger,
          scripts={n:file_hash(Path(__file__).with_name(n)) for n in ("run_replay.py","compare_histories.py")},
          outputs={str(f.relative_to(destination)):file_hash(f) for f in outputs}))
