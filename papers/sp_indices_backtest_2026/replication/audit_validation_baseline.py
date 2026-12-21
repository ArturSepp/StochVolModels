"""Audit the frozen structured-product index release without writing to its input directories.

Run from the paper folder with the repository interpreter. Each invocation creates a
fresh candidate evidence directory. Exit 2 means required frozen evidence is missing.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


STRIKES = (80, 90, 100, 110, 120)
NAMES = ("NKY", "SPX", "SX5E")
SOURCE_FIELDS = [f"180_{strike}_source" for strike in STRIKES]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(rep):
    def manifest(name):
        return json.loads((rep / name / "run_manifest.json").read_text())

    brc = manifest("svm_results")
    accrual = manifest("accumulator_results")
    recovery = manifest("recovered_history")
    expected = dict(recovery["inputs"])
    for directory, record in (("recovered_history", recovery), ("accumulator_results", accrual)):
        expected.update({f"{directory}/{name}": value for name, value in record["outputs"].items()})
    expected.update({
        ".market_cache/market.csv": brc["market_sha256"],
        ".market_cache/local_closes_lows.csv": brc["lows_sha256"],
        "wheels/stochvolmodels-2.21.0.dev5-py3-none-any.whl": brc["packages"]["wheel_sha256"],
        "wheels/stochvolmodels-2.21.0.dev6+stage6.1-py3-none-any.whl":
            accrual["feature_wheel"]["wheel_sha256"],
    })
    paths = set(expected) | {
        ".market_cache/SPTGGUT_Index_PX_LAST.csv", "recovered_history/run_manifest.json",
        "svm_results/coverage.csv", "svm_results/daily_attribution.csv",
        "diagnostics/stress_marks/stress_summary.csv", "run_multi_asset_factsheet.py",
        "../paper/sp_indices_backtest_2026.pdf", "../paper/figures/multi_asset_factsheet.pdf",
    }
    for pattern in ("*.py", "wheels/*.whl"):
        paths.update(path.relative_to(rep).as_posix() for path in rep.glob(pattern))
    records = {}
    for name in sorted(paths):
        path = rep / name
        if name.startswith("../paper/") and not path.is_file():
            path = rep.parent / "paper_archive" / name.removeprefix("../paper/")
        actual = digest(path) if path.is_file() else None
        status = ("missing" if actual is None else "fingerprinted" if name not in expected
                  else "matched" if actual == expected[name] else "mismatch")
        records[name] = dict(expected_sha256=expected.get(name), sha256=actual, status=status)
    return records


def audit_histories(rep, calendar):
    recovered = pd.read_csv(rep / "recovered_history/daily_indices.csv", dtype={
        "nav_reconstructed": "boolean", "return_uses_recovery": "boolean",
    }).sort_values(["series", "date"])
    strict = []
    for name, col in (("svm_results/daily_indices.csv", "day"),
                      ("accumulator_results/indices.csv", "date")):
        frame = pd.read_csv(rep / name).set_index(col).filter(regex="_nav$")
        frame.columns = frame.columns.str.removesuffix("_nav")
        strict.append(frame)
    baseline = pd.concat(strict, axis=1, verify_integrity=True)
    groups = recovered.groupby("series")
    for name, frame in groups:
        if frame.date.tolist() != calendar or not np.allclose(
                frame.published_nav, baseline.loc[calendar, name], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"Strict ledger or valuation calendar differs for {name}")
    missing = recovered.published_nav.isna()
    previous = missing.groupby(recovered.series).shift().astype("boolean")
    adjacent = (missing | previous).mask(previous.isna())
    if (not recovered.nav_reconstructed.equals(missing.astype("boolean"))
            or not recovered.return_uses_recovery.equals(adjacent)
            or not np.allclose(groups.nav.pct_change(fill_method=None), recovered.daily_return,
                               rtol=0, atol=1e-12, equal_nan=True)):
        raise ValueError("Reconstruction flags or consecutive NAV returns disagree")
    totals = dict(joint_sessions=len(calendar), series=groups.ngroups, rows=len(recovered),
                  reconstructed_navs=int(missing.sum()), affected_returns=int(adjacent.sum()))
    if totals != dict(joint_sessions=3749, series=10, rows=37490,
                      reconstructed_navs=6402, affected_returns=9229):
        raise ValueError(f"Frozen history counts differ: {totals}")
    return recovered, totals


def source_comparisons(market, name):
    """Nullable five-strike comparisons on raw observation dates, before carry."""
    frame = pd.DataFrame(index=market.index)
    target = market[[f"{name}_180_{k}" for k in STRIKES]].to_numpy(dtype=float)
    for days in (90, 360):
        control = market[[f"{name}_{days}_{k}" for k in STRIKES]].to_numpy(dtype=float)
        complete = np.isfinite(target).all(axis=1) & np.isfinite(control).all(axis=1)
        matched = pd.Series((target == control).all(axis=1), index=market.index, dtype="boolean")
        frame[f"equal_{days}"] = matched.where(complete)
    frame["equal_either"] = frame.equal_90 | frame.equal_360
    return frame


def audit_sources(rep, calendar, market):
    lineage = pd.read_csv(rep / "accumulator_results/coverage.csv").set_index(["name", "date"])
    brc = pd.read_csv(rep / "svm_results/coverage.csv").set_index("day")
    frames, counts = [], {}
    for name in NAMES:
        frame = lineage.loc[name].loc[calendar, ["fit_status", "180_F_source", *SOURCE_FIELDS]].copy()
        frame["name"] = name
        if not np.array_equal(frame.fit_status.to_numpy(), brc.loc[calendar, f"{name}_fit"].to_numpy()):
            raise ValueError(f"Accrual and BRC fit status disagree for {name}")
        for field in ["180_F_source", *SOURCE_FIELDS]:
            age = (pd.to_datetime(frame.index.to_series()) - pd.to_datetime(frame[field])).dt.days
            if (age.notna() & ~age.between(0, 5)).any():
                raise ValueError(f"Invalid carry in {name} {field}")
        if market is not None:
            comparisons = source_comparisons(market, name)
            frame = frame.join(comparisons)
            for key, field in zip([*(str(k) for k in STRIKES), "F"], [*SOURCE_FIELDS, "180_F_source"]):
                quotes = market[f"{name}_180_{key}"]
                dates = pd.to_datetime(quotes.index)
                valid = np.isfinite(quotes) & (quotes > 0)
                observed = pd.Series(dates, index=dates).where(valid.to_numpy())
                days = pd.date_range(dates.min(), dates.max())
                used = observed.reindex(days).ffill(limit=5).reindex(pd.to_datetime(calendar))
                if not np.array_equal(used.to_numpy(), pd.to_datetime(frame[field]).to_numpy(),
                                      equal_nan=True):
                    raise ValueError(f"Source dates disagree with archived carry: {name} {field}")
                if key != "F":
                    frame[f"{key}_source_equal_either"] = frame[field].map(comparisons.equal_either)
            counts[name] = {k: int(frame[k].sum()) for k in comparisons}
            counts[name]["incomplete_three_tenor_comparisons"] = int(
                frame[["equal_90", "equal_360"]].isna().any(axis=1).sum())
            counts[name]["accepted_fits_equal_either"] = int(
                (frame.fit_status.eq("ok") & frame.equal_either).sum())
        frames.append(frame.reset_index())
    if market is not None and (counts["NKY"]["equal_90"], counts["NKY"]["equal_either"]) != (2878, 2897):
        raise ValueError(f"Frozen Nikkei comparison differs: {counts['NKY']}")
    return pd.concat(frames, ignore_index=True), counts or None


def exposure_panel(rep, histories, sources):
    brc = pd.read_csv(rep / "svm_results/daily_attribution.csv")
    brc = brc.rename(columns={"day": "date", "label": "series", "lines": "funded_lines"})
    issues = pd.read_csv(rep / "svm_results/issuance_coupons.csv").rename(
        columns={"day": "date", "label": "series", "issued": "issue_funded"})
    brc = brc[["date", "series", "funded_lines"]].merge(
        issues[["date", "series", "issue_funded"]], how="left", validate="one_to_one")
    brc["live_lines"] = brc.funded_lines
    accrual = pd.read_csv(rep / "accumulator_results/by_name.csv")
    allocations = pd.read_csv(rep / "accumulator_results/allocations.csv")
    accrual = accrual.loc[accrual.name.eq("NKY") & accrual.composition.eq("individual")].copy()
    allocations = allocations.loc[allocations.name.eq("NKY") & allocations.composition.eq("individual")].copy()
    keys = ["date", "side", "tier"]
    allocations["issue_funded"] = allocations.funding_status.eq("funded")
    accrual = accrual.merge(allocations[[*keys, "issue_funded"]], how="left", validate="one_to_one")
    accrual["series"] = accrual.side + "_" + accrual.tier
    accrual = accrual.rename(columns={"funded_legs": "funded_lines", "live_legs": "live_lines"})
    exposures = pd.concat([brc, accrual[brc.columns]], ignore_index=True)
    keys = ["date", "series"]
    panel = histories[[*keys, "nav_reconstructed", "return_uses_recovery"]].merge(
        exposures, on=keys, how="left", validate="one_to_one")
    if panel[["funded_lines", "live_lines"]].isna().any().any():
        raise ValueError("Missing funded position coverage")
    return panel.merge(sources.loc[sources.name.eq("NKY")].drop(columns="name"), on="date",
                       how="left", validate="many_to_one")


def run(paper, output_parent):
    rep = paper.resolve() / "replication"
    now = datetime.now(timezone.utc)
    output = output_parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    files = inventory(rep)
    missing = [name for name, item in files.items() if item["status"] == "missing"]
    mismatches = [name for name, item in files.items() if item["status"] == "mismatch"]
    if mismatches:
        raise ValueError(f"Frozen input fingerprints differ: {mismatches}")
    calendar = pd.read_csv(rep / "svm_results/coverage.csv", usecols=["day"]).day.tolist()
    if calendar != sorted(set(calendar)):
        raise ValueError("Invalid joint-session calendar")
    histories, totals = audit_histories(rep, calendar)
    market_file = ".market_cache/market.csv"
    market = None if market_file in missing else pd.read_csv(rep / market_file, index_col="date")
    if market is not None and (not market.index.is_unique or not market.index.is_monotonic_increasing):
        raise ValueError("Invalid raw observation calendar")
    sources, counts = audit_sources(rep, calendar, market)
    exposure_panel(rep, histories, sources).to_csv(output / "nky_book_exposure.csv", index=False)
    sources.to_csv(output / "source_dates.csv", index=False)
    result = dict(audited_utc=now.isoformat(), history_end=calendar[-1],
                  baseline_description="Research simulation with unverified Nikkei six-month tenor",
                  audit_status="incomplete" if missing else "reproduced",
                  missing=missing, ledger=totals, raw_tenor_counts=counts,
                  calendar_sha256=hashlib.sha256(("\n".join(calendar) + "\n").encode()).hexdigest(),
                  files=files)
    (output / "baseline_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    matches = sum(record["status"] == "matched" for record in files.values())
    observed = sum(record["status"] == "fingerprinted" for record in files.values())
    report = [
        "# Structured-product index baseline audit",
        f"Desktop evidence collected {now:%Y-%m-%d %H:%M} UTC.",
        "The November 2026 paper and USD 60/40 factsheet describe research simulations. "
        "The six-month tenor of the historical Nikkei volatility inputs remains unverified. "
        "The reconstruction flags describe valuations and their adjacent returns.",
        f"The two strict ledgers and the recovered history reconcile across {len(calendar):,} joint "
        f"sessions, from {calendar[0]} through {calendar[-1]}. Of {len(histories):,} closes across "
        f"ten strategies, {totals['reconstructed_navs']:,} required reconstruction. Recomputing the "
        f"two-endpoint flag from strict NAV availability identified {totals['affected_returns']:,} "
        "affected returns. Every stored flag and adjacent NAV return agreed.",
        f"{matches} files matched a previously recorded SHA-256. The audit also fingerprinted "
        f"{observed} files for this comparison. The JSON manifest identifies each file and its status.",
    ]
    if missing:
        report.append("Stage 0 remains open. Missing frozen files: " + ", ".join(f"`{f}`" for f in missing) + ".")
    if counts is None:
        report.append("The archive review reported 2,897 five-strike matches to either neighbouring "
                      "tenor and 2,878 to 90 days. This run could not recompute those counts.")
    else:
        report.append(f"The raw Nikkei five-strike comparison gives {counts['NKY']['equal_either']:,} "
                      f"joint sessions matching either neighbouring tenor and {counts['NKY']['equal_90']:,} "
                      "matching 90 days. Equality describes the quotes and does not identify their tenor.")
    report.extend([
        "The source-date table records the strict fit decision and dates of the five smile fields and "
        "the forward for each underlying. The book exposure table joins these fields for NKY to each "
        "published series and session. An empty issue flag means there was no roll. BRC lines are "
        "outstanding notes. The accrual columns count funded and live NKY legs in the individual-name "
        "allocation. A live position count shows exposure, even when the strict valuation failed.",
        "[Manifest](baseline_audit.json) · [Dated source records](source_dates.csv) · "
        "[Dated book exposure](nky_book_exposure.csv)",
    ])
    (output / "README.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print(output.resolve())
    print(json.dumps({k: result[k] for k in ("audit_status", "missing", "ledger", "raw_tenor_counts")}))
    return 2 if missing else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=Path.cwd())
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args()
    destination = args.output_parent or args.paper / "replication/validation_candidates/20261127/stage0"
    raise SystemExit(run(args.paper, destination))
