"""Compare the completed rolling archive with an earlier cutoff and independently timed marks."""

import argparse
from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

from run_accumulator_events import HERE
from accumulator_history_report import verify
from svm_brc_inputs import file_hash


def compare_prefix(history, prefix):
    """Compare raw and funded records through an independently replayed earlier cutoff."""
    manifests = [json.loads((p / "run_manifest.json").read_text()) for p in (history, prefix)]
    full, early = manifests
    for field in (
        "first",
        "feature_wheel",
        "source_manifest_sha256",
        "fit_rows_sha256",
        "valuation_config",
        "market_sha256",
        "closes_sha256",
        "leverage",
    ):
        if full[field] != early[field]:
            raise ValueError(f"Incompatible prefix specification at {field}")
    if early["cutoff"] > full["cutoff"]:
        raise ValueError("Prefix exceeds the history cutoff")
    checks = []
    for name, field in (
        ("indices", "date"),
        ("daily", "date"),
        ("by_name", "date"),
        ("allocations", "date"),
        ("issues", "issue"),
        ("marks", "date"),
        ("events", "date"),
        ("payments", "payment_date"),
        ("cash_journal", "date"),
        ("coverage", "date"),
    ):
        csv = name + ".csv"
        for p, m in zip((history, prefix), manifests, strict=True):
            if file_hash(p / csv) != m["outputs"][csv]:
                raise ValueError(f"Changed {p / csv}")
        subset = pd.read_csv(history / csv)
        subset = subset.loc[subset[field].le(early["cutoff"])].reset_index(drop=True)
        expected = pd.read_csv(prefix / csv)
        # Some numeric and date columns can be entirely empty in an early prefix.
        pd.testing.assert_frame_equal(
            subset, expected, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-13
        )
        checks.append(dict(table=name, cutoff=early["cutoff"], matching_rows=len(expected)))
    return pd.DataFrame(checks)


def compare_dates(history, timing):
    """Require one independently timed price for every stochastic solve on each selected day."""
    marks = pd.read_csv(history / "marks.csv")
    quotes = pd.read_csv(history / "issues.csv").set_index("trade_id")
    sample = pd.read_csv(timing / "date_legs.csv").rename(columns={"day": "date"})
    manifest = json.loads((history / "run_manifest.json").read_text())
    sample = sample[sample.date.between(manifest["first"], manifest["cutoff"])]
    marks = marks[marks.date.isin(sample.date.unique()) & marks.valuation_key.notna()]
    pair = marks.merge(
        sample,
        on=["date", "trade_id"],
        suffixes=("", "_timed"),
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not pair._merge.eq("both").all():
        raise ValueError("Independent date benchmark has a different population of active marks")
    np.testing.assert_array_equal(pair.status, pair.status_timed)
    for field in ("remaining_fixings", "grid_nodes", "substeps"):
        np.testing.assert_array_equal(pair[field], pair[field + "_timed"])
    np.testing.assert_allclose(pair.value, pair.pv, rtol=1e-13, atol=1e-12, equal_nan=True)
    for component in ("fixed_unpaid_pv", "future_fixings_pv"):
        np.testing.assert_allclose(
            pair[component], pair[component + "_timed"], rtol=1e-13, atol=1e-12, equal_nan=True
        )
    np.testing.assert_allclose(
        pair.trade_id.map(quotes.strike_ratio), pair.locked_strike, rtol=1e-13, atol=1e-12
    )
    quote_sample = pd.read_csv(timing / "date_quotes.csv").set_index("trade_id")
    quote_sample = quote_sample[quote_sample.day.between(manifest["first"], manifest["cutoff"])]
    source = quotes.loc[quotes.issue.isin(sample.date.unique()) & quotes.valuation_key.notna()]
    pd.testing.assert_index_equal(quote_sample.sort_index().index, source.sort_index().index)
    for field in ("quote_status", "grid_nodes", "substeps"):
        np.testing.assert_array_equal(quote_sample[field], source.loc[quote_sample.index, field])
    for field in ("strike_ratio", "par_pv"):
        np.testing.assert_allclose(
            quote_sample[field],
            source.loc[quote_sample.index, field],
            rtol=1e-13,
            atol=1e-12,
            equal_nan=True,
        )
    counted = pair.groupby("date").size().rename("matching_legs").to_frame()
    counted["matching_roll_quotes"] = (
        quote_sample.groupby("day").size().reindex(counted.index, fill_value=0)
    )
    return counted.reset_index()


def compare_portfolios(history, timing):
    ref = pd.read_csv(timing / "independent_portfolios.csv")
    funded = pd.read_csv(history / "daily.csv")
    manifest = json.loads((history / "run_manifest.json").read_text())
    ref = ref[ref.date.between(manifest["first"], manifest["cutoff"])]
    keys = ["date", "side", "tier", "composition"]
    matched = funded[funded.date.isin(ref.date.unique())].merge(
        ref, on=keys, how="outer", suffixes=("", "_ref"), validate="one_to_one", indicator=True
    )
    if not matched._merge.eq("both").all():
        raise ValueError("Date audit and published funded portfolios have different keys")
    for field in ("nav", "cash"):
        np.testing.assert_allclose(
            matched[field], matched[field + "_ref"], rtol=1e-12, atol=1e-10, equal_nan=True
        )
    np.testing.assert_allclose(
        matched.fixed_unpaid_pv + matched.future_fixings_pv,
        matched.positions_pv,
        rtol=1e-12,
        atol=1e-10,
        equal_nan=True,
    )
    return matched.groupby("date").size().rename("matching_portfolios").reset_index()


def compare_vintages(history, pilot):
    """Compare the three original dev6 vintages through the historical cutoff."""
    manifest = json.loads((history / "run_manifest.json").read_text())
    original = json.loads((pilot / "run_manifest.json").read_text())
    if manifest["stage4_manifest_sha256"] != file_hash(pilot / "run_manifest.json"):
        raise ValueError("Historical run points to a different Stage 4 pilot")
    records = []
    for name, keys, day in (
        ("issues", ["trade_id"], "issue"),
        ("events", ["trade_id", "date", "event"], "date"),
        ("payments", ["trade_id", "payment_date"], "payment_date"),
        ("marks", ["trade_id", "date"], "date"),
    ):
        filename = name + ".csv"
        if original["outputs"][filename] != file_hash(pilot / filename):
            raise ValueError(f"Changed pilot ledger: {filename}")
        expected = pd.read_csv(pilot / filename)
        expected = expected[expected[day] <= manifest["cutoff"]]
        actual = pd.read_csv(history / filename)
        if name == "issues":
            fields = [
                "issue",
                "maturity",
                "name",
                "side",
                "spot",
                "notional",
                "fit_status",
                "quote_status",
                "issued",
                "strike_ratio",
                "par_pv",
                "scheduled_fixings",
            ]
        else:
            fields = [c for c in expected.columns if c not in keys]
        vintages = actual.trade_id.str[:10].isin(original["issues"])
        if name == "marks":
            vintages &= actual.date.isin(original["mark_dates"])
            vintages &= actual.trade_id.isin(expected.trade_id)
        a = actual[vintages].set_index(keys)[fields].sort_index()
        e = expected.set_index(keys)[fields].sort_index()
        pd.testing.assert_frame_equal(
            a, e, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-10
        )
        records.append(dict(table=name, matching_rows=len(e)))
    return pd.DataFrame(records)


def pricing_cost(history, work):
    """Sum CPU for the exact checkpoint keys used in the published history."""
    keys = pd.concat(
        [
            pd.read_csv(history / f, usecols=["valuation_key"]).valuation_key
            for f in ("issues.csv", "marks.csv")
        ]
    ).dropna()
    path = (work / "valuations.sqlite3").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("CREATE TEMP TABLE used(key TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO used VALUES (?)", ((k,) for k in keys.unique()))
        result = pd.read_sql_query(
            "SELECT kind,COUNT(*) AS unique_solves,SUM(cpu_seconds)/3600 AS pricing_cpu_hours "
            "FROM valuations JOIN used USING(key) GROUP BY kind",
            db,
        )
    if result.unique_solves.sum() != keys.nunique():
        raise ValueError("A published valuation has no corresponding pricing checkpoint")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, default=HERE / "accumulator_results")
    p.add_argument("--prefix", type=Path, default=HERE / "accumulator_smoke")
    p.add_argument("--work", type=Path, default=HERE / ".accumulator_work")
    p.add_argument("--timing", type=Path, default=HERE / "diagnostics/stage6_prepared")
    a = p.parse_args()
    for name, check in (
        ("cash_nav_reconciliation", verify(a.history)),
        ("prefix_comparison", compare_prefix(a.history, a.prefix)),
        ("date_comparison", compare_dates(a.history, a.timing)),
        ("portfolio_comparison", compare_portfolios(a.history, a.timing)),
        ("vintage_comparison", compare_vintages(a.history, HERE / "accumulator_stage4")),
        ("pricing_cost", pricing_cost(a.history, a.work)),
    ):
        check.to_csv(a.timing / (name + ".csv"), index=False)
        print(check.to_string(index=False))
