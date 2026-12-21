"""Compare the installed autocall pricer with the frozen revision 30 Solactive replay.

Run with the current research interpreter from a source checkout. Pass --study
pointing to the paper directory or the verified private revision 30 study.
An optional --daily-notes CSV (also .gz) checks the independent archive of every
dated mark. No data or reference price from that file enters a valuation.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from stochvolmodels.pricers.autocall import price_autocall
from stochvolmodels.products.autocall import AutocallTerms


def reprice(market, book, order):
    """Group by remaining fixing days and price without the original model coefficients."""
    dates, note = book.dates, book.note
    today = market.dates.to_numpy("datetime64[D]").astype(int)
    obs = market.obs.astype("datetime64[D]").astype(int)
    ratios = market.spot[dates] / market.spot[market.starts[note]]
    remaining = obs[note] - today[dates, None]
    missed = (remaining <= 0).sum(axis=1)
    np.testing.assert_array_equal(missed, book.missed)
    principal, annuity = np.full((2, len(dates)), np.nan)
    n = obs.shape[1]
    new = dates == market.starts[note]
    coupons = np.full(len(market.starts), np.nan)
    batches_to_mark = []
    for k in range(n):
        idx = np.flatnonzero(missed == k)
        offsets = remaining[idx, k:]
        factors = market.discount(dates[idx], offsets)
        schedules, groups = np.unique(offsets, axis=0, return_inverse=True)
        groups = groups.ravel()
        sequence = np.argsort(groups)
        batches = np.split(sequence, np.flatnonzero(np.diff(groups[sequence])) + 1)
        for days, rows in zip(schedules, batches, strict=True):
            terms = AutocallTerms(observation_times=days / 365.0,
                                  coupon_years=np.arange(k + 1, n + 1))
            target = idx[rows]
            result = price_autocall(terms, ratios[target], factors[rows], volatility=0.18,
                                    decrement=0.02, overhedge=0.03, order=order)
            principal[target] = result.principal
            annuity[target] = result.annuity
            issue = new[target]
            if issue.any():
                coupons[note[target[issue]]] = result.issue_coupon(0.985)[issue]
            batches_to_mark.append((target, result))
        print(f"{k} missed coupons, {len(idx):,} marks, {len(schedules):,} schedules", flush=True)

    np.testing.assert_array_equal(note[new], np.arange(len(market.starts)))
    marks = np.full(len(dates), np.nan)
    for rows, result in batches_to_mark:
        marks[rows] = result.pv(coupons[note[rows]])
    np.testing.assert_allclose(marks[new], 0.985, rtol=0, atol=1e-13)
    marks[new] = 1.0
    return replace(book, coupons=coupons, mark=marks, base=principal, annuity=annuity)


def compare(study, daily_notes, order):
    """Replay the untouched reference and compare every dated mark and self-financing NAV."""
    edition = study / "editions/20261221_benchmarks"
    inputs = edition / "inputs"
    sys.path[:0] = [str(edition / "autocall" / d) for d in ("historical", "futures")]
    import account
    import engine
    import market
    import roll

    underlying, _, _ = roll.reconstruct()
    m = market.load(underlying.SOUS20RC)
    reference = engine.generate(m)
    result = reprice(m, reference, order)
    replay = account.replay(m, result)
    issues = pd.read_csv(inputs / "weekly_issues.csv", parse_dates=["issue_date"])
    if (len(issues), len(result.mark), len(replay.nav)) != (1198, 468058, 5773):
        raise ValueError("Incomplete study history")
    np.testing.assert_array_equal(issues.issue_date, m.dates[m.starts])
    np.testing.assert_array_equal(issues.status, result.kind)
    checks = dict(issues=len(issues), marks=len(result.mark), dates=len(m.dates), order=order)

    def check(name, actual, expected, tolerance):
        """Track maximum differences in the units named by the field."""
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError(f"Missing values in {name}")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
        checks[name] = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))

    check("coupon_max_bp", result.coupons * 10000, issues.annual_coupon_pct * 100, 1e-5)
    check("principal_max_per_unit", result.base, reference.base, 1e-9)
    check("annuity_max_years", result.annuity, reference.annuity, 1e-9)
    check("mark_max_per_100", result.mark * 100, reference.mark * 100, 1e-7)
    if daily_notes:
        archive = pd.read_csv(daily_notes, parse_dates=["date"]).set_index(["date", "note_id"])
        key = pd.MultiIndex.from_arrays([m.dates[result.dates], result.note + 1])
        if len(archive) != len(key) or not key.is_unique or not archive.index.is_unique:
            raise ValueError("Daily note keys differ")
        archive = archive.loc[key]
        np.testing.assert_array_equal(archive.missed, result.missed)
        check("archived_mark_max_per_100", result.mark * 100, archive.mark_per100, 1e-7)
    prior = pd.read_csv(inputs / "comparison.csv", index_col="date", parse_dates=True)
    check("nav_max_points", replay.nav.model, prior.loc[replay.nav.index, "SOLATCLU"], 1e-6)
    live = np.flatnonzero(result.dates == len(m.dates) - 1)
    holdings = pd.read_csv(inputs / "final_holdings.csv", parse_dates=["issue_date"])
    np.testing.assert_array_equal(m.dates[m.starts[result.note[live]]], holdings.issue_date)
    check("final_replay_max_per_100", result.mark[live] * 100, holdings.replay_mark_per100, 1e-7)
    actual = holdings.actual_mark_per100.to_numpy()
    old = m.starts[result.note[live]] < len(m.dates) - 1
    checks["composition_existing_notes"] = int(old.sum())
    checks["composition_coupon_mae_bp"] = float(np.mean(np.abs(
        10000 * result.coupons[result.note[live]] - 100 * holdings.actual_coupon_pct.to_numpy())))
    checks["composition_mark_mae_bp"] = float(np.mean(np.abs(
        result.mark[live][old] * 100 - actual[old])) * 100)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--daily-notes", type=Path)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = compare(args.study.resolve(), args.daily_notes, args.order)
    summary = json.dumps(receipt, indent=2)
    print(summary)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(summary + "\n")
