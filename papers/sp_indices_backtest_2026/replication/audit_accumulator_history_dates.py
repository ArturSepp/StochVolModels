"""Rebuild three dated funded portfolios from native closes, locked terms and timed PDE marks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_funding import LEVERAGE
from accumulator_history_inputs import load_inputs
from accumulator_history_pricing import Checkpoints, issue_book
from accumulator_inputs import audit_fits
from run_accumulator_events import publish
from run_accumulator_indices import WHEEL


def cash_and_pv(h, day, q, contract, benchmark):
    terms, schedule = contract
    if day == q.issue:
        return 0.0, 0.0
    fixings = schedule.fixings[schedule.fixings <= day]
    x = h.closes[q.name + "_PX_LAST"].reindex(fixings).to_numpy()
    direction = 1 if q.side == "accumulator" else -1
    valid = np.isfinite(x) & (x > 0)
    hit = np.logical_or.accumulate(valid & (direction * (x - terms.barrier) >= 0))
    uncertain = ~hit & np.logical_or.accumulate(~valid)
    spread = direction * (x / q.spot - q.strike_ratio)
    amount = (spread + np.minimum(spread, 0)) * q.notional / q.scheduled_fixings
    amount = np.where(hit, 0, np.where(uncertain, np.nan, amount))
    pay = schedule.payments.take(schedule.pay_index[: len(x)])
    due = pay <= day
    paid = amount[due].sum()
    tie = (pay[~due] - day).days.to_numpy() / 365
    fixed = amount[~due] @ np.exp(-h.market.panel.at[day, "rate"] * tie)
    if day >= q.maturity or hit.any():
        future = 0.0
    elif q.trade_id in benchmark.index:
        timed = benchmark.loc[q.trade_id]
        np.testing.assert_allclose(timed.fixed_unpaid_pv, fixed, atol=1e-11, equal_nan=True)
        future = timed.future_fixings_pv
    else:
        if h.coverage.at[(day, q.name), "inputs_ok"] and valid.all():
            raise ValueError(f"Missing independent PDE benchmark for {q.trade_id} on {day}")
        future = np.nan
    return paid, fixed + future


def account_summary(day, quotes, unit_results):
    """Reinvest settled cash in the issue-month account before applying that vintage's gains."""
    rows = []
    for side, group in quotes[quotes.issue <= day].groupby("side"):
        for policy in ("individual", "all_three"):
            for tier, gearing in LEVERAGE.items():
                slots = np.full(12, 100.0 / 12)
                marked = 0.0
                for issue, legs in group.groupby("issue", sort=True):
                    slot = issue.month - 1
                    budget = slots[slot] * gearing / 3
                    if budget <= 0 or (policy == "all_three" and not legs.issued.all()):
                        continue
                    for q in legs[legs.issued].itertuples():
                        paid, pv = unit_results[q.trade_id]
                        scale = budget / q.notional
                        if paid != 0:
                            slots[slot] += scale * paid
                        if pv != 0:
                            marked += scale * pv
                rows.append(
                    dict(
                        date=day,
                        side=side,
                        tier=tier,
                        composition=policy,
                        cash=slots.sum(),
                        positions_pv=marked,
                        nav=slots.sum() + marked,
                    )
                )
    return rows


def audit(cache, source, work, timing):
    h = load_inputs(cache, source, WHEEL)
    checks = audit_fits(h.market, h.fits)
    if not checks.matches.all():
        raise ValueError("Replay-wheel refits differ from the originating calibration archive")
    publish(timing / "fit_recheck", {"fit_validation": checks}, h.identity)
    with ProcessPoolExecutor(max_workers=1) as pool:
        store = Checkpoints(work / "valuations.sqlite3", h.identity, pool)
        try:
            quotes, contracts = issue_book(h, store)
        finally:
            store.db.close()
    sample = pd.read_csv(timing / "date_legs.csv", parse_dates=["day"])
    rows = []
    for day, part in sample.groupby("day"):
        marks = part.set_index("trade_id")
        unit_results = {
            q.trade_id: cash_and_pv(h, day, q, contracts[q.trade_id], marks)
            for q in quotes[quotes.issued & (quotes.issue <= day)].itertuples()
        }
        rows.extend(account_summary(day, quotes, unit_results))
    result = pd.DataFrame(rows)
    result.to_csv(timing / "independent_portfolios.csv", index=False)
    print(result.query("tier=='medium' and composition=='individual'").to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fit-source-manifest", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path(".accumulator_work"))
    p.add_argument("--timing", type=Path, default=Path("diagnostics/stage6_prepared"))
    a = p.parse_args()
    audit(a.cache, a.fit_source_manifest, a.work, a.timing)
