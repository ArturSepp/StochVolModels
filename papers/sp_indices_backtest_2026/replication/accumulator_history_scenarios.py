"""Requote barrier distance and volatility after month six on historical SPX issues."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_events import reconcile, replay
from accumulator_history_inputs import load_inputs
from accumulator_inputs import marginal_model
from run_accumulator_events import HERE, publish
from run_accumulator_indices import WHEEL
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pricers.accumulator import quote_accumulator_strike
from stochvolmodels.products.accumulator import AccumulatorDirection


def requote(args):
    day, terms, model, dfs, schedule, native, label, distance, extension = args
    surface = model.surfaces[0]
    if extension != 1.0:
        t = surface.times[0]
        surface = LocalVolSurface(
            np.array([t, terms.fixing_times[-1]]),
            surface.grid,
            np.vstack((surface.values[0], extension * surface.values[0])),
        )
        model = replace(model, surfaces=(surface,))
    sign = 1 if terms.direction == AccumulatorDirection.ACCUMULATOR else -1
    terms = replace(terms, barrier=terms.original_spot * (1 + sign * distance))
    q = quote_accumulator_strike(terms, model, discount_factors=dfs, discount_currency="USD")
    row = dict(
        issue=day,
        name=terms.asset_id,
        side=terms.direction.value,
        scenario=label,
        barrier_distance=distance,
        post_180d_vol_multiplier=extension,
        quote_status=str(q.status),
        strike_ratio=q.strike_ratio,
        scheduled_notional=terms.notional,
    )
    if q.status == "ok":
        events, state = replay(schedule, terms, q.strike_ratio, native, schedule.fixings[-1])
        cash = reconcile(schedule, terms, q.strike_ratio, native, schedule.fixings[-1], events)
        touch = events[events.status.eq("knock_out")]
        row.update(
            realized_cash=cash.payment.sum(skipna=False),
            history_complete=state.history_complete,
            knock_out=touch.date.min(),
            accrued_fixings=int(events.status.eq("fixed").sum()),
        )
    print(day, terms.direction.value, label, q.status, flush=True)
    return row


def controls(schedule, terms):
    side = terms.direction
    d = 1 if side == AccumulatorDirection.ACCUMULATOR else -1
    n = len(schedule.fixings)
    adverse = np.linspace(0.2 / n, 0.2, n)
    x = terms.original_spot * (1 - d * adverse)
    closes = pd.Series(x, index=schedule.fixings)
    events, _ = replay(schedule, terms, 1.0, closes, schedule.fixings[-1])
    paid = reconcile(schedule, terms, 1.0, closes, schedule.fixings[-1], events)
    fix = events[events.event == "fixing"]
    expected = -terms.notional * 2 * adverse.mean()
    units = 2 * d * terms.notional / (terms.original_spot * n)
    np.testing.assert_allclose(fix.signed_units, units)
    np.testing.assert_allclose(paid.payment.sum(), expected, atol=1e-11)
    return dict(
        side=side.value,
        scheduled_fixings=n,
        base_units=abs(units) / 2,
        signed_units_each_fixing=units,
        final_spot_ratio=x[-1] / terms.original_spot,
        payment=paid.payment.sum(),
        independent_cash=expected,
    )


def run(cache, source, output, workers):
    h = load_inputs(cache, source, WHEEL)
    scenarios = [
        ("baseline", 0.05, 1.0),
        ("near_barrier", 0.03, 1.0),
        ("far_barrier", 0.07, 1.0),
        ("lower_extension", 0.05, 0.85),
        ("higher_extension", 0.05, 1.15),
    ]
    tasks, checks = [], []
    for date, side in (
        ("2020-01-31", AccumulatorDirection.ACCUMULATOR),
        ("2024-01-31", AccumulatorDirection.DECUMULATOR),
    ):
        issue = pd.Timestamp(date)
        schedule = h.schedule(issue, "SPX")
        terms = schedule.terms("SPX", side, h.market.panel.at[issue, "SPX"], 100.0)
        model = marginal_model(h.market, h.fits, h.coverage, issue, "SPX", schedule.fixings[-1])
        df = np.exp(-h.market.panel.at[issue, "rate"] * terms.payment_times)
        native = h.closes.SPX_PX_LAST.loc[issue : schedule.fixings[-1]]
        tasks.extend(
            (date, terms, model, df, schedule, native, label, barrier, extension)
            for label, barrier, extension in scenarios
        )
        checks.append(controls(schedule, terms))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        prices = pd.DataFrame(pool.map(requote, tasks))
    reference = prices[prices.scenario == "baseline"].set_index("side")
    prices["strike_change_bp"] = (
        prices.strike_ratio - prices.side.map(reference.strike_ratio)
    ) * 1e4
    prices["cash_change_usd"] = prices.realized_cash - prices.side.map(reference.realized_cash)
    publish(
        output,
        dict(term_sensitivities=prices, adverse_controls=pd.DataFrame(checks)),
        dict(**h.identity, base_notional=100.0, underlying="SPX"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fit-source-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "accumulator_stage6_scenarios")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.cache, a.fit_source_manifest, a.output, a.workers)
