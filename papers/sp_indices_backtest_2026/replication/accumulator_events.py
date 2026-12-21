"""Replay one native-close trade into signed fixing amounts and scheduled USD payments.

All dates are post-close. Quantities and cash use the original scheduled notional and
fixing count. Funding, capital weights and return aggregation belong to the index ledger.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stochvolmodels.pricers.accumulator import value_accumulator
from stochvolmodels.products.accumulator import (
    AccumulatorDirection,
    AccumulatorState,
    AccumulatorTerms,
)
from accumulator_inputs import marginal_model
from svm_brc_inputs import MarketHistory

EVENT_COLUMNS = [
    "trade_id",
    "date",
    "event",
    "fixing_date",
    "payment_date",
    "source_date",
    "native_close",
    "signed_units",
    "fixed_cash",
    "payment",
    "known_payment",
    "status",
    "position_state",
    "history_complete",
]
PAYMENT_COLUMNS = [
    "payment_date",
    "known",
    "unknown",
    "expected",
    "payment",
    "known_payment",
    "trade_id",
    "error",
]


@dataclass(frozen=True)
class Schedule:
    issue: pd.Timestamp
    fixings: pd.DatetimeIndex
    payments: pd.DatetimeIndex
    pay_index: np.ndarray

    def terms(
        self, name: str, side: AccumulatorDirection, spot: float, notional: float
    ) -> AccumulatorTerms:
        upper = side == AccumulatorDirection.ACCUMULATOR
        return AccumulatorTerms(
            asset_id=name,
            currency="USD",
            direction=side,
            original_spot=spot,
            barrier=spot * (1.05 if upper else 0.95),
            notional=notional,
            fixing_times=(self.fixings - self.issue).days.to_numpy() / 365,
            payment_times=(self.payments - self.issue).days.to_numpy() / 365,
            payment_indices=self.pay_index,
        )


def make_schedule(
    issue: pd.Timestamp, maturity: pd.Timestamp, native: pd.DatetimeIndex, joint: pd.DatetimeIndex
) -> Schedule:
    if not (issue < maturity and issue in joint and maturity in joint):
        raise ValueError(f"Invalid joint issue or maturity: {issue}, {maturity}")
    fixings = native[(native > issue) & (native <= maturity)]
    if fixings.empty or not fixings.is_unique or not fixings.is_monotonic_increasing:
        raise ValueError("Invalid fixing calendar")
    last = pd.Series(fixings, index=fixings).groupby(fixings.to_period("M")).transform("max")
    loc = joint.searchsorted(last)
    if any(loc == len(joint)):
        raise ValueError("Payment calendar ends before the contractual payments")
    mapped = joint.take(loc)
    payments = mapped.unique()
    return Schedule(issue, fixings, payments, payments.get_indexer(mapped))


def trade_id(schedule: Schedule, terms: AccumulatorTerms) -> str:
    return f"{schedule.issue.date()}_{terms.asset_id}_{terms.direction.value}"


def replay(
    schedule: Schedule,
    terms: AccumulatorTerms,
    strike: float,
    closes: pd.Series,
    cutoff: pd.Timestamp,
) -> tuple[pd.DataFrame, AccumulatorState]:
    """Advance public SVM state and report uncertainty for each individual payment bucket."""
    if cutoff < schedule.issue or not closes.index.is_unique:
        raise ValueError("Require a post-issue cutoff and unique native observations")
    state = AccumulatorState.at_issue(terms, str(schedule.issue.date()))
    fix_index = dict(zip(schedule.fixings, range(len(schedule.fixings))))
    pay_index = dict(zip(schedule.payments, range(len(schedule.payments))))
    unknown = np.zeros(len(schedule.payments), dtype=bool)
    direction = 1 if terms.direction == AccumulatorDirection.ACCUMULATOR else -1
    base_units = terms.notional / (terms.original_spot * len(schedule.fixings))
    trade = trade_id(schedule, terms)
    rows = []
    dates = schedule.fixings.union(schedule.payments)
    for date in dates[dates <= cutoff]:
        j, p = fix_index.get(date), pay_index.get(date)
        before = state
        raw = closes.get(date, np.nan) if j is not None else np.nan
        valid = pd.notna(raw) and np.isfinite(raw) and raw > 0
        close = raw if valid else np.nan
        state, paid = state.advance(
            terms,
            asof=str(date.date()),
            elapsed=(date - schedule.issue).days / 365,
            closes=[] if j is None else [close],
            strike_ratio=strike,
        )
        life = (
            "stopped"
            if state.stopped
            else "matured"
            if date >= schedule.fixings[-1]
            else "live"
            if state.history_complete
            else "unresolved"
        )
        common = dict(
            trade_id=trade, date=date, position_state=life, history_complete=state.history_complete
        )
        if j is not None:
            bucket = schedule.pay_index[j]
            amount = units = 0.0
            if before.stopped:
                status = "cancelled"
            elif valid and terms.knocked_out(close):
                status = "knock_out"
            elif not valid or not before.history_complete:
                units = amount = np.nan
                unknown[bucket] = True
                status = "missing_close" if not valid else "uncertain_survival"
            else:
                status = "fixed"
                units = (
                    direction
                    * base_units
                    * (1 + int(direction * (close / terms.original_spot - strike) < 0))
                )
                # Read the booked increment, including a same-day ex-payment transfer.
                amount = state.fixed_unpaid[bucket] - before.fixed_unpaid[bucket]
                if p == bucket:
                    amount += paid
            rows.append(
                {
                    **common,
                    "event": "fixing",
                    "fixing_date": date,
                    "payment_date": schedule.payments[bucket],
                    "source_date": date if pd.notna(raw) else pd.NaT,
                    "native_close": raw,
                    "signed_units": units,
                    "fixed_cash": amount,
                    "payment": np.nan,
                    "known_payment": np.nan,
                    "status": status,
                }
            )
        if p is not None:
            rows.append(
                {
                    **common,
                    "event": "payment",
                    "fixing_date": pd.NaT,
                    "payment_date": date,
                    "source_date": pd.NaT,
                    "native_close": np.nan,
                    "signed_units": np.nan,
                    "fixed_cash": np.nan,
                    "payment": np.nan if unknown[p] else paid,
                    "known_payment": paid,
                    "status": "unresolved_payment" if unknown[p] else "settled",
                }
            )
    if state.asof != str(cutoff.date()):
        state, _ = state.advance(
            terms,
            asof=str(cutoff.date()),
            elapsed=(cutoff - schedule.issue).days / 365,
            closes=[],
            strike_ratio=strike,
        )
    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for field in ("date", "fixing_date", "payment_date", "source_date"):
        events[field] = pd.to_datetime(events[field]).astype("datetime64[ns]")
    return events, state


def independent_payments(
    schedule: Schedule,
    terms: AccumulatorTerms,
    strike: float,
    closes: pd.Series,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Rebuild monthly settlements from raw closes, without using the SVM state or ledger."""
    days = schedule.fixings[schedule.fixings <= cutoff]
    x = closes.reindex(days).to_numpy(dtype=float)
    d = 1 if terms.direction == AccumulatorDirection.ACCUMULATOR else -1
    valid = np.isfinite(x) & (x > 0)
    hit = np.logical_or.accumulate(valid & (d * (x - terms.barrier) >= 0))
    uncertain = ~hit & np.logical_or.accumulate(~valid)
    y = d * (x / terms.original_spot - strike)
    cash = np.where(
        hit | uncertain, 0.0, (y + np.minimum(y, 0.0)) * terms.notional / len(schedule.fixings)
    )
    table = pd.DataFrame(
        dict(
            payment_date=schedule.payments[schedule.pay_index[: len(days)]],
            known=cash,
            unknown=uncertain,
        )
    )
    grouped = table.groupby("payment_date").agg(known=("known", "sum"), unknown=("unknown", "any"))
    return grouped.loc[:cutoff].assign(expected=lambda x: x.known.mask(x.unknown))


def reconcile(
    schedule: Schedule,
    terms: AccumulatorTerms,
    strike: float,
    closes: pd.Series,
    cutoff: pd.Timestamp,
    events: pd.DataFrame,
) -> pd.DataFrame:
    expected = independent_payments(schedule, terms, strike, closes, cutoff)
    actual = events.loc[events.event.eq("payment")].set_index("payment_date")
    if not np.array_equal(
        actual.index.to_numpy(dtype="datetime64[ns]"),
        expected.index.to_numpy(dtype="datetime64[ns]"),
    ):
        raise ValueError(f"Payment keys differ for {trade_id(schedule, terms)}")
    result = expected.assign(
        payment=actual.payment.astype(float), known_payment=actual.known_payment.astype(float)
    )
    if not np.allclose(
        result.known, result.known_payment, atol=1e-10, rtol=1e-12
    ) or not np.allclose(result.expected, result.payment, atol=1e-10, rtol=1e-12, equal_nan=True):
        raise ValueError(f"Payment reconciliation failed for {trade_id(schedule, terms)}")
    return result.assign(
        trade_id=trade_id(schedule, terms), error=result.payment - result.expected
    ).reset_index()


def mark(
    schedule: Schedule,
    terms: AccumulatorTerms,
    state: AccumulatorState,
    strike: float,
    market: MarketHistory,
    fits: dict,
    coverage: pd.DataFrame,
) -> dict:
    """Mark after native events. Known cash on a stopped trade requires only its USD discount."""
    date = pd.Timestamp(state.asof)
    ids = state.outstanding_payments(terms)
    live = not state.stopped and state.next_fixing(terms) < len(schedule.fixings)
    if not state.history_complete:
        return {
            "status": "unresolved_history",
            "value": np.nan,
            "future_fixings_pv": np.nan if live else 0.0,
            "fixed_unpaid_pv": np.nan,
        }
    rate = market.panel.at[date, "rate"] if len(ids) else 0.0
    if not np.isfinite(rate):
        return {
            "status": "missing_discount",
            "value": np.nan,
            "future_fixings_pv": np.nan if live else 0.0,
            "fixed_unpaid_pv": np.nan if np.any(state.fixed_unpaid) else 0.0,
        }
    if live and not coverage.loc[(date, terms.asset_id), "inputs_ok"]:
        return {
            "status": "missing_live_market",
            "value": np.nan,
            "fixed_unpaid_pv": float(
                state.fixed_unpaid[ids] @ np.exp(-rate * (terms.payment_times[ids] - state.elapsed))
            ),
        }
    model = (
        marginal_model(market, fits, coverage, date, terms.asset_id, schedule.fixings[-1])
        if live
        else None
    )
    v = value_accumulator(
        terms,
        state,
        model,
        strike_ratio=strike,
        discount_currency="USD",
        discount_factors=np.exp(-rate * (terms.payment_times[ids] - state.elapsed)),
    )
    return {
        "status": str(v.status),
        "value": v.value,
        "future_fixings_pv": v.future_fixings_pv,
        "fixed_unpaid_pv": v.fixed_unpaid_pv,
    }
