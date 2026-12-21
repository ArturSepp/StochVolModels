"""Reconcile booked payments and reinvested units against observed local-session fixings."""

import numpy as np
import pandas as pd

from svm_brc_inputs import NAMES, TIERS


def observed_redemption(issue, fixing, label, market, lows):
    initial = market.raw.reindex([issue])[list(NAMES)].iloc[0]
    final = market.raw.reindex([fixing])[list(NAMES)].iloc[0]
    if not np.isfinite(final).all() or not final.gt(0).all():
        return np.nan
    worst = float((final / initial).min())
    barrier, continuous = TIERS[label]
    if worst >= 1:
        return 1.0
    if worst <= barrier:
        return worst
    if not continuous:
        return 1.0
    unresolved = False
    observed = lows.loc[(lows.index > issue) & (lows.index <= fixing)]
    for name in NAMES:
        native = market.local[name]
        native = native[(native > issue) & (native <= fixing)]
        data = observed.reindex(native.union(observed.index))
        low, close = data[name + "_PX_LOW"], data[name + "_PX_LAST"]
        close_ok = close.gt(0) & np.isfinite(close)
        low_ok = low.gt(0) & np.isfinite(low) & (~close_ok | low.le(close))
        if (
            (low_ok & low.le(barrier * initial[name]))
            | (close_ok & close.le(barrier * initial[name]))
        ).any():
            return worst
        unresolved |= bool(((data.index.isin(native) | close_ok) & ~low_ok).any())
    return np.nan if unresolved else 1.0


def audit_settlements(market, lows, positions, issues):
    columns = [
        "day",
        "label",
        "issue",
        "fixing",
        "units",
        "coupon",
        "observed_redemption",
        "booked_value_per_face",
        "independent_payment",
        "payment_difference",
    ]
    events = []
    if len(positions):
        for r in positions[positions.day.eq(positions.payment)].itertuples():
            red = observed_redemption(
                pd.Timestamp(r.issue), pd.Timestamp(r.fixing), r.label, market, lows
            )
            expected = r.units * (r.coupon + red)
            if not np.isclose(
                r.report_value, r.coupon + red, atol=1e-11, rtol=0, equal_nan=True
            ):
                raise ArithmeticError(
                    f"Observed settlement differs for {r.label} issued {r.issue}, paid {r.day}"
                )
            events.append(
                dict(
                    day=r.day,
                    label=r.label,
                    issue=r.issue,
                    fixing=r.fixing,
                    units=r.units,
                    coupon=r.coupon,
                    observed_redemption=red,
                    booked_value_per_face=r.report_value,
                    independent_payment=expected,
                    payment_difference=r.units * r.report_value - expected,
                )
            )
    paid = pd.DataFrame(events, columns=columns)
    payments = {(r.day, r.label): r.independent_payment for r in paid.itertuples()}
    differences = []
    for label, rolls in issues.groupby("label"):
        cash = np.full(12, 100 / 12)
        for r in rolls.sort_values("day").itertuples():
            slot = pd.Timestamp(r.day).month - 1
            cash[slot] += payments.get((r.day, label), 0.0)
            if r.issued:
                differences.append(r.units - cash[slot])
                if not np.isclose(r.units, cash[slot], atol=1e-10, rtol=0):
                    raise ArithmeticError(f"Reinvestment differs on {r.day} {label}")
                cash[slot] = 0.0
    stats = dict(
        payment_events=len(paid),
        resolved_payments=int(paid.independent_payment.notna().sum()),
        max_payment_difference=float(paid.payment_difference.abs().max())
        if len(paid)
        else None,
        reinvestments_and_initial_issues_checked=len(differences),
        max_unit_difference=float(np.max(np.abs(differences))) if differences else None,
    )
    return paid, stats
