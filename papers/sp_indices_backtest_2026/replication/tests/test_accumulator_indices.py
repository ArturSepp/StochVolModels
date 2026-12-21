"""Acceptance cases for funded zero-premium contracts, signed cash and consecutive returns."""

import numpy as np
import pandas as pd
import pytest

from accumulator_events import make_schedule, replay
from accumulator_funding import funded_indices, prepare_unit_closes
from funded_accounts import consecutive_returns
from stochvolmodels.products.accumulator import AccumulatorDirection
from svm_brc_inputs import NAMES


CAL = pd.to_datetime(
    [
        "2020-01-31",
        "2020-02-03",
        "2020-02-04",
        "2020-02-05",
        "2020-02-06",
        "2020-02-07",
        "2020-02-28",
        "2021-01-29",
        "2021-02-01",
        "2021-02-02",
        "2021-02-26",
        "2022-01-31",
    ]
)
DATES = CAL[:10]
FIRST = {
    "SPX": [102, 106, 104, 98, 94, 99, 100],
    "SX5E": [99, 98, 97, 96, 95, 99, 101],
    "NKY": [100, 101, 103, 104, 103, 105, 106],
}
SECOND = {"SPX": [99, 101, 100, 100], "SX5E": [101, 102, 100, 100], "NKY": [98, 99, 100, 100]}


def fixture(*, gap=False, missing_fix=False, depleted=False, overlap=False):
    quotes, events, marks = [], [], []
    vintages = [(CAL[0], CAL[7], FIRST), (CAL[7], CAL[-1], SECOND)]
    if overlap:
        vintages.append((CAL[6], CAL[10], SECOND))
    for issue, maturity, paths in vintages:
        schedule = make_schedule(issue, maturity, CAL, CAL)
        for side in AccumulatorDirection:
            for name in NAMES:
                terms = schedule.terms(name, side, 100.0, 100.0)
                tid = f"{issue.date()}_{name}_{side.value}"
                accepted = not (
                    issue == CAL[0]
                    and name == "NKY"
                    and side.value == "accumulator"
                    and not depleted
                )
                quotes.append(
                    dict(
                        trade_id=tid,
                        issue=issue,
                        maturity=maturity,
                        side=side.value,
                        name=name,
                        issued=accepted,
                        quote_status="ok" if accepted else "failed_fit",
                        spot=100.0,
                        notional=100.0,
                        strike_ratio=1.0 if accepted else np.nan,
                        scheduled_fixings=len(schedule.fixings),
                    )
                )
                if not accepted:
                    continue
                x = pd.Series(paths[name], index=schedule.fixings, dtype=float)
                if issue == CAL[0] and depleted:
                    x[:] = 1.0
                if issue == CAL[0] and missing_fix and name == "SPX":
                    x.iloc[0] = np.nan
                ledger, _ = replay(schedule, terms, 1.0, x, min(maturity, DATES[-1]))
                events.append(ledger)
                for day in DATES[(DATES > issue) & (DATES <= maturity)]:
                    if gap and day == CAL[3] and name == "SX5E":
                        continue
                    _, st = replay(schedule, terms, 1.0, x, day)
                    live = not st.stopped and st.next_fixing(terms) < len(schedule.fixings)
                    marks.append(
                        dict(
                            trade_id=tid,
                            date=day,
                            status="ok" if st.history_complete else "unresolved_history",
                            fixed_unpaid_pv=st.fixed_unpaid.sum(),
                            future_fixings_pv=0.5 if live else 0.0,
                        )
                    )
    return (
        pd.DataFrame(quotes),
        pd.concat(events, ignore_index=True),
        pd.DataFrame(marks),
        DATES,
        pd.Series(0.0, index=DATES),
    )


def book(frame, tier="medium", side="accumulator", policy="individual"):
    return frame.loc[frame.tier.eq(tier) & frame.side.eq(side) & frame.composition.eq(policy)]


def native_cash(prices, side, total_fixings):
    # Independent scalar cash journal per USD 1. The strike and original spot are both 100.
    direction = 1 if side == "accumulator" else -1
    result = 0.0
    for close in prices:
        if (side == "accumulator" and close >= 105) or (side == "decumulator" and close <= 95):
            break
        change = direction * (close - 100) / 100
        result += change * (2 if change < 0 else 1) / total_fixings
    return result


@pytest.fixture(scope="module")
def observed():
    return funded_indices(*fixture())


@pytest.mark.parametrize("side", ["accumulator", "decumulator"])
def test_final_nav_against_two_vintage_cash_journal(observed, side):
    for policy in ("individual", "all_three"):
        first_names = list(NAMES)
        if side == "accumulator":
            first_names = ["SPX", "SX5E"] if policy == "individual" else []
        for tier, multiple in (("low", 0.5), ("medium", 1.0), ("high", 1.5)):
            first_per_name = 100 / 12 * multiple / 3
            paid = first_per_name * sum(native_cash(FIRST[n], side, 7) for n in first_names)
            second_capital = 100 / 12 + paid
            second_per_name = multiple * second_capital / 3
            fixed = second_per_name * sum(native_cash(SECOND[n][:2], side, 4) for n in NAMES)
            future = 3 * second_per_name * 0.5 / 100
            series = book(observed["daily"], tier, side, policy).set_index("date")
            assert series.loc[CAL[0], "nav"] == pytest.approx(100.0)
            assert series.loc[CAL[0], "future_fixings_pv"] == 0
            final = series.loc[DATES[-1]]
            np.testing.assert_allclose(
                [final.cash, final.fixed_unpaid_pv, final.future_fixings_pv, final.nav],
                [100 + paid, fixed, future, 100 + paid + fixed + future],
                atol=1e-13,
            )
            issues = book(observed["allocations"], tier, side, policy)
            np.testing.assert_allclose(
                issues.loc[issues.date.eq(CAL[7]), "opening_capital"], second_capital
            )
            np.testing.assert_allclose(
                issues.loc[issues.date.eq(CAL[7]), "issued_notional"], second_per_name
            )
            journal = book(observed["cash_journal"], tier, side, policy)
            assert journal.payment.sum() == pytest.approx(paid)
            assert final.next_payment_date == CAL[10] and final.next_payment == pytest.approx(fixed)
            assert series.valued.all() and series.daily_return.notna().sum() == len(DATES) - 1


def test_equal_thirds_strict_skip_stop_and_ex_payment(observed):
    allocations = book(observed["allocations"])
    first = allocations[allocations.date.eq(CAL[0])].set_index("name")
    assert first.at["NKY", "issued_notional"] == 0
    assert first.at["NKY", "reserved_capital"] == pytest.approx(100 / 36)
    assert first.at["SX5E", "issued_notional"] == pytest.approx(100 / 36)
    for tier, ratio in (("low", 1), ("medium", 2), ("high", 3)):
        a = book(observed["allocations"], tier)
        assert a.loc[a.date.eq(CAL[0]), "issued_notional"].sum() == pytest.approx(100 / 36 * ratio)
    daily = book(observed["daily"]).set_index("date")
    assert daily.at[CAL[2], "funded_legs"] == 2 and daily.at[CAL[2], "live_legs"] == 1
    by_name = book(observed["by_name"])
    spx = by_name[by_name.name.eq("SPX")].set_index("date")
    assert spx.at[CAL[1], "remaining_max_units"] == pytest.approx(2 * 6 * (100 / 36) / (100 * 7))
    assert spx.at[CAL[2], "stopped_legs"] == 1 and spx.at[CAL[2], "remaining_max_units"] == 0
    prev, ex = spx.loc[CAL[5]], spx.loc[CAL[6]]
    assert prev.next_payment_date == CAL[6] and ex.paid == pytest.approx(prev.next_payment)
    assert ex.cash - prev.cash == pytest.approx(prev.fixed_unpaid_pv)
    assert ex.fixed_unpaid_pv == 0 and ex.nav == pytest.approx(prev.nav)
    strict = book(observed["daily"], policy="all_three").set_index("date")
    assert strict.loc[: CAL[6], "funded_legs"].eq(0).all()
    assert strict.at[CAL[0], "unavailable_legs"] == 3
    assert book(observed["daily"], side="decumulator", policy="all_three").iloc[0].funded_legs == 3


def test_missing_mark_does_not_bridge_return_or_halt_cash():
    output = funded_indices(*fixture(gap=True))
    d = book(output["daily"]).set_index("date")
    assert np.isnan(d.at[CAL[3], "nav"]) and d.at[CAL[3], "unpriced_legs"] == 1
    assert d.loc[CAL[3] : CAL[4], "daily_return"].isna().all()
    assert np.isfinite(d.at[CAL[4], "nav"]) and np.isfinite(d.at[CAL[5], "daily_return"])
    assert np.isfinite(d.at[CAL[6], "cash"]) and d.at[CAL[6], "paid"] != 0


def test_unresolved_payment_and_signed_deficit_are_carried_to_next_roll():
    bad = funded_indices(*fixture(missing_fix=True))
    daily = book(bad["daily"]).set_index("date")
    assert daily.at[CAL[1], "unresolved_legs"] == 1 and np.isnan(daily.at[CAL[1], "nav"])
    assert daily.at[CAL[6], "unknown_slots"] == 1 and np.isnan(daily.at[CAL[6], "paid"])
    a = book(bad["allocations"])
    assert a.loc[a.date.eq(CAL[7]), "funding_status"].eq("unknown_capital").all()
    assert a.loc[a.date.eq(CAL[7]), "issued_notional"].isna().all()
    loss = funded_indices(*fixture(depleted=True))
    a = book(loss["allocations"], "high")
    rolled = a[a.date.eq(CAL[7])]
    assert rolled.funding_status.eq("depleted").all() and rolled.opening_capital.lt(0).all()
    assert rolled.issued_notional.eq(0).all() and rolled.reserved_capital.eq(0).all()
    day = book(loss["daily"], "high").set_index("date").loc[CAL[7]]
    assert day.depleted_slots == 1 and day.cash < 100 * 11 / 12
    assert book(loss["allocations"], "low").funding_status.eq("funded").all()
    r = consecutive_returns(pd.Series([1.0, -1.0, 2.0, 0.0, 3.0]))
    np.testing.assert_allclose(r, [np.nan, -2.0, np.nan, -1.0, np.nan], equal_nan=True)


def test_reject_duplicate_event_and_stale_cum_payment_mark():
    quotes, events, marks, days, rates = fixture()
    with pytest.raises(ValueError, match="Duplicate event"):
        prepare_unit_closes(quotes, pd.concat([events, events.iloc[:1]]), marks, days, rates)
    marks.loc[marks.date.eq(CAL[6]), "fixed_unpaid_pv"] = 1.0
    with pytest.raises(ValueError, match="Ex-payment"):
        prepare_unit_closes(quotes, events, marks, days, rates)


def test_overlapping_slots_and_asof_prefix(observed):
    q, e, m, dates, rates = fixture(overlap=True)
    full = funded_indices(q, e, m, dates, rates)
    extra = q.loc[q.issue == CAL[6]]
    additional = funded_indices(
        extra, e[e.trade_id.isin(extra.trade_id)], m[m.trade_id.isin(extra.trade_id)], dates, rates
    )
    for col in ["fixed_unpaid_pv", "future_fixings_pv", "paid", "issued_notional", "nav"]:
        base = observed["daily"][col] + additional["daily"][col]
        expected = base - 100 if col == "nav" else base
        np.testing.assert_allclose(full["daily"][col], expected, atol=1e-12)
    old = q.loc[q.issue <= CAL[6]]
    prefix = funded_indices(
        old, e[e.date <= CAL[6]], m[m.date <= CAL[6]], dates[:7], rates.iloc[:7]
    )
    for name, values in prefix.items():
        wanted = full[name].loc[full[name].date <= CAL[6]].reset_index(drop=True)
        pd.testing.assert_frame_equal(values, wanted, check_dtype=False)
