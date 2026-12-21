"""Paper acceptance tests for native observations, scheduled cash and input provenance."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from accumulator_events import make_schedule, mark, reconcile, replay
from accumulator_inputs import input_coverage, marginal_model, weekly_quanto
from run_accumulator_events import publish
from stochvolmodels.products.accumulator import AccumulatorDirection
from svm_brc_inputs import NAMES, STRIKES, TENORS


def fixture(side: AccumulatorDirection) -> tuple:
    native = pd.to_datetime(
        [
            "2024-01-29",
            "2024-01-30",
            "2024-01-31",
            "2024-02-01",
            "2024-02-02",
            "2024-02-05",
            "2024-03-01",
        ]
    )
    joint = native[[0, 3, 5, 6]]
    sched = make_schedule(native[0], native[-1], native, joint)
    terms = sched.terms("SPX", side, 100.0, 600.0)
    raw = np.array([95.0, 103.0, 101.0, 105.0, np.nan, np.nan])
    if side == AccumulatorDirection.DECUMULATOR:
        raw = 200.0 - raw
    return sched, terms, pd.Series(raw, index=native[1:]), joint


@pytest.mark.parametrize("side", list(AccumulatorDirection))
def test_cross_market_holiday_and_monthly_payments(side):
    s, t, x, joint = fixture(side)
    ledger, state = replay(s, t, 1.0, x, joint[-1])
    payments = reconcile(s, t, 1.0, x, joint[-1], ledger)
    sign = 1 if side == AccumulatorDirection.ACCUMULATOR else -1
    assert not ledger.duplicated(["trade_id", "date", "event"]).any()
    fixing = ledger[ledger.event == "fixing"]
    np.testing.assert_allclose(fixing.signed_units, sign * np.array([2.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(fixing.fixed_cash, [-10.0, 3.0, 1.0, 0.0, 0.0, 0.0])
    assert list(payments.payment_date) == list(joint[1:])
    np.testing.assert_allclose(payments.payment, [-7.0, 1.0, 0.0])
    assert list(ledger.loc[ledger.date == joint[1], "event"]) == ["fixing", "payment"]
    stop = fixing[fixing.status.eq("knock_out")].iloc[0]
    assert stop.date == pd.Timestamp("2024-02-02") and stop.date not in joint
    assert state.history_complete and state.stopped and state.fixed_unpaid.sum() == 0


def test_missing_before_confirmed_stop_and_unknown_payments():
    s, t, x, joint = fixture(AccumulatorDirection.ACCUMULATOR)
    x.loc["2024-01-31"] = np.nan
    ledger, st = replay(s, t, 1.0, x, joint[-1])
    p = reconcile(s, t, 1.0, x, joint[-1], ledger)
    assert st.stopped and not st.history_complete
    unresolved = mark(s, t, st, 1.0, SimpleNamespace(), {}, pd.DataFrame())
    assert unresolved["status"] == "unresolved_history" and np.isnan(unresolved["value"])
    assert unresolved["future_fixings_pv"] == 0.0
    assert p.unknown.to_list() == [True, True, False]
    assert p.payment.isna().to_list() == [True, True, False]
    np.testing.assert_allclose(p.known_payment, [-10.0, 0.0, 0.0])
    assert ledger.query("status == 'missing_close'").source_date.isna().all()
    assert ledger.query("status == 'uncertain_survival'").fixed_cash.isna().all()
    corrupted = ledger.copy()
    corrupted.loc[corrupted.status.eq("unresolved_payment"), "payment"] = 0.0
    with pytest.raises(ValueError, match="reconciliation"):
        reconcile(s, t, 1.0, x, joint[-1], corrupted)


def test_asof_truncation_and_duplicate_replay():
    s, t, x, joint = fixture(AccumulatorDirection.DECUMULATOR)
    history, _ = replay(s, t, 1.0, x, joint[-1])
    duplicate, _ = replay(s, t, 1.0, x, joint[-1])
    pd.testing.assert_frame_equal(duplicate, history)
    for day in [s.issue, s.fixings[0], joint[1], s.fixings[3], joint[-1]]:
        chunk, _ = replay(s, t, 1.0, x.loc[:day], day)
        pd.testing.assert_frame_equal(
            chunk, history.loc[history.date <= day].reset_index(drop=True), check_dtype=False
        )
        reconcile(s, t, 1.0, x.loc[:day], day, chunk)


def test_fixing_survives_failed_live_mark_and_stopped_cash_uses_only_discount():
    s, t, x, joint = fixture(AccumulatorDirection.ACCUMULATOR)
    dates = pd.DatetimeIndex([joint[1], s.fixings[3], joint[-1]])
    market = SimpleNamespace(panel=pd.DataFrame({"rate": [0.03, 0.03, np.nan]}, index=dates))
    unavailable = pd.DataFrame(
        {"inputs_ok": False},
        index=pd.MultiIndex.from_product([dates, ["SPX"]], names=["date", "name"]),
    )
    events, live = replay(s, t, 1.0, x, joint[1])
    assert events.iloc[-2].fixed_cash == pytest.approx(1.0)
    blocked = mark(s, t, live, 1.0, market, {}, unavailable)
    assert blocked["status"] == "missing_live_market" and np.isnan(blocked["value"])
    _, stopped = replay(s, t, 1.0, x, s.fixings[3])
    fixed = mark(s, t, stopped, 1.0, market, {}, unavailable)
    assert fixed["status"] == "fixed" and fixed["value"] == pytest.approx(np.exp(-0.03 * 3 / 365))
    _, final = replay(s, t, 1.0, x, joint[-1])
    assert mark(s, t, final, 1.0, market, {}, unavailable)["value"] == 0.0


def test_per_name_market_and_completed_week_no_lookahead():
    dates = pd.bdate_range("2018-01-01", periods=350)
    shocks = np.random.default_rng(162).normal(0, 0.006, (len(dates), 5))
    shocks[:, 4] += shocks[:, 2]
    raw = pd.DataFrame(
        100 * np.exp(shocks.cumsum(axis=0)), index=dates, columns=[*NAMES, "EURUSD", "USDJPY"]
    )
    last = dates[-2]
    panel = raw[list(NAMES)].copy()
    src = pd.DataFrame(index=dates)
    for name in NAMES:
        for key in [*(f"{name}_{n}_F" for n in TENORS), *(f"{name}_180_{n}" for n in STRIKES)]:
            panel[key] = 101.0 if key.endswith("_F") else 20.0
            src[key] = dates
    src["rate"], panel["rate"] = dates, 0.03
    f = {"status": "ok", "x": np.log([0.8, 0.9, 1.0, 1.1, 1.2]), "vol": [0.2] * 5}
    fits = {last: dict.fromkeys(NAMES, f)}
    m = SimpleNamespace(panel=panel, sources=src, raw=raw, rolls=pd.Series([last]))
    c = input_coverage(m, fits, pd.DatetimeIndex([last]))
    original = marginal_model(m, fits, c, last, "NKY", last + pd.Timedelta(days=368))
    assert original.asset_ids == ("NKY",) and original.equity_fx_correlations[0] < 0
    assert c.loc[(last, "NKY"), "risk_observed"] <= c.loc[(last, "NKY"), "risk_week"] <= last
    clipped = weekly_quanto(raw.loc[:last], dates[dates <= last], "NKY")
    pd.testing.assert_frame_equal(weekly_quanto(raw, dates, "NKY").loc[:last], clipped.loc[:last])
    # Lose an unrelated name's entire price, currency and curve history.
    raw.loc[:, ["EURUSD", "SX5E"]] = np.nan
    m.panel.loc[:, "SX5E_90_F"] = np.nan
    c2 = input_coverage(m, fits, pd.DatetimeIndex([last]))
    assert c2.loc[(last, "SPX"), "inputs_ok"] and c2.loc[(last, "NKY"), "inputs_ok"]
    assert not c2.loc[(last, "SX5E"), "inputs_ok"]
    isolated = marginal_model(m, fits, c2, last, "NKY", last + pd.Timedelta(days=368))
    np.testing.assert_array_equal(isolated.forward_levels, original.forward_levels)
    np.testing.assert_array_equal(isolated.fx_vols, original.fx_vols)
    np.testing.assert_array_equal(isolated.equity_fx_correlations, original.equity_fx_correlations)


def test_duplicate_result_restart_and_change_detection(tmp_path):
    out = tmp_path / "run"
    frames = {"events": pd.DataFrame({"payment": [2.0]})}
    publish(out, frames, {"vintage": "pilot"})
    publish(out, frames, {"vintage": "pilot"})
    (out / "events.csv").write_text("payment\n0\n")
    with pytest.raises(ValueError, match="Different existing result"):
        publish(out, frames, {"vintage": "pilot"})
