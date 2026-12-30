"""Check the pure-stock convention against cash-and-carry recurrences."""

import numpy as np
import pytest

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_mixed_events_and_curve_knots(scale: float) -> None:
    rates = RateCurve((0.25, 1.0), (0.03, 0.05))
    income = RateCurve((0.5, 1.0), (0.01, -0.01))
    market = AmericanMarket(100 * scale, rates, income, 1.0, (
        Dividend(0.25, 2 * scale, 0.1), Dividend(0.75, 4 * scale, 0.2),
    ))
    g1, g2, g3 = np.exp([0.005, 0.025, 0.015])
    d2 = 4 * scale / 0.8
    d1 = (2 * scale + d2 / g2) / 0.9
    f1 = 100 * scale * g1
    f2 = (0.9 * f1 - 2 * scale) * g2
    for t, left, f, d, growth in [
        (0, False, 100 * scale, d1 / g1, 1.0),
        (0.25, True, f1, d1, g1),
        (0.25, False, 0.9 * f1 - 2 * scale, d2 / g2, 0.9 * g1),
        (0.75, True, f2, d2, 0.9 * g1 * g2),
        (1.0, False, (0.8 * f2 - 4 * scale) * g3, 0, 0.72 * g1 * g2 * g3),
    ]:
        state = market.at(t, left=left)
        np.testing.assert_allclose(
            [state.forward, state.floor, state.pure_forward, state.growth],
            [f, d, f - d, growth], rtol=1e-12, atol=1e-14,
        )
    for event in market.dividends:
        before = market.at(event.time, left=True)
        after = market.at(event.time)
        for pure in (0.4, 1.0, 2.3):
            assert after.floor + pure * after.pure_forward == pytest.approx(
                (1 - event.fraction) * (before.floor + pure * before.pure_forward)
                - event.cash, rel=1e-12,
            )
    assert market.at(1).discount == pytest.approx(np.exp(-0.045), rel=1e-12)


def test_no_schedule_and_detached_inputs() -> None:
    values = np.array([0.04])
    curve = RateCurve((1,), values)
    values[0] = 1.0
    market = AmericanMarket(100, curve, RateCurve((1,), (0.01,)), 1)
    assert market.at(0.5).floor == 0
    assert market.at(0.5).forward == pytest.approx(100 * np.exp(0.015), rel=1e-12)
    with pytest.raises(ValueError):
        market.at(1.01)


def test_invalid_schedules_and_coverage() -> None:
    r = RateCurve((1,), (0,))
    for times, rates in [((), ()), ((1, 1), (0, 0)), ((1,), ()), ((1,), (np.nan,))]:
        with pytest.raises(ValueError):
            RateCurve(times, rates)
    for args in [(0, 1, 0), (1, -1, 0), (1, 0, 1), (np.nan, 0, 0)]:
        with pytest.raises(ValueError):
            Dividend(*args)
    for dates in [(0.8, 0.4), (0.5, 0.5), (1.1,), (0.5, np.nextafter(0.5, 1))]:
        with pytest.raises(ValueError):
            AmericanMarket(100, r, r, 1, tuple(Dividend(t, 1) for t in dates))
    with pytest.raises(ValueError):
        AmericanMarket(100, r, r, 2)
    with pytest.raises(ValueError):
        AmericanMarket(100, r, r, 1, (Dividend(0.5, 100),))
