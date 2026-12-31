"""Two Black coordinates and labelled, ordered nominal bands."""

from dataclasses import replace

import numpy as np
import pytest
import vanilla_option_pricers as vop

from stochvolmodels.calibration.american_classical import deamericanise, invert_american
from stochvolmodels.data.american import AmericanMarket, Dividend
from stochvolmodels.fitters.american_quotes import european_views
from stochvolmodels.fitters.lsv_market import LSVOptionChainAdapter
from stochvolmodels.tests.test_american_inversion import _market, _points


def _cash() -> AmericanMarket:
    return replace(_market(), dividends=(Dividend(.7, 7.),))


@pytest.mark.parametrize("market", [_cash(), _market()])
def test_original_strike_reprices(market: AmericanMarket) -> None:
    state = market.at(.25)
    for side in ('C', 'P'):
        value = vop.compute_bsm_vanilla_price(
            state.pure_forward, 100 - state.floor, .25, .22, side, state.discount,
        )
        views = european_views(state, .25, 100., side, value, .22)
        assert views.status == "ok"
        assert abs(views.shifted_price - value) <= 1e-7 * market.spot
        nominal = vop.compute_bsm_vanilla_price(
            state.forward, 100., .25, views.ordinary_iv, side, state.discount,
        )
        assert abs(nominal - value) <= 1e-7 * market.spot
        if state.floor:
            assert views.ordinary_iv < .22
        else:
            assert abs(views.ordinary_iv - .22) <= .1e-4


def test_degenerate_strike_and_missing_iv() -> None:
    market = _cash()
    state = market.at(.25)
    for k in (state.floor, .5 * state.floor):
        for side in ('P', 'C'):
            pv = state.discount * (state.forward - k) if side == 'C' else 0.
            view = european_views(state, .25, k, side, pv, .22)
            assert view.shifted_price == pv
            assert np.isnan(view.ordinary_iv) and np.isnan(view.pure_iv)
        root = invert_american(market, .25, k, 'C', 101. - k)
        assert root.status == "undefined_strike" and np.isnan(root.sigma)
    assert np.isnan(european_views(state, .25, 100., 'C', 200., .22).ordinary_iv)


def test_duplicates_omit_both_copies_only() -> None:
    c, p = _points(_market(), (.25,), (100.,))
    result = deamericanise(_market(), [c, p, replace(c, quote_id="again")])
    assert [r.status for r in result.rows] == ["duplicate_leg", "point", "duplicate_leg"]
    assert result.chain is None


@pytest.mark.slow
def test_band_mid_and_adapter() -> None:
    market = _cash()
    points = _points(market, (.25, .5), (95., 105.))
    quotes = [
        replace(q, theoretical=False, bid=q.mid - .09, ask=q.mid + .31)
        for q in reversed(points) if (q.strike < 100) == (q.optiontype == 'P')
    ]
    result = deamericanise(market, quotes)
    assert result.chain is not None
    grid = LSVOptionChainAdapter(result.chain).common_log_moneyness_grid()
    assert grid[0] < 0 < grid[-1]
    for i, row in enumerate(result.rows):
        assert row.quote == quotes[i] and row.status == "ok"
        assert row.bid.sigma < row.mid.sigma < row.ask.sigma
        assert row.mid.target == row.quote.mid and row.mid.sigma > .22
        assert row.bid.ordinary_iv < row.mid.ordinary_iv < row.ask.ordinary_iv
        assert row.mid.ordinary_iv < row.mid.sigma
        assert row.mid.european == row.quote.mid - row.mid.premium
        assert abs(row.mid.european - row.mid.shifted_price) <= 1e-7 * market.spot
    assert deamericanise(market, quotes[:1]).chain is None


def test_crossed_output_retained_without_sorting(monkeypatch: pytest.MonkeyPatch) -> None:
    from stochvolmodels.calibration import american_classical as classical
    from stochvolmodels.fitters.american_quotes import AmericanQuote

    def crossed(
        market: AmericanMarket, t: float, k: float, side: str, price: float,
    ) -> classical.Inversion:
        return classical.Inversion("ok", price, sigma=.1 * price, european=price,
                                    ordinary_iv=.5 - .1 * price)

    monkeypatch.setattr(classical, "invert_american", crossed)
    result = deamericanise(_market(), [AmericanQuote("a", .25, 100., 'P', 2., 3.)])
    row = result.rows[0]
    assert row.status == "crossed_output" and result.chain is None
    assert row.bid.ordinary_iv > row.ask.ordinary_iv


def test_rejected_bid_preserves_identified_mid() -> None:
    from stochvolmodels.fitters.american_quotes import AmericanQuote

    quote = AmericanQuote("p", .25, 105., "P", 5., 9.)
    row = deamericanise(_market(), [quote]).rows[0]
    assert row.status == row.bid.status == "intrinsic_plateau"
    assert row.mid.status == row.ask.status == "ok"
