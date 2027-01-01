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
from stochvolmodels.utils.config import OptionType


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


@pytest.mark.slow
@pytest.mark.parametrize("event,submitted", [(.1 + .2, .3), (.3, .1 + .2)])
def test_api_expiry_round_trip(event: float, submitted: float) -> None:
    """Pricing, inversion, parity and duplicate screening share an economic expiry."""
    market = replace(_market(), horizon=event, dividends=(Dividend(event, 5.),))
    call, put = _points(market, (event,), (100.,), .2)
    root = invert_american(market, submitted, 100., 'P', put.mid)
    assert root.status == 'ok' and abs(root.residual) <= 1e-7 * market.spot
    assert abs(root.sigma - .2) <= .1e-4 and abs(root.ordinary_iv - .2) <= .1e-4
    assert abs(root.shifted_price - root.european) <= 1e-7 * market.spot
    rounded = replace(put, ttm=submitted, quote_id='rounded')
    out = deamericanise(market, [rounded, call])
    assert len(out.expiries) == 1 and out.expiries[0].ttm == event
    assert out.rows[0].quote is rounded and out.rows[0].quote.ttm == submitted
    for row in out.rows:
        assert row.status == 'point' and row.pure_strike == 100.
        assert row.expiry is out.expiries[0]
        assert abs(row.parity_residual) <= 1e-7 * market.spot
    duplicate = deamericanise(market, [rounded, put])
    assert [r.status for r in duplicate.rows] == ['duplicate_leg', 'duplicate_leg']
    earlier = replace(put, ttm=event - 1e-8, quote_id='earlier')
    separate = deamericanise(market, [earlier, put])
    assert len(separate.expiries) == 2 and separate.rows[0].pure_strike < 100.
    assert market.at(np.nextafter(event, 0.)).floor > 0. and market.at(event).floor == 0.


@pytest.mark.slow
def test_api_enum_conversion_and_chain() -> None:
    """Support directly constructed quotes, vectors, invalid legs and OTM emission."""
    from stochvolmodels.fitters.american_quotes import AmericanQuote, american_quotes

    market = _market()
    q = AmericanQuote("p", .5, 90., OptionType.PUT, 1.8, 1.9)
    call, = american_quotes(["c"], [.5], [110.], [OptionType.CALL], bids=[2.9], asks=[3.1])
    invalid = [AmericanQuote(str(i), .5, 100., code, 1., 2.)
               for i, code in enumerate((OptionType.INVERSE_CALL, OptionType.INVERSE_PUT, 'O'))]
    quotes = [call, *invalid, q]
    result = deamericanise(market, quotes)
    assert [r.quote for r in result.rows] == quotes
    assert [r.status for r in result.rows] == ['ok'] + ['invalid_contract'] * 3 + ['ok']
    assert result.chain_status == 'ok' and result.chain_ids == (('p', 'c'),)
    assert result.chain.optiontypes_ttms[0].tolist() == ['P', 'C']
    plain = invert_american(market, .5, 90., 'P', q.mid)
    assert plain.status == 'ok' and result.rows[-1].mid == plain
    assert invert_american(market, .5, 90., OptionType.PUT, q.mid) == plain


@pytest.mark.parametrize("side", ['C', 'P'])
def test_api_price_rejection_before_deterministic_payoff(side: str) -> None:
    """Reject invalid observations before reporting a deterministic European value."""
    from stochvolmodels.fitters.american_quotes import AmericanQuote

    market = _cash()
    state = market.at(.25)
    for k in (.5 * state.floor, state.floor, state.floor + 1.):
        cases = [(np.nan, 'invalid_price'), (-1., 'invalid_price'), (0., 'invalid_price')]
        if side == 'C':
            cases.append((market.spot - k - 1., 'below_intrinsic'))
        for target, status in cases:
            scalar = invert_american(market, .25, k, side, target)
            q = AmericanQuote('id', .25, k, side, target, target, True)
            row = deamericanise(market, [q]).rows[0]
            assert scalar.status == row.status == row.mid.status == status
            assert np.isnan(scalar.european) and np.isnan(row.mid.european)
        if k <= state.floor:
            target = market.spot - k if side == 'C' else 1.
            result = invert_american(market, .25, k, side, target)
            assert result.status == 'undefined_strike' and np.isfinite(result.european)
