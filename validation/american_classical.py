"""Full synthetic American chain study, outside the short installed test budget.

Run with python -m validation.american_classical. Use every call and put for
known-carry inversion, and the five central strikes as the fixed liquid mask
for pair estimation. Exercise plateaux outside the mask are reported by ID.
"""

from dataclasses import replace
from enum import Enum

from stochvolmodels.calibration.american_classical import bootstrap_carry, deamericanise
from stochvolmodels.data.american import AmericanMarket, RateCurve
from stochvolmodels.tests.test_american_inversion import _market, _points


class Locals(Enum):
    """Synthetic reference studies."""

    FLAT = 1


def run_local(local: Locals = Locals.FLAT) -> None:
    """Check all four segments, all exact prices and both legs at seven strikes."""
    market: AmericanMarket = _market()
    quotes = _points(market, (.25, .5, 1., 2.), (80., 90., 95., 100., 105., 110., 120.))
    liquid = tuple(q for q in quotes if 90 <= q.strike <= 110)
    assert len(liquid) == 40 and len(quotes) == 56
    out = deamericanise(market, quotes)
    assert len(out.rows) == 56
    for row in out.rows:
        q, root = row.quote, row.mid
        print("known", q.quote_id, q.mid, root.status, root.residual, (root.sigma - .22) * 1e4)
        intrinsic = max((market.spot - q.strike) * (1 if q.optiontype == 'C' else -1), 0.)
        if q.mid == intrinsic:
            assert root.status == 'intrinsic_plateau'
        else:
            assert root.status == "ok"
            assert abs(root.residual) <= 1e-7 * market.spot and abs(root.sigma - .22) <= .1e-4
    guess = replace(market, income=RateCurve((2.,), (0.,)))
    fit = bootstrap_carry(guess, liquid[::-1])
    assert len(fit.pairs) == 20 and len(fit.segments) == 4
    for p in fit.pairs:
        print("pair", p.ttm, p.strike, p.status, p.rate, p.sigma,
              p.final_call_error, p.final_put_error)
        assert p.status == "ok"
    for s, rate in zip(fit.segments, market.income.rates, strict=True):
        f = fit.market.at(s.ttm).forward
        f_bp = 1e4 * (f / market.at(s.ttm).forward - 1)
        q_bp = 1e4 * (s.rate - rate)
        print("segment", s.ttm, s.source, f, f_bp, q_bp)
        assert s.source == "inferred"
        assert abs(f_bp) <= 1. and abs(q_bp) <= 5.


if __name__ == '__main__':
    run_local(Locals.FLAT)
