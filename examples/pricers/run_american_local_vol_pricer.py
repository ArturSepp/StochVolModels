"""Price listed options using the provisional stochvolmodels.pricers.american_local_vol API.

Use stochvolmodels.data.american for curves and ex-dates. All inputs are synthetic.
"""

from enum import Enum

import numpy as np

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer


class Locals(Enum):
    """Select a cash event, a variance schedule or a local-volatility smile."""

    CASH_DIVIDEND_CALL = 1
    VARIANCE_TIMING_PUTS = 2
    LOCAL_VOL_SMILE = 3


def run_local(local: Locals = Locals.CASH_DIVIDEND_CALL) -> None:
    """Compare European and American values per share over one year."""
    dividends = (Dividend(.5, cash=5.),) if local is Locals.CASH_DIVIDEND_CALL else ()
    market = AmericanMarket(
        100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1., dividends,
    )
    grid = Grid1D.uniform(-.3, .3, 3)
    pricer = AmericanLocalVolPricer()
    if local is Locals.CASH_DIVIDEND_CALL:
        surface = LocalVolSurface([1.], grid, [[.2, .2, .2]])
        result = pricer.price(market, surface, 1., 100., "C")
        values = [result.european, result.american, result.premium]
        np.testing.assert_allclose(values, [7.57736, 7.92512, .34776], atol=.01, rtol=0)
        for label, value in zip(["European", "American", "Exercise premium"], values, strict=True):
            print(f"{label} {value:.5f} currency units per share")
    elif local is Locals.VARIANCE_TIMING_PUTS:
        prices = []
        for variance in (.01, .04, .07):
            vols = np.sqrt([.04, variance, .08 - variance])
            surface = LocalVolSurface([.5, .75, 1.], grid, np.repeat(vols[:, None], 3, 1))
            result = pricer.price(market, surface, 1., 100., "P")
            prices.append(result.american)
            print(f"Third-quarter variance {variance:.2f} per year, "
                  f"American put {result.american:.5f} currency units per share")
        np.testing.assert_allclose(prices, [6.0010, 6.0903, 6.2515], atol=.01, rtol=0)
    elif local is Locals.LOCAL_VOL_SMILE:
        surface = LocalVolSurface([1.], grid, [[.27, .20, .18]])
        strikes = [90., 100., 110.]
        rows = pricer.price_slice(market, surface, 1., strikes, ["P"] * 3)
        for strike, row in zip(strikes, rows, strict=True):
            print(f"Put strike {strike:.2f}, European {row.european:.5f}, "
                  f"American {row.american:.5f} currency units per share")
        assert all(row.american >= row.european for row in rows)
    else:
        raise ValueError(local)


if __name__ == "__main__":
    run_local(Locals.CASH_DIVIDEND_CALL)
