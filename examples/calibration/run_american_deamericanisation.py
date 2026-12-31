"""Recover European prices at known carry or estimate income from American pairs.

Uses provisional stochvolmodels.calibration.american_classical and
stochvolmodels.fitters.american_quotes with the provisional
stochvolmodels.pricers.american_local_vol engine.
"""

from dataclasses import replace
from enum import Enum

import numpy as np

from stochvolmodels.calibration.american_classical import CarryBootstrap, deamericanise
from stochvolmodels.data.american import AmericanMarket, RateCurve
from stochvolmodels.fitters.american_quotes import american_quotes
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer


class Locals(Enum):
    """Choose the supplied curve or a calibration from matched pairs."""

    KNOWN_CARRY = 1
    CARRY_BOOTSTRAP = 2


def run_local(local: Locals = Locals.KNOWN_CARRY) -> None:
    """Recover a 22% flat law from synthetic quarter-year calls and puts."""
    t = .25
    market = AmericanMarket(
        100., RateCurve((2.,), (.04,)),
        RateCurve((.25, .5, 1., 2.), (.005, .01, .0025, .015)), 2.,
    )
    surface = LocalVolSurface([t], Grid1D.uniform(-1., 1., 3), [[.22] * 3])
    strikes = [100., 100., 105., 105.]
    sides = ['C', 'P', 'C', 'P']
    reference = AmericanLocalVolPricer().price_slice(market, surface, t, strikes, sides)
    quotes = american_quotes(
        ["C100", "P100", "C105", "P105"], [t] * 4, strikes, sides,
        prices=[p.american for p in reference],
    )
    if local is Locals.KNOWN_CARRY:
        result = deamericanise(market, quotes)
    elif local is Locals.CARRY_BOOTSTRAP:
        initial = replace(market, income=RateCurve((2.,), (0.,)))
        result = deamericanise(initial, quotes, bootstrap=CarryBootstrap())
        expiry = result.expiries[0]
        np.testing.assert_allclose(expiry.rate, .005, atol=5e-4, rtol=0.)
        print(f"Annual residual yield {expiry.rate:.4%}, "
              f"forward {expiry.state.forward:.5f} per share")
    else:
        raise ValueError(f"Unknown example {local}")
    for row, expected in zip(result.rows, reference, strict=True):
        mid = row.mid
        np.testing.assert_allclose(mid.sigma, .22, atol=.1e-4, rtol=0.)
        np.testing.assert_allclose(
            mid.european, expected.european, atol=1e-7 * market.spot, rtol=0.,
        )
        print(f"{row.quote.quote_id} annual IV {mid.sigma:.4%}, "
              f"European {mid.european:.6f} per share")


if __name__ == '__main__':
    run_local(Locals.KNOWN_CARRY)
