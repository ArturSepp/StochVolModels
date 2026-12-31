"""American puts with the provisional stochvolmodels.pricers.american_lsv interface.

The default put compares with stochvolmodels.pricers.american_local_vol under
constant return volatility. The second case varies the sign of the shared shock.
"""

from enum import Enum

import numpy as np

from stochvolmodels.data.american import AmericanMarket, RateCurve
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.lsv import LeverageSurface, LSVModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer
from stochvolmodels.pricers.american_lsv import AmericanLSVPricer


class Locals(Enum):
    """Choose deterministic volatility or a stochastic skew comparison."""

    CONSTANT_VOLATILITY_LIMIT = 1
    LOGSV_CORRELATION_SIGNS = 2


def run_local(local: Locals = Locals.CONSTANT_VOLATILITY_LIMIT) -> None:
    """Price a one-year strike-100 put on spot 100 with 5% funding and zero income."""
    market = AmericanMarket(100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1.)
    engine = AmericanLSVPricer()
    if local is Locals.CONSTANT_VOLATILITY_LIMIT:
        grid = Grid1D.uniform(-1., 1., 3)
        surface = LocalVolSurface([1.], grid, [[.20] * 3])
        reference = AmericanLocalVolPricer().price(market, surface, 1., 100., "P")
        params = LogSvParams(sigma0=.16, theta=.16, kappa1=2., kappa2=2., beta=0., volvol=0.)
        # eta = 1, L = .20 / (eta * sigma) = 1.25
        leverage = LeverageSurface([1.], grid, [[1.25] * 3])
        model = LSVModel.from_params(params, leverage)
        put = engine.price(market, model, 1., 100., "P")
        print(f"Constant volatility put, local {reference.american:.5f}, "
              f"LSV {put.american:.5f} currency units per share")
        np.testing.assert_allclose(put.american, reference.american, atol=.01, rtol=0.)
    elif local is Locals.LOGSV_CORRELATION_SIGNS:
        for beta in (-.35, .35):
            model = LSVModel.from_params(LogSvParams(
                sigma0=.2, theta=.2, kappa1=2., kappa2=2., beta=beta, volvol=.45,
            ))
            put = engine.price(market, model, 1., 100., "P")
            print(f"Beta {beta:+.2f}, European {put.european:.5f}, American "
                  f"{put.american:.5f}, premium {put.premium:.5f} currency units per share")
    else:
        raise ValueError(local)


if __name__ == '__main__':
    run_local(Locals.CONSTANT_VOLATILITY_LIMIT)
