"""Repository-only American LSV refinement and single-fit European replay.

Run from the source checkout. Both studies aggregate large tensor solves outside
the test budget. Prices are time-zero currency on spot 100. One price bp is 0.01.
"""

from enum import Enum

import numpy as np

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.fitters.lsv_fixed_point import LSVFixedPointCalibrator, LSVFixedPointConfig
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.lsv import LSVModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D, TensorGrid2D
from stochvolmodels.pricers.american_local_vol import AmericanLocalVolPricer, Exercise
from stochvolmodels.pricers.american_lsv import AmericanLSVPricer


class Locals(Enum):
    """Select the overnight refinement or one calibration and its ten replay quotes."""

    REFINEMENT = 1
    REPLAY = 2


def _refinement() -> None:
    """Hold all but one control fixed between successive isolated refinements."""
    meshes = {
        "coarse": (101, 41, 64),
        "medium": (201, 81, 128),
        "time": (201, 81, 256),
        "state": (401, 81, 256),
        "fine": (401, 161, 256),
        "x_tail": (401, 161, 256, 9.),
        "sigma_tail": (401, 161, 256, 7., 8.),
    }
    for beta, side, cash in [(-.35, "P", 0.), (.35, "C", 5.)]:
        model = LSVModel.from_params(LogSvParams(
            sigma0=.2, theta=.2, kappa1=2., kappa2=2., beta=beta, volvol=.45,
        ))
        market = AmericanMarket(
            100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1.,
            (Dividend(.5, cash),) if cash else (),
        )
        prices = {}
        for label, mesh in meshes.items():
            p = AmericanLSVPricer(*mesh).price(market, model, 1., 100., side)
            prices[label] = np.array([p.american, p.raw_american])
            print("mesh", side, label, p.american, p.raw_american, p.raw_european,
                  p.european, p.premium, p.floor_adjustment, flush=True)
        for label in ("medium", "x_tail", "sigma_tail"):
            change = np.abs(prices[label] - prices["fine"])
            print("change_bp", side, label, *(100 * change))
            assert np.max(change) <= .01


def _replay() -> None:
    """Fit a stochastic model to a two-bucket skew once and reuse every leverage row."""
    x = Grid1D.concentrated(-2.4, 2.4, 161, 0., .2)
    params = LogSvParams(sigma0=.2, theta=.2, kappa1=2., kappa2=2., beta=0., volvol=.18)
    y = AmericanLSVPricer().grid(LSVModel.from_params(params), 2.).y
    grid = TensorGrid2D(x, y)
    skew = -.015 * np.tanh(x.nodes / .2)
    target = LocalVolSurface([1., 2.], x, np.stack([.20 + skew, .21 + skew]))
    config = LSVFixedPointConfig(collocation="midpoint", damping=.7)
    fit = LSVFixedPointCalibrator(grid, config).calibrate(
        params, target, steps_per_interval=16, leverage_times=np.arange(1, 9) / 4.,
    )
    print("fit", [len(s.iterations) for s in fit.slices], fit.peak_negative_mass,
          np.min(fit.model.leverage_surface.values), np.max(fit.model.leverage_surface.values))
    market = AmericanMarket(100., RateCurve((2.,), (.03,)), RateCurve((2.,), (.01,)), 2.)
    ratios = np.array([.90, .95, 1., 1.05, 1.10])
    sides = ["P", "P", "C", "C", "C"]
    errors = []
    for t in (1., 2.):
        k = market.at(t).forward * ratios
        lv = AmericanLocalVolPricer(401, 256).price_slice(
            market, target, t, k, sides, exercise=Exercise.EUROPEAN,
        )
        lsv = AmericanLSVPricer(201, 81, 128).price_slice(
            market, fit.model, t, k, sides, exercise=Exercise.EUROPEAN,
        )
        for ratio, a, b in zip(ratios, lv, lsv, strict=True):
            print("replay", t, ratio, a.european, a.raw_european, b.raw_european, b.european)
            errors.extend([abs(b.raw_european - a.european), abs(b.raw_european - a.raw_european)])
    assert np.isfinite(errors).all() and max(errors) <= .02


def run_local(local: Locals = Locals.REFINEMENT) -> None:
    """Run one frozen study, retaining all observations."""
    if local is Locals.REFINEMENT:
        _refinement()
    elif local is Locals.REPLAY:
        _replay()
    else:
        raise ValueError(local)


if __name__ == '__main__':
    run_local(Locals.REFINEMENT)
