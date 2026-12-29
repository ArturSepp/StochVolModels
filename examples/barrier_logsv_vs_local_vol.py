"""Compare daily down-and-in and down-and-out puts under LogSV and fitted local volatility.

The provisional path and local-volatility APIs use synthetic USD prices, zero
rates and dividends, ACT/365 and annual decimal Black volatilities. Fitting the
same vanilla grid leaves the probability of a barrier hit undetermined. For
each model the example prints both prices, their standard errors and a
European put control. It reports the LogSV minus local volatility difference
for each leg in USD and in units of its combined standard error.
"""

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from stochvolmodels import LogSvParams, LogSVPricer, OptionChain
from stochvolmodels.data.model_paths import ModelPaths
from stochvolmodels.fitters import fit_sparse_local_vol, fit_sparse_local_vol_surface
from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.logsv import LogSvModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
from stochvolmodels.products import Payoff
from stochvolmodels.valuation import PathValuationResult, value_paths


SPOT = 100.0
STRIKES = np.array([80., 90., 100., 110., 120.])
DAYS = np.arange(366) / 365
PATHS = 73_728
LOGSV_SEED, LOCAL_SEED = 20261226, 20261227


class Locals(Enum):
    COMPARE = 1


@dataclass(frozen=True)
class DailyBarrierPut:
    """Pay the put on a barrier hit, on survival for a knock-out, or always for no barrier."""

    strike: float
    barrier: float | None
    expiry: float = DAYS[-1]
    knock_out: bool = False
    required_asset_ids = ("zero_drift_price",)
    payoff_unit = settlement_unit = "USD"

    def __call__(self, paths: ModelPaths) -> np.ndarray:
        """Use all 365 closes including the expiry, with no intraday monitoring."""
        np.testing.assert_array_equal(paths.observation_times, DAYS)
        closes = paths.assets[:, 1:, paths.asset_ids.index(self.required_asset_ids[0])]
        put = np.maximum(self.strike - closes[:, -1], 0.)
        if self.barrier is None:
            return put
        minimum = np.min(closes, axis=1)
        if self.knock_out:
            return put * (minimum > self.barrier)
        return put * (minimum <= self.barrier)


def fit_vanillas(params: LogSvParams, strike: float) -> tuple[LocalVolSurface, float, float]:
    """Fit the transform smiles, then reprice all 15 quotes on a daily PDE grid."""
    expiries = DAYS[[180, 270, 365]]
    chain = OptionChain(
        ttms=expiries, forwards=np.full(3, SPOT), discfactors=np.ones(3),
        ids=np.array(["180d", "270d", "365d"]),
        strikes_ttms=[STRIKES.copy() for _ in expiries],
        optiontypes_ttms=[np.where(STRIKES <= SPOT, "P", "C") for _ in expiries],
    )
    prices = LogSVPricer().price_chain(chain, params)
    ivs = chain.compute_model_ivols_from_chain_data(prices)
    quotes = replace(chain, mid_ivs=ivs)

    # The first bucket is also a standalone six-month sparse smile.
    first = fit_sparse_local_vol(OptionChain.get_slices_as_chain(quotes, ["180d"]), spot=SPOT)
    fit = fit_sparse_local_vol_surface(quotes)
    if first.status != "ok" or fit.status != "ok":
        raise ArithmeticError(f"Sparse fit status {first.status}, {fit.status}")
    np.testing.assert_allclose(fit.surface.values[0], first.surface.values[0])

    pde = LocalVolPdePricer(grid=Grid1D.uniform(-2., 2., 1001))
    local = pde.price_chain_detailed(chain, fit.surface, time_grid=DAYS)
    gap = 100 * np.max(np.abs(np.vstack(local.implied_vols) - np.vstack(ivs)))
    print(f"Maximum absolute vanilla IV difference on 15 quotes = {gap:.6f} vol points")
    if not gap <= 0.5:
        raise ArithmeticError("Vanilla IV difference exceeds 0.5 volatility points")
    column = STRIKES.tolist().index(strike)
    return fit.surface, prices[-1][column], local.prices[-1][column]


def price(
    name: str, paths: ModelPaths, put: DailyBarrierPut, reference: float,
) -> tuple[PathValuationResult, PathValuationResult]:
    """Return knock-in and knock-out estimates after checking parity and the European control."""
    assert isinstance(put, Payoff)
    barrier = value_paths(paths=paths, payoff=put)
    knock_out = value_paths(paths=paths, payoff=replace(put, knock_out=True))
    vanilla = value_paths(paths=paths, payoff=replace(put, barrier=None))
    np.testing.assert_allclose(knock_out.value, vanilla.value - barrier.value, atol=1e-10, rtol=0.)
    error = vanilla.value - reference
    score = error / vanilla.standard_error
    print(f"{name} down-and-in = {barrier.value:.6f} USD, SE = {barrier.standard_error:.6f}")
    print(f"  Down-and-out = {knock_out.value:.6f} USD, SE = {knock_out.standard_error:.6f}")
    print(f"  European put = {vanilla.value:.6f}, SE = {vanilla.standard_error:.6f}, "
          f"reference = {reference:.6f}, difference = {error:+.6f} USD ({score:+.4f} SE)")
    if not abs(score) < 3:
        raise ArithmeticError(f"{name} vanilla control outside three standard errors")
    return barrier, knock_out


def run_local(local: Locals) -> None:
    """Compare independent samples under the money-market measure at zero carry."""
    if local is not Locals.COMPARE:
        raise ValueError(local)
    params = LogSvParams(sigma0=0.22, theta=0.22, kappa1=2., kappa2=4., beta=-0.35, volvol=0.4)
    put = DailyBarrierPut(strike=SPOT, barrier=85.)
    surface, transform_put, pde_put = fit_vanillas(params, put.strike)
    # LogSV uses int(dt * steps_per_year) + 1 steps per interval, here one per day.
    paths = LogSvModel(params).simulate_paths(
        measure="Q_MMA", observation_times=DAYS, spot0=SPOT, n_paths=PATHS,
        steps_per_year=360, seed=LOGSV_SEED,
    )
    logsv, logsv_out = price("LogSV", paths, put, transform_put)
    del paths

    model = CorrelatedLocalVolModel(
        asof="synthetic", asset_ids=put.required_asset_ids, currencies=("USD",),
        settlement_currency="USD", surfaces=(surface,), curve_times=[0., put.expiry],
        forward_levels=[[SPOT], [SPOT]], correlation=[[1.]], fx_vols=[0.],
        equity_fx_correlations=[0.],
    )
    # Both samples use independent paths, so the two sampling variances add.
    paths = model.simulate_paths(
        observation_times=DAYS,
        config=LSVMonteCarloConfig(paths=PATHS, steps_per_year=365, seed=LOCAL_SEED,
                                   antithetic=False),
    )
    lv, lv_out = price("Local volatility", paths, put, pde_put)
    difference = logsv.value - lv.value
    se = np.hypot(logsv.standard_error, lv.standard_error)
    print(f"LogSV minus local volatility = {difference:+.6f} USD "
          f"(combined SE = {se:.6f}, {difference / se:+.4f} SE)")
    out_difference = logsv_out.value - lv_out.value
    out_se = np.hypot(logsv_out.standard_error, lv_out.standard_error)
    print(f"Knock-out LogSV minus local volatility = {out_difference:+.6f} USD "
          f"(combined SE = {out_se:.6f}, {out_difference / out_se:+.4f} SE)")


if __name__ == "__main__":
    run_local(local=Locals.COMPARE)
