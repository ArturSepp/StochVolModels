"""Design check of the existing SVM density pricer on one private market snapshot.

Run with the StochVolModels environment and the path to the BRC market.csv cache.
The console reports IV errors in basis points of absolute annualized volatility.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import vanilla_option_pricers as vop

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.lsv import LeverageSurface, LSVModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
from stochvolmodels.pricers.lsv_mc_pricer import LSVMonteCarloPricer


def fit_slice(row, name, theta, check_mc):
    tenor = 180 / 365
    percents = (80, 90, 100, 110, 120)
    k = np.asarray(percents) / 100 * row[name] / row[f"{name}_180_F"]
    x = Grid1D(np.log(k))
    quotes = row[[f"{name}_180_{p}" for p in percents]].to_numpy(dtype=float) / 100
    kinds = np.where(k < 1.0, "P", "C")
    chain = OptionChain(
        ttms=np.array([tenor]),
        forwards=np.ones(1),
        strikes_ttms=[k],
        optiontypes_ttms=[kinds],
        ids=np.array(["180D"]),
        discfactors=np.ones(1),
    )
    targets = vop.compute_bsm_vanilla_slice_prices(tenor, 1.0, k, quotes, kinds)
    vegas = vop.compute_bsm_slice_vegas(tenor, 1.0, k, quotes)

    def pricer(grid_size, steps):
        return LocalVolPdePricer(
            grid=Grid1D.uniform(-2.0, 2.0, grid_size), steps_per_interval=steps, theta=theta
        )

    weekly = pricer(401, 26)

    def surface(v):
        return LocalVolSurface(np.array([tenor]), x, v[None, :])

    def residual(v):
        return (weekly.price_chain(chain, surface(v))[0] - targets) / vegas

    result = least_squares(residual, quotes, bounds=(0.01, 2.0), gtol=1e-11, xtol=1e-11, ftol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    fitted = surface(result.x)

    def error(engine):
        prices = engine.price_chain(chain, fitted)[0]
        iv = vop.infer_bsm_ivols_from_model_slice_prices(tenor, 1.0, k, kinds, prices, 1.0)
        if not np.all(np.isfinite(iv)):
            raise ValueError("Invalid Black implied-volatility inversion")
        return 1e4 * np.max(np.abs(iv - quotes))

    refined = pricer(801, 104)
    print(
        f"{name:4} nodes={np.round(result.x * 100, 3)} "
        f"weekly_error={error(weekly):.4f} refined_error={error(refined):.4f} "
        f"jac_condition={np.linalg.cond(result.jac):.2f}",
        flush=True,
    )
    if check_mc:
        model = LSVModel.from_params(
            LogSvParams(sigma0=1.0, theta=1.0, beta=0.0, volvol=0.0),
            LeverageSurface(fitted.times, x, fitted.values),
        )
        config = LSVMonteCarloConfig(paths=131072, steps_per_year=365, seed=7129, antithetic=True)
        mc = LSVMonteCarloPricer(config=config).price_chain_detailed(chain, model)
        difference = mc.prices[0] - refined.price_chain(chain, fitted)[0]
        print(
            f"{name:4} max_MC_vs_refined_PDE_in_standard_errors="
            f"{np.max(np.abs(difference) / mc.standard_errors[0]):.3f}",
            flush=True,
        )
    return fitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--date", default="2026-10-30")
    parser.add_argument("--scheme", choices=["implicit", "rannacher"], default="implicit")
    parser.add_argument("--check-mc", action="store_true")
    args = parser.parse_args()
    snapshot = pd.read_csv(args.cache, index_col="date").loc[args.date]
    for asset in ("SPX", "SX5E", "NKY"):
        fit_slice(snapshot, asset, 1.0 if args.scheme == "implicit" else None, args.check_mc)
