"""Run with python -m examples.pricers.run_chebyshev from the checkout.

Synthetic forward quotes, with annualised parameters and time in years.
No market data or optional research packages are needed. The seven example
parameter sets illustrate the API and are not calibrated to a common market.
"""

from enum import Enum, auto

import numpy as np

from stochvolmodels import HestonParams, LogSvParams, OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVMethod, resolve_transform


class Locals(Enum):
    """Demonstrate the low-level transform or the checked vanilla pricer."""

    TRANSFORM = auto()
    SMILES = auto()


def run_local(local: Locals = Locals.SMILES) -> None:
    """Evaluate all seven models for two expiries on the same forward scale."""
    models = {
        "Heston": HestonParams(v0=0.04, theta=0.05, kappa=2.0, rho=-0.65, volvol=0.65),
        "Signed Gaussian": GaussianVolParams(0.2, 0.18, 3.0, 0.32, -0.45),
        "Exponential OU": ExpOUParams(0.2, np.log(0.21), 2.0, 0.9, -0.55),
        "Linear LogSV": LogSvParams(kappa1=2.0, kappa2=0.0, beta=-0.55, volvol=0.8),
        "Quadratic LogSV": LogSvParams(kappa1=2.0, kappa2=5.0, beta=0.5, volvol=0.9),
        "GARCH diffusion": GarchDiffusionParams(0.04, 0.05, 2.0, 1.3, -0.45),
        "3/2": ThreeHalvesParams(0.09, 1.8, 12.0, 2.0, -0.5),
    }
    times = np.array([12 / 365, 0.5])
    if local == Locals.TRANSFORM:
        phi = -0.5 + 1j * np.array([0.0, 2.0, 10.0])
        for name, p in models.items():
            raw = resolve_transform(p, method=SVMethod.CHEBYSHEV)
            print(name, raw(p, times, phi), sep="\n")
        return

    chain = OptionChain(ttms=times, forwards=np.array([100.0, 100.0]),
                        strikes_ttms=[np.array([97.0, 100.0, 103.0]),
                                      np.array([90.0, 100.0, 110.0])],
                        optiontypes_ttms=[np.array(["P", "C", "C"])] * 2,
                        discfactors=np.exp(-0.04 * times), ids=np.array(["12d", "6m"]))
    pricer = OneFactorSVPricer()
    print("Model              Term      K        Premium       Black IV")
    for name, p in models.items():
        prices, vols = pricer.compute_chain_prices_with_vols(
            chain, p, method=SVMethod.CHEBYSHEV,
        )
        for i, term in enumerate(chain.ids):
            for k, price, vol in zip(chain.strikes_ttms[i], prices[i], vols[i], strict=True):
                print(f"{name:18s} {term:4s} {k:7.2f} {price:14.6f} {vol:13.4%}")


if __name__ == '__main__':
    run_local(local=Locals.SMILES)
