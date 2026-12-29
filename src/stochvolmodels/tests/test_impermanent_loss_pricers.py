"""Check LP valuation against inventory quadrature and finite differences."""

import numpy as np
import pytest
from scipy.integrate import quad

from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pricers import impermanent_loss as il


RANGES = ((1.0, 0.9, 1.1), (2000.0, 1500.0, 2500.0),
          (60000.0, 30000.0, 90000.0), (2000.0, 1990.0, 2020.0))


def inventory_il(price: np.ndarray | float, p0: float, pa: float, pb: float,
                 borrowed: bool) -> np.ndarray | float:
    """Independent benchmark from AMM token balances, per unit initial notional."""
    p = np.asarray(price, dtype=float)
    c = np.clip(p, pa, pb)
    x, y = 1/np.sqrt(c)-1/np.sqrt(pb), np.sqrt(c)-np.sqrt(pa)
    x0, y0 = 1/np.sqrt(p0)-1/np.sqrt(pb), np.sqrt(p0)-np.sqrt(pa)
    v0 = p0*x0+y0
    return (p*x+y-(p*x0+y0 if borrowed else v0))/v0


def inventory_delta(price: float, p0: float, pa: float, pb: float, borrowed: bool) -> float:
    """Derivative of the complete continuous AMM payoff, including boundaries."""
    x = 1/np.sqrt(np.clip(price, pa, pb))-1/np.sqrt(pb)
    x0, y0 = 1/np.sqrt(p0)-1/np.sqrt(pb), np.sqrt(p0)-np.sqrt(pa)
    return (x-x0 if borrowed else x)/(p0*x0+y0)


def quadrature(spot: float, p0: float, pa: float, pb: float, tau: float, sigma: float,
               borrowed: bool, rate: float = 0.0, yield_rate: float = 0.0) -> float:
    """Discounted expectation of actual AMM inventory under a lognormal price."""
    forward = spot*np.exp((rate-yield_rate)*tau)
    width = sigma*np.sqrt(tau)
    if width == 0:
        return np.exp(-rate*tau)*inventory_il(forward, p0, pa, pb, borrowed)
    center = np.log(forward)-0.5*width**2
    cuts = sorted([-13.0, 13.0] + [z for k in (pa, pb)
                                 if -13 < (z := (np.log(k)-center)/width) < 13])

    def density_payoff(z: float) -> float:
        """Weight the realised token inventory by the standard normal density."""
        return (inventory_il(np.exp(center+width*z), p0, pa, pb, borrowed)
                * np.exp(-0.5*z*z)/np.sqrt(2*np.pi))

    return np.exp(-rate*tau)*sum(quad(density_payoff, a, b, epsabs=2e-11,
                                     epsrel=2e-11)[0]
                                for a, b in zip(cuts[:-1], cuts[1:]))


@pytest.mark.parametrize("p0,pa,pb", RANGES)
@pytest.mark.parametrize("borrowed", [False, True])
def test_intrinsic(p0: float, pa: float, pb: float, borrowed: bool) -> None:
    """Test expiry and zero volatility at entry, both boundaries and both tails."""
    for spot in (0.8*pa, pa, p0, pb, 1.2*pb):
        reference = inventory_il(spot, p0, pa, pb, borrowed)
        for tau, vol in ((0.0, 0.6), (0.7, 0.0)):
            actual = il.compute_bsm_il_value(p0, spot, pa, pb, tau, vol, 1.0, borrowed)
            assert abs(actual - reference) < 2e-10
        delta = il.compute_bsm_il_delta(p0, spot, pa, pb, 0.0, 0.6, 1.0, borrowed)
        assert abs(p0 * (delta - inventory_delta(spot, p0, pa, pb, borrowed))) < 1e-10


@pytest.mark.parametrize("p0,pa,pb", RANGES)
@pytest.mark.parametrize("borrowed", [False, True])
def test_bsm_quadrature(p0: float, pa: float, pb: float, borrowed: bool) -> None:
    """Compare BSM to integrated token balances and delta to central differences."""
    for spot in (0.8*pa, pa, p0, pb, 1.2*pb):
        for tau, sigma in ((1/365, 0.2), (14/365, 0.6), (0.5, 1.2)):
            actual = il.compute_bsm_il_value(p0, spot, pa, pb, tau, sigma, 1.0, borrowed)
            assert abs(actual - quadrature(spot, p0, pa, pb, tau, sigma, borrowed)) < 2e-9
            h = 1e-5*spot
            up = il.compute_bsm_il_value(p0, spot+h, pa, pb, tau, sigma, 1.0, borrowed)
            down = il.compute_bsm_il_value(p0, spot-h, pa, pb, tau, sigma, 1.0, borrowed)
            delta = il.compute_bsm_il_delta(p0, spot, pa, pb, tau, sigma, 1.0, borrowed)
            assert abs(p0*(delta - (up-down)/(2*h))) < 3e-7
            for rate, yield_rate in ((0.07, 0.02), (-0.01, 0.03)):
                forward = spot*np.exp((rate-yield_rate)*tau)
                wrapped = np.exp(-rate*tau)*il.compute_bsm_il_value(
                    p0, forward, pa, pb, tau, sigma, 1.0, borrowed)
                expected = quadrature(spot, p0, pa, pb, tau, sigma, borrowed, rate, yield_rate)
                assert abs(wrapped - expected) < 2e-9


def test_constant_volatility_limit() -> None:
    """Compare the LogSV transform with the BSM limit via inventory quadrature."""
    p0, pa, pb = 2000.0, 1500.0, 2500.0
    for forward, tau, sigma in ((1400.0, 0.1, 0.4), (2000.0, 14/365, 0.6),
                                (2700.0, 0.25, 0.8)):
        params = LogSvParams(sigma0=sigma, theta=sigma, kappa1=2.0, kappa2=2.0,
                             beta=0.0, volvol=1e-5)
        actual = il.logsv_il_pricer(params, tau, forward, p0, pa, pb, notional=1.0)
        assert abs(actual - quadrature(forward, p0, pa, pb, tau, sigma, True)) < 1e-7
