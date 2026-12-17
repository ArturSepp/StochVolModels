"""Numerical checks for all seven one-factor specifications, without market data."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers.chebyshev_pricer import (
    ChebyshevGrid, chebyshev_transform,
)
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVSettings
from stochvolmodels.tests._chebyshev_references import (
    analytical, finite_difference, reference_prices,
)
from stochvolmodels.utils.config import VariableType


HESTON = HestonParams(v0=0.04, theta=0.05, kappa=2.0, rho=-0.65, volvol=0.65)
GAUSSIAN = GaussianVolParams(0.2, 0.18, 3.0, 0.32, -0.45)
EXP_OU = ExpOUParams(0.2, np.log(0.21), 2.0, 0.9, -0.55)
LINEAR = LogSvParams(0.2, 0.2, 2.0, 0.0, -0.55, 0.8)
QUADRATIC = LogSvParams(0.2, 0.2, 2.0, 5.0, 0.5, 0.9)
GARCH = GarchDiffusionParams(0.04, 0.05, 2.0, 1.3, -0.45)
THREE_HALVES = ThreeHalvesParams(0.09, 1.8, 12.0, 2.0, -0.5)
MODELS = (HESTON, GAUSSIAN, EXP_OU, LINEAR, QUADRATIC, GARCH, THREE_HALVES)
NAMES = ("heston", "gaussian", "exp_ou", "linear", "quadratic", "garch", "three_halves")


def _slice():
    return OptionChain.slice_to_chain(ttm=0.5, forward=1.0, discfactor=0.98,
                                      strikes=np.array([0.9, 1.0, 1.1]),
                                      optiontypes=np.array(["P", "C", "C"]))


@pytest.mark.parametrize("p", MODELS, ids=NAMES)
def test_transform_conventions_and_pde(p):
    phi = np.array([0, -1, -0.5 + 3j, -0.5 - 3j, 2j, -1 - 2j])
    result = chebyshev_transform(p, np.array([0.25, 0.0]), phi)
    np.testing.assert_array_equal(result[1], np.ones(len(phi)))
    np.testing.assert_array_equal(result[0, :2], np.ones(2))
    np.testing.assert_allclose(result[0, 2], result[0, 3].conjugate(), atol=1e-10)
    ref = finite_difference(p, 0.25, phi[2:], n=1000, steps=256)
    np.testing.assert_allclose(result[0, 2:], ref, atol=3e-6, rtol=0)


@pytest.mark.parametrize("p", [HESTON, GAUSSIAN, THREE_HALVES, replace(HESTON, v0=0.0),
                               GaussianVolParams(-0.15, 0.12, 2.0, 0.4, 0.6)])
def test_analytical_transform(p):
    phi = np.array([-0.5 + 0.1j, -0.5 + 2j, -0.5 + 7j, -0.5 + 24j, 3j, -1 + 6j])
    t = np.array([0.05, 0.5, 1.5])
    ref = np.array([analytical(p, maturity, phi) for maturity in t])
    np.testing.assert_allclose(chebyshev_transform(p, t, phi), ref, atol=1e-7, rtol=0)


@pytest.mark.parametrize("p", [HestonParams(0.0387, 0.0004, 2.93, 0.195, 1.512),
                               GaussianVolParams(-0.15, 0.12, 2.0, 0.4, 0.6)])
def test_short_maturity_high_frequencies(p):
    # An insufficiently resolved variance layer leaves a spurious Fourier tail.
    phi = -0.5 + 1j * np.array([128, 256, 512, 1024, 2048])
    t = 12 / 365
    actual = chebyshev_transform(p, np.array([t]), phi, grid=ChebyshevGrid(120))
    np.testing.assert_allclose(actual[0], analytical(p, t, phi), atol=2e-7, rtol=0)


@pytest.mark.slow
@pytest.mark.parametrize("p", MODELS, ids=NAMES)
def test_prices_against_independent_pde_and_analytical_solutions(p):
    prices = OneFactorSVPricer().price_chain(_slice(), p)[0]
    coarse = reference_prices(p, n=400, steps=128)
    fine = reference_prices(p, n=800, steps=256, order=36)
    np.testing.assert_allclose(coarse, fine, rtol=0, atol=1e-6)
    np.testing.assert_allclose(prices, fine, rtol=0, atol=3e-7)
    if isinstance(p, (HestonParams, GaussianVolParams, ThreeHalvesParams)):
        np.testing.assert_allclose(prices, reference_prices(p, exact=True, order=40),
                                   rtol=0, atol=1e-9)


@pytest.mark.slow
def test_prices_on_ragged_chain_and_discounted_parity():
    chain = OptionChain(ttms=np.array([0.1, 0.5]), forwards=np.array([99.0, 100.0]),
                        discfactors=np.array([0.99, 0.98]), ids=None,
                        strikes_ttms=[np.array([101.0, 101.0]), np.array([90.0, 100.0, 110.0])],
                        optiontypes_ttms=[np.array(["P", "C"]), np.array(["P", "C", "C"])])
    prices = OneFactorSVPricer().price_chain(chain, HESTON)
    assert prices[0][1] - prices[0][0] == pytest.approx(-0.99 * 2, abs=1e-11)
    np.testing.assert_allclose(prices[1], 100 * reference_prices(HESTON, exact=True),
                               rtol=0, atol=1e-7)


def test_matrix_exponential_fallback(monkeypatch):
    def singular(*args):
        raise np.linalg.LinAlgError("defective eigensystem")

    monkeypatch.setattr(np.linalg, "eig", singular)
    phi = np.array([-0.5 + 2j, -0.5 + 4j])
    result = chebyshev_transform(HESTON, np.array([0.5]), phi)
    np.testing.assert_allclose(result[0], analytical(HESTON, 0.5, phi), atol=1e-9, rtol=0)


@pytest.mark.parametrize("p", [
    replace(EXP_OU, rho=0.01), replace(GARCH, rho=0.01), replace(QUADRATIC, beta=5.01),
    replace(LINEAR, beta=0.01), replace(THREE_HALVES, c=0.01, volvol=1.0, rho=0.9),
    replace(HESTON, v0=-0.01), replace(GAUSSIAN, theta=np.nan), replace(HESTON, rho=1.01),
    replace(LINEAR, H=0.25), replace(LINEAR, vol_backbone=np.ones(1)),
])
def test_invalid_parameters_rejected_even_at_exact_endpoints(p):
    with pytest.raises(ValueError):
        chebyshev_transform(p, np.array([0.0]), np.array([-1]))


def test_martingale_equalities_and_invalid_requests():
    for p in (replace(QUADRATIC, beta=5.0), replace(LINEAR, beta=0.0),
              replace(THREE_HALVES, c=0.25, volvol=1.0, rho=0.75)):
        assert chebyshev_transform(p, np.array([0.1]), np.array([-1]))[0, 0] == 1
    with pytest.raises(ValueError, match="degree"):
        ChebyshevGrid(17)
    with pytest.raises(ValueError, match="upper bound"):
        chebyshev_transform(HESTON, [1.0], [-0.5], grid=ChebyshevGrid(width=0.04))
    with pytest.raises(ValueError, match="maturities"):
        chebyshev_transform(HESTON, [-0.2], [-0.5])
    with pytest.raises(ValueError, match="strip"):
        chebyshev_transform(HESTON, [1.0], [-1.1])
    with pytest.raises(ValueError, match="money-market"):
        OneFactorSVPricer().price_chain(_slice(), HESTON, is_spot_measure=False)
    with pytest.raises(ValueError, match="LOG_RETURN"):
        OneFactorSVPricer().price_chain(_slice(), HESTON, variable_type=VariableType.Q_VAR)


def test_underresolved_domain_fails_closed():
    with pytest.raises(FloatingPointError, match="state grid price change"):
        OneFactorSVPricer().price_chain(
            _slice(), EXP_OU, settings=SVSettings(grid=ChebyshevGrid(24, 0.1)),
        )


@pytest.mark.parametrize("p", [
    replace(HESTON, theta=0.04, volvol=0.0),
    replace(GAUSSIAN, sigma0=-0.2, theta=-0.2, volvol=0.0),
    replace(EXP_OU, m=np.log(0.2), volvol=0.0),
    replace(LINEAR, beta=0.0, volvol=0.0),
    replace(QUADRATIC, beta=0.0, volvol=0.0),
    replace(GARCH, theta=0.04, volvol=0.0),
    replace(THREE_HALVES, v0=0.04, a=1.0, c=25.0, volvol=0.0),
], ids=NAMES)
def test_black_limit(p):
    phi = np.array([-0.5, -0.5 + 2j, -0.5 + 20j])
    times = np.array([0.0, 0.1, 2.0])
    expected = np.exp(0.5 * 0.04 * times[:, None] * phi * (1 + phi))
    np.testing.assert_allclose(chebyshev_transform(p, times, phi), expected, rtol=0, atol=2e-15)
    prices = OneFactorSVPricer().price_chain(_slice(), p)[0]
    k = _slice().strikes_ttms[0]
    std = 0.2 * np.sqrt(0.5)
    d1 = -np.log(k) / std + 0.5 * std
    black = ndtr(d1) - k * ndtr(d1 - std) - np.maximum(1 - k, 0)
    np.testing.assert_allclose(prices, 0.98 * black, rtol=0, atol=1e-10)


def test_deterministic_variance_term_structure_and_zero_gaussian():
    p = replace(HESTON, volvol=0.0)
    phi = np.array([-0.5 + 3j, 1j])
    t = np.array([0.1, 1.5])
    ref = np.array([analytical(p, maturity, phi) for maturity in t])
    np.testing.assert_allclose(chebyshev_transform(p, t, phi), ref, rtol=0, atol=1e-13)
    zero = replace(GAUSSIAN, sigma0=0.0, theta=0.0, volvol=0.0)
    np.testing.assert_array_equal(OneFactorSVPricer().price_chain(_slice(), zero)[0], np.zeros(3))
