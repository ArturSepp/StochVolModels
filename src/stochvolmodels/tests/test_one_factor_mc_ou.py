"""Independent Gaussian quadrature, deterministic and coupled OU path checks."""

import numpy as np
import pytest
from scipy.special import roots_hermitenorm

from stochvolmodels.models import _simulation as sim
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.exp_ou.simulation import dynamics as exp_ou
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.gaussian_vol.simulation import dynamics as gaussian
from stochvolmodels.models.heston import HestonParams
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.models.one_factor import (
    OneFactorPathModel, deterministic_variance, factor_coefficients,
)
from stochvolmodels.tests._one_factor_mc_cases import REFERENCE_CASES, SEED
from stochvolmodels.valuation import reduce_discounted_mc

OU = [c for c in REFERENCE_CASES if c.model in ("Gaussian", "ExpOU")]
IDS = [f"{c.contract.market.split()[0]}-{c.model}" for c in OU]
Z, W = roots_hermitenorm(200)
W /= np.sqrt(2*np.pi)


def _moments(p, h):
    """Closed-form moments in the actual OU coordinate."""
    if isinstance(p, ExpOUParams):
        y, center = np.log(p.sigma0), p.m
    else:
        y, center = p.sigma0, p.theta
    decay = np.exp(-p.kappa*h)
    return center+(y-center)*decay, p.volvol**2*(1-decay**2)/(2*p.kappa)


def _rates(delta, m, b, h):
    """Integrate over the remaining standard normal analytically."""
    dc, mc = delta-W@delta, m-W@m
    return np.array([W@delta, W@(dc*dc), W@(dc*mc), W@(mc*mc+b), W@m])/h


@pytest.mark.parametrize("case", OU, ids=IDS)
def test_ou_integrals(case):
    """Compare the correlation and squared kernel to a separate time quadrature."""
    p = case.params
    nodes, weights = np.polynomial.legendre.leggauss(48)
    for h in (1e-12, 1e-4, 0.25, 1.0):
        loss, q, r = sim.ou_coefficients(p.kappa, p.rho, h)
        kernel = np.exp(-p.kappa*h*(nodes+1)/2)
        np.testing.assert_allclose(
            [1-loss, q/h, r*np.sqrt(q/h)],
            [np.exp(-p.kappa*h), weights@(kernel**2)/2, p.rho*(weights@kernel)/2],
            atol=1e-12, rtol=0,
        )
    assert sim.ou_coefficients(0.0, p.rho, 0.2) == (0.0, 0.2, p.rho)


@pytest.mark.slow
@pytest.mark.parametrize("case", OU, ids=IDS)
def test_quadrature(case):
    """Test both integration rules and the five generator rates in registry coordinates."""
    p = case.params
    law = exp_ou(p) if case.model == "ExpOU" else gaussian(p)
    y = np.full_like(Z, law.initial)
    drift, variance, cov, spot_var = factor_coefficients(p, np.zeros(1))
    target = np.array([drift[0], variance[0], cov[0], spot_var[0], -0.5*spot_var[0]])
    previous = np.full(2, np.inf)
    for h in (1e-2, 1e-3, 1e-4):
        end, m, b, area = law.prepare(0.0, h, 1)(y, Z, None, 0)
        exact_mean, exact_var = _moments(p, h)
        np.testing.assert_allclose(
            [W@end, W@((end-exact_mean)**2)], [exact_mean, exact_var], atol=1e-12, rtol=0,
        )
        np.testing.assert_allclose(area, 0.5*h*(p.sigma0**2+law.levels(end)[0]), rtol=1e-13)
        # Construct the left-point comparator directly from the two Brownian integrals.
        q = exact_var/p.volvol**2
        r = p.rho*(-np.expm1(-p.kappa*h))/(p.kappa*np.sqrt(h*q))
        left = p.sigma0**2*h
        left_m = r*p.sigma0*np.sqrt(h)*Z - 0.5*left
        left_b = (1-r*r)*left
        np.testing.assert_allclose(b, (1-r*r)*area, rtol=0, atol=1e-14)
        np.testing.assert_allclose(m+b/2, left_m+left_b/2, rtol=0, atol=1e-12)
        for i, (mu, residual) in enumerate(((m, b), (left_m, left_b))):
            assert abs(W@np.exp(mu+0.5*residual)-1) <= 1e-12
            rates = _rates(end-y, mu, residual, h)
            gap = np.max(abs(rates-target)/np.maximum(1.0, abs(target)))
            assert gap < previous[i] or gap <= 1e-12
            previous[i] = gap
    assert np.max(previous) < 0.01


@pytest.mark.slow
@pytest.mark.parametrize("s", [-0.25, 0.0, 0.25])
@pytest.mark.parametrize("rho", [-1.0, 0.0, 1.0])
def test_signed_covariance(s, rho):
    """The leverage loading must change sign with signed sigma, including at zero."""
    p = GaussianVolParams(s, 0.0, 1.5, 0.4, rho)
    h = 1e-5
    step = gaussian(p).prepare(0.0, h, 1)
    end, m, b, area = step(np.full_like(Z, s), Z, None, 0)
    assert np.all(b >= 0)
    if s == 0:
        assert W@area > 0
    np.testing.assert_allclose(
        _rates(end-s, m, b, h)[2], rho*s*p.volvol, atol=1e-6, rtol=0,
    )
    assert abs(W@np.exp(m+b/2)-1) <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("p", [
    GaussianVolParams(-0.25, 0.2, 2.0, 0.0, -1.0),
    ExpOUParams(0.3, np.log(0.12), 1.2, 0.0, 1.0),
    HestonParams(0.09, 0.03, 1.0, -1.0, 0.0),
])
def test_zero_noise(p):
    """Check endpoints and areas on the whole partition, including a signed crossing."""
    t = np.array([0.0, 0.125, 0.75, 1.0])
    config = LSVMonteCarloConfig(paths=6, steps_per_year=8, seed=SEED)
    path = OneFactorPathModel(p).simulate_paths(observation_times=t, config=config, refinement=2)
    if isinstance(p, HestonParams):
        sigma = np.sqrt(p.theta+(p.v0-p.theta)*np.exp(-p.kappa*t))
    else:
        sigma = np.array([_moments(p, h)[0] for h in t])
        if isinstance(p, ExpOUParams):
            sigma = np.exp(sigma)
    for key, expected in (("sigma", sigma), ("variance", sigma**2),
                          ("quadratic_variance", deterministic_variance(p, t))):
        np.testing.assert_allclose(path.states[key], np.tile(expected, (6, 1)), atol=1e-12, rtol=0)
    assert np.ptp(path.assets[:, -1, 0]) > 0


@pytest.mark.slow
@pytest.mark.parametrize("case", OU, ids=IDS)
def test_coupled_ou(case):
    """Exact OU states agree on the partition regardless of requested refinement."""
    model = OneFactorPathModel(case.params)
    config = LSVMonteCarloConfig(paths=12, steps_per_year=8, seed=SEED)
    t = np.array([0.0, 0.015, 0.125, case.contract.ttm])
    base = model.simulate_paths(observation_times=t, config=config)
    for level in (1, 2, 4, 8):
        fine = model.simulate_paths(observation_times=t, config=config, refinement=level)
        np.testing.assert_allclose(base.states["sigma"], fine.states["sigma"], atol=1e-12, rtol=0)
    assert not np.array_equal(base.assets, fine.assets)


@pytest.mark.slow
@pytest.mark.parametrize("case", OU, ids=IDS)
def test_sampled_ou(case):
    """Test exact first and second raw moments using 65,536 independent pairs."""
    t = case.contract.ttm
    cfg = LSVMonteCarloConfig(paths=131072, steps_per_year=48, seed=SEED)
    path = OneFactorPathModel(case.params).simulate_paths(
        observation_times=np.array([0.0, t/2, t]), config=cfg, terminal_only=True,
    )
    mean, var = _moments(case.params, t)
    y = path.states["sigma"][:, -1]
    if case.model == "ExpOU":
        y = np.log(y)
    for sample, target in ((y, mean), (y*y, mean**2+var)):
        result = reduce_discounted_mc(
            sample, path.provenance["independent_group_ids"], group_size=2,
            stream_id=path.provenance["stream_id"],
        )
        # Antithetic first moments have zero sampling error up to roundoff.
        assert result.n_groups == 65536
        assert abs(result.value-target) <= max(1e-12, 3*result.standard_error)


@pytest.mark.slow
def test_exp_ou_failure():
    """Unrepresentable volatilities must raise a numerical error."""
    p = ExpOUParams(0.2, -1.0, 1.5, volvol=10000.0, rho=0.0)
    with pytest.raises(FloatingPointError, match="ExpOU"):
        exp_ou(p).prepare(0.0, 0.25, 1)(np.zeros(1), np.ones(1), None, 0)
