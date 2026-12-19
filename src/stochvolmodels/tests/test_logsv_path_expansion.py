"""Path-centred LogSV expansion: published limit, exact limits, accuracy and failures."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv import affine_expansion as ex
from stochvolmodels.models.logsv import path_expansion as pe
from stochvolmodels.models.logsv.factor import deterministic_variance
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import factor_width
from stochvolmodels.pricers import one_factor_sv as sv
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from stochvolmodels.utils import _fourier_quadrature as quadrature

THETA, SIGMA0, PATH = pe.ExpansionCenter.THETA, pe.ExpansionCenter.SIGMA0, pe.ExpansionCenter.PATH
# Volatility starts below the drift level of a quadratic model, and far above it in a linear one.
BELOW = LogSvParams(sigma0=0.12, theta=0.25, kappa1=1.5, kappa2=10.0, beta=-0.5, volvol=1.0)
ABOVE = LogSvParams(sigma0=0.20, theta=0.05, kappa1=3.0, kappa2=0.0, beta=-0.1, volvol=0.8)
T = np.array([0.08, 0.25])
PHI = -0.5 + 1j * np.array([0.5, 2.0, 8.0, 30.0])


def _reference(p: LogSvParams) -> np.ndarray:
    """Chebyshev collocation on a grid refined well beyond the package default."""
    return chebyshev_transform(p, T, PHI, grid=ChebyshevGrid(200, 0.8 * factor_width(p)))


@pytest.mark.parametrize("order,degree", [(ex.ExpansionOrder.FIRST, 2),
                                          (ex.ExpansionOrder.SECOND, 4)])
@pytest.mark.parametrize("phi", [-.5 + 3j, -.5 + .01j, -.5 + 700j, -.2 + 1j])
def test_theta_centre_is_the_published_system(order, degree, phi) -> None:
    """Centre theta reproduces Eq. (4.16) at degree two and Eq. (4.24) at degree four."""
    p = BELOW
    vartheta2 = p.beta ** 2 + p.volvol ** 2
    m, lin, h = ex.func_a_ode_quadratic_terms(p.theta, p.kappa1, p.kappa2, p.beta, p.volvol,
                                              phi, 0j, expansion_order=order)
    rng = np.random.default_rng(7)
    for _ in range(5):
        a = rng.normal(size=degree + 1) + 1j * rng.normal(size=degree + 1)
        actual = pe._rhs(0., a, 0, 1., p.sigma0, p.theta, p.kappa1, p.kappa2, p.beta,
                         vartheta2, phi)
        np.testing.assert_allclose(actual, ex.func_rhs(0., a, m, lin, h), rtol=1e-12, atol=1e-10)


def test_theta_degree_four_reproduces_second_order_logs() -> None:
    t = np.array([0., .08, .25])
    z = -.5 + 1j * np.array([0., .3, 4., 40.])
    actual = pe.path_expansion_logs(BELOW, t, z, center=THETA, degree=4)
    np.testing.assert_allclose(actual, sv._expansion_logs(BELOW, t, z), rtol=0, atol=1e-12)


@pytest.mark.parametrize("sigma0", [0.12, 0.25, 0.6])
def test_deterministic_path(sigma0) -> None:
    p = replace(BELOW, sigma0=sigma0)
    t = np.array([0., .1, .7, 2., 30.])
    m, dm = pe.deterministic_vol_path(p, t)
    assert m[0] == sigma0
    h = 1e-6
    inner = t[1:-1]
    central = (pe.deterministic_vol_path(p, inner + h)[0]
               - pe.deterministic_vol_path(p, inner - h)[0]) / (2 * h)
    np.testing.assert_allclose(dm[1:-1], central, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(m[-1], p.theta, rtol=0, atol=1e-12)
    assert np.all(np.diff(m) * np.sign(p.theta - sigma0) >= 0)
    linear = replace(p, kappa2=0.)
    expected = linear.theta + (sigma0 - linear.theta) * np.exp(-linear.kappa1 * t)
    np.testing.assert_allclose(pe.deterministic_vol_path(linear, t)[0], expected, rtol=1e-14)
    with pytest.raises(ValueError, match="nonnegative"):
        pe.deterministic_vol_path(p, np.array([-1.]))


@pytest.mark.parametrize("kappa2", [0., 5.])
def test_path_centre_is_exact_without_noise(kappa2) -> None:
    p = replace(BELOW, sigma0=.4, theta=.1, kappa2=kappa2, beta=0., volvol=0.)
    t = np.array([0., .1, .5, 2.])
    z = np.array([-.5, -.5 + 3j, -.2 + 10j])
    expected = 0.5 * deterministic_variance(p, t)[:, None] * (z * (1 + z))
    np.testing.assert_allclose(pe.path_expansion_logs(p, t, z), expected, rtol=1e-9, atol=1e-12)


def test_martingale_nodes_and_zero_maturity() -> None:
    logs = pe.path_expansion_logs(BELOW, np.array([0., .25]), np.array([0., -1., -.5 + 2j]))
    assert np.all(logs[0] == 0) and np.all(logs[:, :2] == 0) and logs[1, 2] != 0


@pytest.mark.parametrize("p,tolerance", [(ABOVE, 1e-5), (BELOW, 5e-5)])
def test_path_centre_improves_published_expansion(p, tolerance) -> None:
    """Small noise and an initial volatility away from theta: the case the centre addresses."""
    ref = _reference(p)
    published = np.max(np.abs(np.exp(sv._expansion_logs(p, T, PHI)) - ref))
    errors = {}
    for degree in (4, 6, 8):
        for centre in (SIGMA0, PATH):
            values = np.exp(pe.path_expansion_logs(p, T, PHI, center=centre, degree=degree))
            errors[centre, degree] = np.max(np.abs(values - ref))
    assert errors[PATH, 6] < tolerance and published > 50 * errors[PATH, 6]
    assert errors[PATH, 4] > errors[PATH, 6] > errors[PATH, 8]
    assert all(errors[PATH, d] < errors[SIGMA0, d] for d in (4, 6, 8))


@pytest.mark.parametrize("p", [ABOVE, BELOW])
def test_path_expansion_prices_within_tolerance(p) -> None:
    """Implied volatilities through the pricer against refined collocation, in points."""
    plan = sv.SVSettings(plan=quadrature.FourierPlan(np.r_[0., 2. ** np.arange(-1, 9)]))
    chain = OptionChain.get_uniform_chain(ttms=np.array([0.25]), ids=np.array(["3m"]),
                                          forwards=np.array([1.0]),
                                          strikes=np.array([0.9, 1.0, 1.1]))
    pricer = sv.OneFactorSVPricer()
    fine = replace(plan, grid=ChebyshevGrid(200, 0.8 * factor_width(p)))
    ref = pricer.compute_model_ivols_for_chain(chain, p, method=sv.SVMethod.CHEBYSHEV,
                                               settings=fine)[0]
    gaps = {m: 100 * np.max(np.abs(pricer.compute_model_ivols_for_chain(
        chain, p, method=m, settings=plan)[0] - ref)) for m in sv._EXPANSIONS}
    assert gaps[sv.SVMethod.PATH_EXPANSION] < 0.005 < 0.02 < gaps[sv.SVMethod.AFFINE_EXPANSION]


@pytest.mark.parametrize("kwargs,error", [
    (dict(center="path"), TypeError), (dict(degree=1), ValueError),
    (dict(degree=13), ValueError), (dict(degree=True), ValueError),
    (dict(degree=6.), ValueError),
])
def test_reject_invalid_controls(kwargs, error) -> None:
    with pytest.raises(error):
        pe.path_expansion_logs(BELOW, T, PHI, **kwargs)


def test_reject_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="LogSvParams"):
        pe.path_expansion_logs(HestonParams(.04, .04, 2., -.5, .3), T, PHI)
    with pytest.raises(ValueError, match="martingale"):
        pe.path_expansion_logs(replace(BELOW, beta=11.), T, PHI)
    for t, z in [([-.1], PHI), (T, [.1 + 1j]), ([], PHI), (T, [np.nan])]:
        with pytest.raises(ValueError):
            pe.path_expansion_logs(BELOW, t, z)


@pytest.mark.parametrize("end,success", [(.04, True), (.1, False)])
def test_incomplete_ode_names_expiry_and_frequency(monkeypatch, end, success) -> None:
    sol = SimpleNamespace(t=[end], y=np.zeros((7, 1)), success=success, message="test")
    monkeypatch.setattr(pe, "solve_ivp", lambda *args, **kwargs: sol)
    with pytest.raises(FloatingPointError, match="incomplete coefficient ODE.*expiry=0.1, u=80"):
        sv.resolve_transform(BELOW, method=sv.SVMethod.PATH_EXPANSION)(BELOW, [.1], [-.5 + 80j])


def test_log_guard_precedes_exponential(monkeypatch) -> None:
    y = np.zeros((7, 1))
    y[0] = 1e6
    monkeypatch.setattr(pe, "solve_ivp", lambda *args, **kwargs: SimpleNamespace(
        t=[.1], y=y, success=True))
    with pytest.raises(FloatingPointError, match="PATH_EXPANSION.*invalid log modulus.*u=80"):
        sv.resolve_transform(BELOW, method=sv.SVMethod.PATH_EXPANSION)(BELOW, [.1], [-.5 + 80j])
