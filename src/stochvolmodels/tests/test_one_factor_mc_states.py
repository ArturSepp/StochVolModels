"""Implicit one-factor steps, state conversions, reciprocal moments and path valuation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import roots_hermitenorm, wrightomega

from stochvolmodels.models import _simulation as sim
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.garch_diffusion.simulation import dynamics as garch
from stochvolmodels.models.logsv import LogSvModel
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.logsv.simulation import dynamics as logsv
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.models.one_factor import (
    OneFactorPathModel, deterministic_variance, factor_coefficients,
)
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.models.three_halves.simulation import _positive_root, dynamics as three_halves
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVMethod
from stochvolmodels.products.payoffs import EuropeanOptionPayoff
from stochvolmodels.tests._one_factor_mc_cases import REFERENCE_CASES, SEED
from stochvolmodels.valuation import value_paths

STEPS = {"Linear": logsv, "Quadratic": logsv, "GARCH": garch, "ThreeHalves": three_halves}
NEW = [c for c in REFERENCE_CASES if c.model in STEPS]
ROOT = [c for c in NEW if c.model == "ThreeHalves"]
Z, W = roots_hermitenorm(200)
W /= np.sqrt(2*np.pi)


def _name(case):
    return f"{case.contract.market.split()[0]}-{case.model}"


@pytest.mark.parametrize("case", [c for c in NEW if c not in ROOT], ids=_name)
def test_log_oracle(case):
    """Compare generated steps with independent Lambert bounds in log coordinates."""
    p = case.params
    law = STEPS[case.model](p)
    if case.model == "GARCH":
        k1, k2, eta = p.kappa, 0.0, p.volvol
    else:
        k1, k2, eta = p.kappa1, p.kappa2, np.hypot(p.beta, p.volvol)
    z = np.array([-8., -4., 0., 4., 8.])
    for h in (1/12, 1/52, 1/360):
        a, d = h*k1*p.theta, h*k2
        c = law.initial + h*(k2*p.theta-k1-eta**2/2) + eta*np.sqrt(h)*z
        x = law.prepare(0., h, 1)(np.full_like(z, law.initial), z, None, 0)[0]
        upper = c+wrightomega(np.log(a)-c)
        if d:
            lower = c-wrightomega(np.log(d)+c)
            assert np.all((lower-1e-12 <= x) & (x <= upper+1e-12))
        else:
            np.testing.assert_allclose(x, upper, atol=1e-12, rtol=0)
        np.testing.assert_allclose(x-a*np.exp(-x)+d*np.exp(x), c, atol=1e-12, rtol=0)
        for actual, rhs in zip(x, c, strict=True):
            root, it, residual = sim._solve_log(rhs, a, d)
            assert 0 <= it <= 64 and abs(residual) <= 1e-12
            assert abs(root-actual) <= 1e-12


def test_log_boundaries():
    """Zero drift terms, one-sided drift and very large displacements remain resolvable."""
    for c in (-600., -10., 0., 10., 600.):
        for a, d in ((0., 0.), (0., 0.1), (0.2, 0.), (0.2, 0.1)):
            x, it, residual = sim._solve_log(c, a, d)
            assert 0 <= it <= 64 and abs(residual) <= 1e-12
            assert abs(x-a*np.exp(-x)+d*np.exp(x)-c) <= 1e-12
    for c in (np.nan, np.inf):
        assert not np.isfinite(sim._solve_log(c, 0.2, 0.1)[2])


def test_solver_failure_context(monkeypatch):
    """Exhaust the numerical budget and require a replayable failure instead of a path."""
    monkeypatch.setattr(sim, "_LOG_ITERATIONS", 1)
    with pytest.raises(FloatingPointError, match="log-BEM") as caught:
        OneFactorSVPricer().simulate_terminal_values(
            NEW[0].params, ttm=0.08, nb_path=2, seed=7, nb_steps_per_year=12,
        )
    for text in ("logsv_linear", "block=0", "interval start=", "path=0", "residual=",
                 "iterations=1", "params="):
        assert text in str(caught.value)


@pytest.mark.parametrize("case", ROOT, ids=_name)
def test_reciprocal_roots(case):
    """Check the polynomial directly, especially the cancellation-prone negative branch."""
    p = case.params
    for h in (1/12, 1/52, 1/360):
        a, g = 1+p.a*h/2, h*(4*p.c+3*p.volvol**2)/8
        for b in (-1e80, -100., -1., 0., 1., 100., 1e80):
            y = _positive_root(b, a, g)
            assert y > 0 and np.isfinite(y)
            assert abs(a*y*y-b*y-g) <= 1e-12*(a*y*y+abs(b*y)+g)
        z = np.array([-8., -4., 0., 4., 8.])
        initial = np.full_like(z, 1/np.sqrt(p.v0))
        y = three_halves(p).prepare(0., h, 1)(initial, z, None, 0)[0]
        b = initial-0.5*p.volvol*np.sqrt(h)*z
        assert np.all(y > 0)
        assert np.all(abs(a*y*y-b*y-g) <= 1e-12*(a*y*y+abs(b*y)+g))


def _targets(case, y):
    """Use log-state registry rates or the independent reciprocal-root Itô coefficients."""
    p = case.params
    if case.model == "ThreeHalves":
        nu = p.volvol
        return np.array([(4*p.c+3*nu**2)/(8*y)-p.a*y/2, nu**2/4,
                         -p.rho*nu/(2*y), 1/y**2, -0.5/y**2])
    rates = factor_coefficients(p, np.zeros(1))
    return np.array([a[0] for a in rates] + [-0.5*rates.return_variance[0]])


@pytest.mark.parametrize("case", NEW, ids=_name)
def test_generator_and_martingale(case):
    """Compare five infinitesimal rates and integrate out the residual normal exactly."""
    p = case.params
    law = STEPS[case.model](p)
    target = _targets(case, law.initial)
    y = np.full_like(Z, law.initial)
    s = np.sqrt(target[3])
    rho = p.beta/np.hypot(p.beta, p.volvol) if isinstance(p, LogSvParams) else p.rho
    previous = np.full(2, np.inf)
    for h in (1e-2, 1e-3, 1e-4):
        step = law.prepare(0., h, 1)
        end, m, b, area = step(y, Z, None, 0)
        np.testing.assert_allclose(area, 0.5*h*(s*s+law.levels(end)[0]), rtol=1e-13)
        np.testing.assert_allclose(b, (1-rho**2)*area, atol=1e-14, rtol=1e-12)
        u = np.sin(Z)
        direct = step(y, Z, u, 0)[1]
        np.testing.assert_allclose(direct, m+np.sqrt(b)*u, atol=1e-14, rtol=0)
        # The reference uses only the initial volatility, including in the residual.
        left = rho*s*np.sqrt(h)*Z-0.5*h*s*s
        left_b = (1-rho**2)*h*s*s
        np.testing.assert_allclose(m+b/2, left+left_b/2, atol=1e-12, rtol=0)
        dy = end-y
        dc = dy-W@dy
        for j, (mu, residual) in enumerate(((m, b), (left, left_b))):
            assert abs(W@np.exp(mu+residual/2)-1) <= 1e-12
            mc = mu-W@mu
            rates = np.array([W@dy, W@(dc*dc), W@(dc*mc), W@(mc*mc+residual), W@mu])/h
            gap = max(abs(rates-target)/np.maximum(1., abs(target)))
            assert gap < previous[j] or gap <= 1e-12
            previous[j] = gap
    assert max(previous) < 0.01


@pytest.mark.parametrize("p,bind", [
    (LogSvParams(0.22, 0.3, 1.2, 0., -0.4, 0.), logsv),
    (LogSvParams(0.22, 0.3, 0., 0.4, 0.4, 0.), logsv),
    (GarchDiffusionParams(0.04, 0.09, 2., 1., -1.), garch),
    (ThreeHalvesParams(0.04, 2., 0.5, 1., 1.), three_halves),
])
def test_perfect_leverage(p, bind):
    """At either correlation endpoint a stochastic factor leaves no orthogonal shock."""
    law = bind(p)
    z = np.array([-2., 0., 2.])
    state = np.full_like(z, law.initial)
    step = law.prepare(0., 0.01, 1)
    _, m, b, area = step(state, z, None, 0)
    assert np.all(area > 0)
    np.testing.assert_array_equal(b, 0.)
    np.testing.assert_array_equal(m, step(state, z, z+1, 0)[1])


@pytest.mark.parametrize("p", [
    LogSvParams(0.3, 0.17, 2., 0., 0., 0.),
    LogSvParams(0.3, 0.17, 1., 3., 0., 0.),
    LogSvParams(0.3, 0.17, 0., 0., 0., 0.),
    GarchDiffusionParams(0.04, 0.09, 2., 0., 1.),
    ThreeHalvesParams(0.04, 2., 0.5, 0., -1.),
])
def test_no_factor_noise(p):
    """Volatility and integrated variance are deterministic, asset returns remain random."""
    t = np.array([0., 0.02, 0.25, 0.9])
    paths = OneFactorPathModel(p).simulate_paths(
        observation_times=t, config=LSVMonteCarloConfig(paths=6, steps_per_year=12), refinement=1,
    )
    if isinstance(p, LogSvParams):
        speed = p.kappa1+p.kappa2*p.theta
        gap = p.sigma0-p.theta
        integral = -np.expm1(-speed*t)/speed if speed else t
        variance = (p.theta+gap*np.exp(-speed*t)/(1+p.kappa2*gap*integral))**2
    elif isinstance(p, GarchDiffusionParams):
        variance = p.theta+(p.v0-p.theta)*np.exp(-p.kappa*t)
    else:
        variance = 1/(p.c/p.a+(1/p.v0-p.c/p.a)*np.exp(-p.a*t))
    for key, expected in (("variance", variance), ("sigma", np.sqrt(variance)),
                          ("quadratic_variance", deterministic_variance(p, t))):
        np.testing.assert_allclose(paths.states[key], np.tile(expected, (6, 1)), atol=1e-12, rtol=0)
    x = paths.states["log_zero_drift_return"]
    assert np.ptp(x[:, -1]) > 0
    np.testing.assert_allclose(x[:3]+x[3:], -paths.states["quadratic_variance"][:3], atol=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("case", REFERENCE_CASES, ids=_name)
def test_pricer_and_payoff(case):
    """Verify native units and grouped pathwise payoffs for each model and skew direction."""
    p, c = case.params, case.contract
    config = LSVMonteCarloConfig(paths=96, steps_per_year=48, seed=SEED)
    times = np.array([0., 0.025, 0.125, c.ttm])
    opts = dict(config=config, observation_times=times, groups_per_block=17, refinement=1)
    model = OneFactorPathModel(p)
    paths = model.simulate_paths(**opts)
    pricer = OneFactorSVPricer()
    x, native, area = pricer.simulate_terminal_values(p, ttm=c.ttm, **opts)
    t, sigma = pricer.simulate_vol_paths(p, **opts)
    key = "variance" if case.model in ("Heston", "GARCH", "ThreeHalves") else "sigma"
    np.testing.assert_array_equal(times, t)
    assert sigma.shape == (96, 4)
    np.testing.assert_array_equal(sigma, paths.states["sigma"])
    for v, label in ((x, "log_zero_drift_return"), (native, key), (area, "quadratic_variance")):
        assert v.shape == (96,)
        np.testing.assert_array_equal(v, paths.states[label][:, -1])
    np.testing.assert_allclose(paths.states["variance"], sigma**2, rtol=2e-14)
    assert np.all(np.diff(paths.states["quadratic_variance"], axis=1) >= 0)
    payoff = EuropeanOptionPayoff(
        asset_id="zero_drift_price", expiry=c.ttm, strike=c.strike, option_type=c.side, unit="USD",
    )
    ids = paths.provenance["independent_group_ids"]
    result = value_paths(paths=paths, payoff=payoff, discount_factor=0.98,
                         independent_group_ids=ids)
    sign = 1 if c.side == "C" else -1
    cash = 0.98*np.maximum(sign*(np.exp(x)-c.strike), 0)
    pairs = np.bincount(ids, weights=cash)/2
    assert result.n_independent_groups == 48
    np.testing.assert_allclose([result.value, result.standard_error],
                               [pairs.mean(), pairs.std(ddof=1)/np.sqrt(48)], atol=1e-14, rtol=0)


def test_pricer_requests():
    """Aliases are checked once, including for zero maturity and invalid requests."""
    pricer = OneFactorSVPricer()
    p = NEW[0].params
    cfg = LSVMonteCarloConfig(paths=9, steps_per_year=12, seed=7, antithetic=False)
    for method in (pricer.simulate_vol_paths, pricer.simulate_terminal_values):
        for change in (dict(nb_path=8), dict(nb_steps_per_year=13), dict(seed=8),
                       dict(antithetic=True), dict(ttm=0.2, observation_times=[0., 0.1]),
                       dict(ttm=-1), dict(ttm=np.inf), dict(measure="Q_INVERSE"),
                       dict(is_spot_measure=False)):
            with pytest.raises(ValueError):
                method(p, config=cfg, **change)
        with pytest.raises(TypeError):
            method(p, method=SVMethod.CHEBYSHEV)
        with pytest.raises(TypeError):
            method(p, config=object())
        opts = dict(nb_path=9, nb_steps_per_year=12, seed=7, antithetic=False)
        expected = method(p, ttm=0.25, config=cfg)
        for values in (method(p, ttm=0.25, **opts), method(p, ttm=0.25, config=cfg, **opts)):
            for a, b in zip(values, expected, strict=True):
                np.testing.assert_array_equal(a, b)
    t, sigma = pricer.simulate_vol_paths(p, ttm=0.25, config=cfg)
    np.testing.assert_array_equal(t, np.linspace(0., 0.25, 5))
    _, s, _ = pricer.simulate_terminal_values(p, ttm=0.25, config=cfg)
    np.testing.assert_allclose(sigma[:, -1], s, atol=1e-12, rtol=0)
    for case in REFERENCE_CASES[:7]:
        x, native, area = pricer.simulate_terminal_values(case.params, ttm=0., config=cfg)
        t, s = pricer.simulate_vol_paths(case.params, ttm=0., config=cfg)
        np.testing.assert_array_equal(t, [0.])
        np.testing.assert_array_equal((x, area), np.zeros((2, 9)))
        assert s.shape == (9, 1)
        p0 = case.params
        initial = p0.v0 if hasattr(p0, "v0") else p0.sigma0
        np.testing.assert_allclose(native, initial, atol=1e-15, rtol=0)
    signed = replace(REFERENCE_CASES[1].params, sigma0=-0.2)
    assert np.all(pricer.simulate_vol_paths(signed, ttm=0., config=cfg)[1] == -0.2)


def test_input_boundaries():
    """Reject invalid parameters before stepping, even on the zero-time grid."""
    p = NEW[0].params
    for invalid in (replace(p, H=0.4), replace(p, beta=0.1, kappa2=0.0),
                    replace(p, nodes=np.array([0.])), replace(p, weights=np.array([1.])),
                    GarchDiffusionParams(0.04, 0.03, 1., 0.5, 0.1),
                    ThreeHalvesParams(0.04, 2., 0.49, 1., 1.)):
        with pytest.raises(ValueError):
            OneFactorSVPricer().simulate_terminal_values(invalid, ttm=0., nb_path=2)


@pytest.mark.slow
def test_logsv_tapes_remain_separate():
    """Repeated explicit-path and implicit-path requests each replay their own randoms."""
    p = next(c.params for c in NEW if c.model == "Quadratic")
    t = np.array([0., 0.02, 0.125])
    cfg = LSVMonteCarloConfig(paths=20, steps_per_year=12, seed=SEED)
    legacy = LogSvModel(p)
    model = OneFactorPathModel(p)
    request = dict(measure="Q_MMA", observation_times=t, spot0=1., n_paths=20,
                   steps_per_year=12, seed=SEED)
    before = legacy.simulate_paths(**request)
    first = model.simulate_paths(config=cfg, observation_times=t)
    after = legacy.simulate_paths(**request)
    second = model.simulate_paths(config=cfg, observation_times=t)
    assert before.scheme == "logsv_explicit_log_euler_trapezoidal_qvar_v1"
    assert first.scheme == "logsv_quadratic_log_bem_trapezoidal_qvar_v1"
    np.testing.assert_array_equal(before.assets, after.assets)
    np.testing.assert_array_equal(first.assets, second.assets)
    assert not np.array_equal(first.assets, before.assets)


@pytest.mark.slow
@pytest.mark.parametrize("case", ROOT, ids=_name)
def test_reciprocal_cir_moments(case):
    """Check both raw moments of 1/V against the noncentral chi-square law."""
    p, t = case.params, case.contract.ttm
    u, ell, d = 1/p.v0, (p.c+p.volvol**2)/p.a, np.exp(-p.a*t)
    mean = ell+(u-ell)*d
    var = p.volvol**2*(u*d*(1-d)+ell*(1-d)**2/2)/p.a
    config = LSVMonteCarloConfig(131072, int(np.ceil(127/t)), SEED)
    for level in (0, 2, 4):
        path = OneFactorPathModel(p).simulate_paths(
            observation_times=[0., t], config=config, refinement=level,
        )
        assert path.provenance["interval_step_counts"] == (128*2**level,)
        ids = path.provenance["independent_group_ids"]
        inv = 1/path.states["variance"][:, -1]
        assert np.isfinite(inv).all() and np.all(inv > 0)
        np.testing.assert_array_equal(np.bincount(ids), np.full(65536, 2))
        for sample, target in ((inv, mean), (inv**2, var+mean**2)):
            pairs = np.bincount(ids, weights=sample)/2
            if level == 4:
                se = pairs.std(ddof=1)/np.sqrt(len(pairs))
                assert abs(pairs.mean()-target) <= max(1e-12, 3*se)
