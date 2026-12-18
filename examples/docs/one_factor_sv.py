"""Offline one-factor pricing, parameter recovery and signed Gaussian checks.

Run from a checkout with python -m examples.docs.one_factor_sv.
All premiums are discounted. Volatility errors are in percentage points.
"""

from dataclasses import fields, replace
from enum import Enum, auto

import numpy as np
from scipy.special import ndtr

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston import HestonParams
from stochvolmodels.models.logsv import LogSvParams
from stochvolmodels.models.one_factor import factor_coefficients, factor_spec
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pde_solvers import Grid1D, TensorGrid2D
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid
from stochvolmodels.pricers.logsv_pde_pricer import LogSvPdePricer
from stochvolmodels.pricers.one_factor_sv import (
    OneFactorSVPricer, SVFitSpec, SVMethod, SVMomentPolicy, SVSettings, supported_methods,
)


class Locals(Enum):
    PRICE = auto()
    HESTON = auto()
    LOGSV = auto()
    GAUSSIAN = auto()


pricer = OneFactorSVPricer()
chain = OptionChain.get_uniform_chain(
    ttms=np.array([0.25]), ids=np.array(["3m"]), forwards=np.array([1.0]),
    strikes=np.array([0.95, 1.00, 1.05]),
)
logsv = dict(sigma0=0.20, theta=0.20, kappa1=3.0, beta=-0.4, volvol=0.6)
cases = {
    "Heston": HestonParams(v0=0.04, theta=0.04, kappa=3.0, rho=-0.4, volvol=0.3),
    "Gaussian": GaussianVolParams(sigma0=0.20, theta=0.20, kappa=3.0, rho=-0.4, volvol=0.25),
    "ExpOU": ExpOUParams(sigma0=0.20, m=np.log(0.20), kappa=3.0, rho=-0.4, volvol=0.6),
    "Linear LogSV": LogSvParams(kappa2=0.0, **logsv),
    "Quadratic LogSV": LogSvParams(kappa2=5.0, **logsv),
    "GARCH": GarchDiffusionParams(v0=0.04, theta=0.04, kappa=3.0, rho=-0.4, volvol=1.0),
    "3/2": ThreeHalvesParams(v0=0.04, a=2.0, c=50.0, rho=-0.4, volvol=3.0),
}

# Absolute native-coordinate limits, fixed before either optimisation.
limits = {"sigma0": 1e-4, "beta": 1e-3, "v0": 1e-4, "rho": 1e-3}


# Rounded article values at K = F. SE is in basis points of the discounted forward.
article = {
    "Heston": (0.0392, 0.0392, 0.88),
    "Gaussian": (0.0408, 0.0407, 1.18),
    "ExpOU": (0.0405, 0.0405, 0.85),
    "Linear LogSV": (0.0399, 0.0398, 1.48),
    "Quadratic LogSV": (0.0398, 0.0397, 1.42),
    "GARCH": (0.0395, 0.0395, 0.76),
    "3/2": (0.0396, 0.0396, 0.64),
}


def check_heston(data, params, prices):
    """Compare every strike with adaptive inversion of the analytic transform."""
    exact = pricer.price_chain(data, params, method=SVMethod.EXACT_TRANSFORM)
    scales = data.forwards * data.discfactors
    gap = max(np.max(np.abs(a - b)) / scale
              for a, b, scale in zip(prices, exact, scales, strict=True))
    print(f"Heston max price gap / DF = {gap:.3g}")
    assert gap < 2e-6, (params, gap)


def compare_prices():
    """Couple time grids by retaining the partition, stream and block size."""
    print("Model            Chebyshev       MC 182           SE     fine - base")
    for name, params in cases.items():
        cheb = pricer.price_chain(chain, params, method=SVMethod.CHEBYSHEV)
        settings = dict(nb_path=16384, seed=20261218, nb_steps_per_year=360,
                        antithetic=True, estimator="conditional", capped=True)
        base, fine = {}, {}
        coarse, _ = pricer.model_mc_price_chain(
            chain, params, refinement=0, diagnostics=base, **settings,
        )
        mc, se = pricer.model_mc_price_chain(
            chain, params, refinement=1, diagnostics=fine, **settings,
        )
        assert base["stream_id"] == fine["stream_id"]
        assert base["interval_steps"] == (91,) and fine["interval_steps"] == (182,)
        assert fine["groups"] == 8192 and fine["group_size"] == 2
        change = mc[0] - coarse[0]
        print(f"{name:16} {cheb[0][1]:.8f}   {mc[0][1]:.8f}   "
              f"{se[0][1]:.8f}   {change[1]:+.8f}")
        # A smoke check on these three liquid strikes, not a bound on bias.
        assert np.all(se[0] > 0)
        assert np.all(np.abs(mc[0] - cheb[0]) < 5 * se[0]), (name, mc[0], cheb[0], se[0])
        assert abs(change[1]) < 0.1 * se[0][1]
        expected = article[name]
        np.testing.assert_allclose([cheb[0][1], mc[0][1]], expected[:2], rtol=0, atol=5e-5)
        assert abs(1e4 * se[0][1] - expected[2]) < 0.005
        if isinstance(params, HestonParams):
            check_heston(chain, params, cheb)


def grid(degree, width):
    """Freeze a composite Gauss-Legendre rule in frequency units for the search."""
    edges = np.r_[0., 2. ** np.arange(-1, 10)]
    x, w = np.polynomial.legendre.leggauss(16)
    half = np.diff(edges)[:, None] / 2
    nodes = edges[:-1, None] + half * (1 + x)
    return SVSettings(grid=ChebyshevGrid(degree, width),
                      u=nodes.ravel(), du_weights=(half * w).ravel())


def market(truth, fine):
    """Generate out-of-the-money quotes, including wings to exercise the delta cut."""
    data = OptionChain(
        ttms=np.array([0.15, 0.60]), ids=np.array(["short", "long"]),
        forwards=np.array([100., 102.]), discfactors=np.array([0.98, 0.95]),
        strikes_ttms=[np.array([84., 92., 96., 100., 104., 108., 116.]),
                      np.array([70., 84., 92., 102., 110., 118., 134.])],
        optiontypes_ttms=[np.array(list("PPPCCCC")) for _ in range(2)],
    )
    prices = pricer.price_chain(data, truth, settings=fine)
    data.mid_ivs = list(data.compute_model_ivols_from_chain_data(prices))
    return data


def check_weights(data, fit):
    """Reconstruct forward delta and relative Black vegas independently."""
    assert len(fit.weights) == len(data.ttms) == 2
    for i, t in enumerate(data.ttms):
        s = data.mid_ivs[i] * np.sqrt(t)
        d1 = np.log(data.forwards[i] / data.strikes_ttms[i]) / s + 0.5 * s
        delta = ndtr(d1) - (data.optiontypes_ttms[i] == "P")
        keep = np.flatnonzero(np.abs(delta) > 0.05)
        assert len(keep) == 5 < len(delta)
        np.testing.assert_array_equal(fit.selected_indices[i], keep)
        # F, D, sqrt(t) and the normal density constant cancel within a row.
        v = np.exp(-0.5 * d1[keep]**2)
        np.testing.assert_allclose(fit.weights[i], v / (2 * v.sum()), atol=1e-12, rtol=0)


def check_pde(fit):
    """Compare the long ATM call with two PDE meshes independent of the transform."""
    c = fit.selected_chain
    f, d = c.forwards[-1], c.discfactors[-1]
    j, = np.flatnonzero(c.strikes_ttms[-1] == f)
    atm = OptionChain.slice_to_chain(c.ttms[-1], f, np.array([f]), np.array(["C"]), d)
    first = LogSvPdePricer().price_chain(atm, fit.params)[0][0]
    mesh = TensorGrid2D(
        Grid1D.concentrated(-2.4, 2.4, 241, 0.0, 0.1), Grid1D.uniform(0.0, 2.0, 121),
    )
    solver = LogSvPdePricer(grid=mesh, steps_per_interval=512)
    second = solver.price_chain(atm, fit.params)[0][0]
    gaps = np.abs(np.array([first, fit.prices[-1][j]]) - second) / (d * f)
    print(f"LogSV PDE mesh and transform gaps / DF = {gaps}")
    assert np.all(gaps < 2e-4), (fit.params, first, second, fit.prices[-1][j])


def recover(truth, start, bounds, width):
    """Freeze the market, fit two coordinates, then replay the validated prices."""
    search = grid(48, width)
    fine = grid(72, 1.2 * width)
    data = market(truth, fine)
    spec = SVFitSpec(
        bounds=bounds, min_abs_delta=0.05, is_vega_weighted=True,
        moment_policy=SVMomentPolicy.FINITE_VARIANCE_SECOND_MOMENT,
        validation_settings=(fine,), iv_tol_pp=0.005, max_nfev=35, diff_step=1e-5,
    )
    fit = pricer.fit_chain(data, start, spec=spec, settings=search)
    assert fit.nfev > 1 and fit.final_settings is fine
    fixed = {f.name: getattr(truth, f.name) for f in fields(truth) if f.name not in bounds}
    assert fit.fixed_fields == fixed
    assert all(getattr(fit.params, name) == value for name, value in fixed.items())
    print(type(truth).__name__, "nfev", fit.nfev, "quotes", list(map(len, fit.weights)))
    for name in bounds:
        target = getattr(truth, name)
        value = getattr(fit.params, name)
        error = abs(value - target)
        print(f"{name}: {getattr(start, name)} -> {value:.9g}, absolute error {error:.3g}")
        assert getattr(start, name) != target and error < limits[name], (name, error)

    check_weights(data, fit)
    errors = 100 * (np.concatenate(fit.ivols) - np.concatenate(fit.selected_chain.mid_ivs))
    gap = fit.numerical_checks["grid_0_gap_pp"]
    worst = np.max(np.abs(errors))
    print(f"Max IV error {worst:.3g} pp, grid change {gap:.3g} pp")
    assert worst < 0.005 and gap < 0.005
    np.testing.assert_allclose(fit.objective, np.dot(np.concatenate(fit.weights), errors**2))
    replay = pricer.price_chain(fit.selected_chain, fit.params, settings=fit.final_settings)
    np.testing.assert_array_equal(np.concatenate(replay), np.concatenate(fit.prices))
    if isinstance(truth, HestonParams):
        check_heston(fit.selected_chain, fit.params, replay)
    else:
        check_pde(fit)


def signed_gaussian():
    """Follow a subclass through coefficient dispatch and the constant-loading limit."""
    class SignedExample(GaussianVolParams):
        pass

    p = SignedExample(**vars(cases["Gaussian"]))
    assert factor_spec(p) is factor_spec(cases["Gaussian"])
    assert supported_methods(p) == (SVMethod.CHEBYSHEV,)
    sigma = np.array([-0.2, 0.2])
    factor_spec(p).validate(p)
    rates = factor_coefficients(p, sigma - p.sigma0)
    np.testing.assert_allclose(rates.drift, [1.2, 0.0])
    np.testing.assert_allclose(rates.variance, [0.0625, 0.0625])
    np.testing.assert_allclose(rates.covariance, [0.02, -0.02])
    np.testing.assert_allclose(rates.return_variance, [0.04, 0.04])
    price = pricer.price_chain(chain, replace(p, volvol=0.), method=SVMethod.CHEBYSHEV)
    black = 2 * ndtr(0.5 * p.sigma0 * np.sqrt(chain.ttms[0])) - 1
    np.testing.assert_allclose(price[0][1], black, rtol=0, atol=1e-9)
    print("Gaussian signed covariance", rates.covariance, "constant ATM", price[0][1])


def run_local(local: Locals) -> None:
    """Run one offline demonstration with its numerical checks."""
    if local is Locals.PRICE:
        compare_prices()
    elif local is Locals.HESTON:
        truth = cases["Heston"]
        start = replace(truth, v0=0.05, rho=-0.25)
        bounds = {"v0": (0.02, 0.08), "rho": (-0.9, 0.8)}
        recover(truth, start, bounds, width=1.25)
    elif local is Locals.LOGSV:
        truth = cases["Quadratic LogSV"]
        start = replace(truth, sigma0=0.23, beta=-0.25)
        bounds = {"sigma0": (0.1, 0.3), "beta": (-1., 0.2)}
        recover(truth, start, bounds, width=3.0)
    elif local is Locals.GAUSSIAN:
        signed_gaussian()
    else:
        raise ValueError(local)


if __name__ == "__main__":
    for case in Locals:
        run_local(local=case)
