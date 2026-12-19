"""Path-centred expansion of the LogSV transform against Chebyshev collocation.

Run from a checkout with python -m examples.docs.path_expansion.
All parameters are synthetic except EQ_6_4, the published Bitcoin fit of Sepp and
Rakhmonov (2023), Eq. (6.4). Implied volatility (IV) gaps are in volatility points.
"""

from dataclasses import replace
from enum import Enum, auto

import numpy as np
from scipy.special import roots_legendre

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv import LogSvParams
from stochvolmodels.models.logsv.factor import deterministic_variance
from stochvolmodels.models.logsv.path_expansion import (
    DEFAULT_DEGREE, ExpansionCenter, deterministic_vol_path, path_expansion_logs,
)
from stochvolmodels.models.one_factor import factor_width
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from stochvolmodels.pricers.one_factor_sv import (
    OneFactorSVPricer, SVMethod, SVSettings, resolve_transform, supported_methods,
)


class Locals(Enum):
    PUBLISHED = auto()
    ZERO_NOISE = auto()
    ACCURACY = auto()
    DEGREE = auto()
    NOISE_LIMIT = auto()
    ORDER = auto()
    CRITERION = auto()
    COLLOCATION = auto()


# Volatility starts far above, below and at the drift level, with moderate noise.
SURFACES = {
    "Above": LogSvParams(sigma0=0.20, theta=0.05, kappa1=3.0, kappa2=0.0, beta=-0.1, volvol=0.8),
    "Below": LogSvParams(sigma0=0.12, theta=0.25, kappa1=1.5, kappa2=10.0, beta=-0.5, volvol=1.0),
    "At theta": LogSvParams(sigma0=0.20, theta=0.20, kappa1=3.0, kappa2=5.0, beta=-0.4,
                            volvol=0.6),
}
NOISY = LogSvParams(sigma0=0.15, theta=0.20, kappa1=2.0, kappa2=10.0, beta=-2.0, volvol=2.5)
EQ_6_4 = LogSvParams(sigma0=0.41, theta=0.38, kappa1=2.21, kappa2=2.18, beta=0.50, volvol=3.06)

# Rounded article values: largest IV gap of the published and path-centred expansions.
ARTICLE = {"Above": (0.0691, 1e-4), "Below": (0.497, 0.00115), "At theta": (1e-4, 1e-4)}

pricer = OneFactorSVPricer()
chain = OptionChain.get_uniform_chain(
    ttms=np.array([0.08, 0.25]), ids=np.array(["1m", "3m"]), forwards=np.array([1.0, 1.0]),
    strikes=np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]),
)


def frequencies(order: int = 16) -> SVSettings:
    """Composite Gauss-Legendre nodes on [0, 2048] with unscaled du weights."""
    z, w = roots_legendre(order)
    edges = np.array([0., 1., 4., 16., 64., 256., 512., 1024., 2048.])
    half = np.diff(edges)[:, None] / 2
    return SVSettings(u=(edges[:-1, None] + half * (1 + z)).ravel(),
                      du_weights=(half * w).ravel())


NODES = frequencies()


def ivols(p: LogSvParams, method: SVMethod, settings: SVSettings = NODES) -> np.ndarray:
    """Black IVs of the whole chain, both expiries, on the fixed frequency nodes."""
    return np.concatenate(pricer.compute_model_ivols_for_chain(chain, p, method=method,
                                                               settings=settings))


def reference(p: LogSvParams) -> np.ndarray:
    """Collocation on two refined grids; their IVs must agree to 1e-5 points."""
    width = factor_width(p)
    fine, finer = (ivols(p, SVMethod.CHEBYSHEV, replace(NODES, grid=ChebyshevGrid(n, s * width)))
                   for n, s in ((160, 1.0), (200, 0.8)))
    assert 100 * np.max(np.abs(fine - finer)) < 1e-5
    return finer


def gaps(p: LogSvParams) -> dict:
    """Largest absolute IV gap of each expansion against refined collocation, in points."""
    ref = reference(p)
    return {m: 100 * np.max(np.abs(ivols(p, m) - ref))
            for m in (SVMethod.AFFINE_EXPANSION, SVMethod.PATH_EXPANSION)}


def published() -> None:
    """Centre theta and degree four solve the second-order system of Eq. (4.24)."""
    p = SURFACES["Below"]
    t = np.array([0.08, 0.25])
    phi = -0.5 + 1j * np.array([0.0, 0.3, 4.0, 40.0])
    second_order = resolve_transform(p, method=SVMethod.AFFINE_EXPANSION)(p, t, phi)
    theta_four = np.exp(path_expansion_logs(p, t, phi, center=ExpansionCenter.THETA, degree=4))
    assert np.max(np.abs(theta_four - second_order)) < 1e-12
    assert supported_methods(p) == (SVMethod.CHEBYSHEV, SVMethod.AFFINE_EXPANSION,
                                    SVMethod.PATH_EXPANSION)
    print("published system reproduced; default degree", DEFAULT_DEGREE)


def zero_noise() -> None:
    """Without noise the path centre is exact, and Y stays at zero along the path."""
    p = replace(SURFACES["Below"], beta=0.0, volvol=0.0)
    t = np.array([0.08, 0.25, 1.0])
    phi = np.array([-0.5, -0.5 + 3j, -0.5 + 30j])
    m, dm = deterministic_vol_path(p, t)
    exact = 0.5 * deterministic_variance(p, t)[:, None] * phi * (1 + phi)
    assert np.allclose(path_expansion_logs(p, t, phi), exact, rtol=1e-9, atol=1e-12)
    assert np.allclose(dm, (p.kappa1 + p.kappa2 * m) * (p.theta - m), rtol=1e-12)
    assert [round(x, 3) for x in m] == [0.146, 0.190, 0.247]
    print("zero-noise path", m.round(4))


def accuracy() -> None:
    """IV gaps of both expansions on the three surfaces against refined collocation."""
    for name, p in SURFACES.items():
        g = gaps(p)
        old, new = g[SVMethod.AFFINE_EXPANSION], g[SVMethod.PATH_EXPANSION]
        noise = (p.beta ** 2 + p.volvol ** 2) * chain.ttms[-1]
        print(f"{name:9s} v2T={noise:.3f} published={old:.5f} path={new:.6f}")
        quoted_old, quoted_new = ARTICLE[name]
        if quoted_old < 1e-3:
            assert old < quoted_old and new < quoted_new
        else:
            assert abs(old - quoted_old) < 0.005 * quoted_old
            assert new < quoted_new * 1.005 and (name == "Above" or new > 0.995 * quoted_new)


def degree() -> None:
    """Transform error against collocation for three centres and degrees at small noise."""
    p = SURFACES["Below"]
    t = np.array([0.08, 0.25])
    phi = -0.5 + 1j * np.array([0.5, 2.0, 8.0, 30.0])
    ref = chebyshev_transform(p, t, phi, grid=ChebyshevGrid(200, 0.8 * factor_width(p)))
    error = {}
    for centre in ExpansionCenter:
        for n in (4, 6, 8):
            values = np.exp(path_expansion_logs(p, t, phi, center=centre, degree=n))
            error[centre, n] = np.max(np.abs(values - ref))
    rounded = {k: float(f"{v:.2g}") for k, v in error.items()}
    print(rounded)
    assert [rounded[ExpansionCenter.THETA, n] for n in (4, 6, 8)] == [3.5e-3, 5.2e-4, 8.2e-5]
    assert [rounded[ExpansionCenter.PATH, n] for n in (4, 6, 8)] == [1.2e-4, 9.8e-6, 2.5e-6]
    assert [rounded[ExpansionCenter.SIGMA0, n] for n in (4, 6, 8)] == [2.7e-4, 5.7e-5, 3.2e-5]


def noise_limit() -> None:
    """At v2T = 2.56 the path-centred expansion is worse than the published one."""
    g = gaps(NOISY)
    old, new = g[SVMethod.AFFINE_EXPANSION], g[SVMethod.PATH_EXPANSION]
    print(f"noisy published={old:.3f} path={new:.1f}")
    assert round(old, 2) == 8.45 and round(new) == 155


def order() -> None:
    """Small-noise order of the truncation at sigma0 = theta, without and with leverage."""
    t, x = 0.25, 4.0
    noise = np.array([0.005, 0.01, 0.02])
    for rho, expected in ((0.0, (3, 5)), (-0.7, (2, 4))):
        errors = {2: [], 4: []}
        for v2t in noise:
            vt = np.sqrt(v2t / t)
            p = LogSvParams(sigma0=0.2, theta=0.2, kappa1=8.0, kappa2=0.0, beta=rho * vt,
                            volvol=np.sqrt(1 - rho ** 2) * vt)
            # Fourier-weighted variance x = lambda sigma0^2 t, lambda = 1/8 + u^2/2.
            u = np.sqrt(2 * (x / (p.sigma0 ** 2 * t) - 0.125))
            phi = np.array([-0.5 + 1j * u])
            grid = ChebyshevGrid(240, 1.2 * factor_width(p))
            exact = np.log(chebyshev_transform(p, np.array([t]), phi, grid=grid))[0, 0]
            for n in errors:
                approx = path_expansion_logs(p, np.array([t]), phi, center=ExpansionCenter.THETA,
                                             degree=n)[0, 0]
                errors[n].append(abs(approx - exact))
        slopes = [np.polyfit(np.log(noise), np.log(errors[n]), 1)[0] for n in (2, 4)]
        print(f"rho={rho}: error order in v2T for degrees 2 and 4:", np.round(slopes, 2))
        assert tuple(round(s) for s in slopes) == expected


def mode_rate(p: LogSvParams, n: int) -> float:
    """Real part of the diagonal entry for A_n, Eqs. (4.17) and (4.25), on Re(Phi) = -1/2."""
    kappa = p.kappa1 + p.kappa2 * p.theta
    return 0.5 * (p.beta ** 2 + p.volvol ** 2) * n * (n - 1) - n * (kappa - p.theta * p.beta)


def criterion() -> None:
    """Top-mode amplification r_N t against the IV gaps at the published Bitcoin fit."""
    p = EQ_6_4
    width = factor_width(p)
    rows = {}
    for days in (7, 14, 28, 91):
        t = days / 365
        k = np.exp(np.linspace(-2.5, 2.5, 11) * p.sigma0 * np.sqrt(t))
        one = OptionChain(ttms=np.array([t]), forwards=np.ones(1), discfactors=np.ones(1),
                          ids=np.array([f"{days}d"]), strikes_ttms=(k,),
                          optiontypes_ttms=(np.where(k < 1, "P", "C"),))
        ref, check = (pricer.compute_model_ivols_for_chain(
            one, p, method=SVMethod.CHEBYSHEV,
            settings=replace(NODES, grid=ChebyshevGrid(n, s * width)),
        )[0] for n, s in ((200, 0.8), (240, 1.0)))
        assert 100 * np.max(np.abs(ref - check)) < 1e-3
        rows[days] = [mode_rate(p, 4) * t, mode_rate(p, 6) * t] + [
            100 * np.max(np.abs(pricer.compute_model_ivols_for_chain(
                one, p, method=m, settings=NODES)[0] - ref))
            for m in (SVMethod.AFFINE_EXPANSION, SVMethod.PATH_EXPANSION)]
        print(f"{days:3d} days: r4 t={rows[days][0]:.2f} r6 t={rows[days][1]:.2f} "
              f"published={rows[days][2]:.4f} path={rows[days][3]:.4f}")
    # Rounded article values: r_4 t, r_6 t and the largest IV gaps of both expansions.
    quoted = {7: (0.89, 2.4, 0.0058, 0.00027), 14: (1.8, 4.9, 0.030, 0.0103),
              28: (3.6, 9.8, 0.39, 0.22), 91: (11.5, 31.7, 32.0, 158.0)}
    for days, values in quoted.items():
        assert np.allclose(rows[days], values, rtol=0.02), (days, rows[days])
    return rows


def refinement_errors(p: LogSvParams, t: float, x: np.ndarray) -> tuple[dict, dict]:
    """Largest error of log g when collocation and the expansion raise their degree."""
    phi = -0.5 + 1j * np.sqrt(2 * (x / (p.sigma0 ** 2 * t) - 0.125))
    ttm, width = np.array([t]), factor_width(p)
    exact, check = (np.log(chebyshev_transform(p, ttm, phi, grid=ChebyshevGrid(240, s * width)))[0]
                    for s in (1.2, 1.0))
    assert np.max(np.abs(exact - check)) < 1e-8
    collocation = {n: np.max(np.abs(np.log(chebyshev_transform(
        p, ttm, phi, grid=ChebyshevGrid(n, width)))[0] - exact)) for n in (16, 24, 32, 48, 64, 80)}
    expansion = {}
    for centre in (ExpansionCenter.THETA, ExpansionCenter.PATH):
        for n in (2, 4, 6, 8):
            try:
                logs = path_expansion_logs(p, ttm, phi, center=centre, degree=n)[0]
                expansion[centre, n] = np.max(np.abs(logs - exact))
            except FloatingPointError:
                expansion[centre, n] = np.inf
    return collocation, expansion


def collocation() -> None:
    """Collocation converges with the degree where the expansion diverges (v2T = 2.56)."""
    cheb, exp = refinement_errors(NOISY, 0.25, np.array([0.5, 2.0]))
    print({n: f"{e:.1e}" for n, e in cheb.items()})
    print({f"{c.name} {n}": f"{e:.1e}" for (c, n), e in exp.items()})
    # Rounded article values: one significant figure for collocation, two for the expansion.
    assert {n: float(f"{cheb[n]:.0e}") for n in (16, 24, 32, 48)} == {
        16: 9e-3, 24: 4e-4, 32: 3e-5, 48: 3e-7}
    assert 1e-9 < cheb[64] < 4e-9 and cheb[80] < 1e-9
    quoted = {(ExpansionCenter.THETA, 2): 0.16, (ExpansionCenter.THETA, 4): 0.044,
              (ExpansionCenter.THETA, 6): 0.096, (ExpansionCenter.THETA, 8): 2.6,
              (ExpansionCenter.PATH, 2): 0.11, (ExpansionCenter.PATH, 4): 0.043,
              (ExpansionCenter.PATH, 6): 0.21, (ExpansionCenter.PATH, 8): 1.5}
    for key, value in quoted.items():
        assert np.isclose(exp[key], value, rtol=0.05), (key, exp[key])


def run_local(local: Locals) -> None:
    """Dispatch one documentation case."""
    if local is Locals.PUBLISHED:
        published()
    elif local is Locals.ZERO_NOISE:
        zero_noise()
    elif local is Locals.ACCURACY:
        accuracy()
    elif local is Locals.DEGREE:
        degree()
    elif local is Locals.NOISE_LIMIT:
        noise_limit()
    elif local is Locals.ORDER:
        order()
    elif local is Locals.CRITERION:
        criterion()
    elif local is Locals.COLLOCATION:
        collocation()
    else:
        raise ValueError(local)


if __name__ == "__main__":
    for case in Locals:
        run_local(case)
