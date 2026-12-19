"""Path-centred expansion of the LogSV transform against Chebyshev collocation.

Run from a checkout with python -m examples.docs.path_expansion.
All parameters are synthetic. Implied volatility (IV) gaps are in volatility points.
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


# Volatility starts far above, below and at the drift level, with moderate noise.
SURFACES = {
    "Above": LogSvParams(sigma0=0.20, theta=0.05, kappa1=3.0, kappa2=0.0, beta=-0.1, volvol=0.8),
    "Below": LogSvParams(sigma0=0.12, theta=0.25, kappa1=1.5, kappa2=10.0, beta=-0.5, volvol=1.0),
    "At theta": LogSvParams(sigma0=0.20, theta=0.20, kappa1=3.0, kappa2=5.0, beta=-0.4,
                            volvol=0.6),
}
NOISY = LogSvParams(sigma0=0.15, theta=0.20, kappa1=2.0, kappa2=10.0, beta=-2.0, volvol=2.5)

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
    else:
        raise ValueError(local)


if __name__ == "__main__":
    for case in Locals:
        run_local(case)
