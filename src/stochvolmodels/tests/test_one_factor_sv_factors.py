"""Family ownership, generator conventions and pricing-domain regression checks."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from typing import get_args

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from stochvolmodels.models import one_factor as sv
from stochvolmodels.models._factor import Boundary, Coordinate
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv import LogSvModel
from stochvolmodels.models.logsv.coefficients import LogSvPdeCoefficients
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pde_solvers import Grid1D, TensorGrid2D
from stochvolmodels.pricers import chebyshev_pricer as cheb

HESTON = HestonParams(v0=0.03, theta=0.05, kappa=2.0, rho=-0.6, volvol=0.8)
SIGNED = GaussianVolParams(0.18, -0.12, 2.0, 0.32, -0.4)
EXP = ExpOUParams(0.16, np.log(0.25), 2.0, 0.8, -0.3)
LINEAR = LogSvParams(0.25, 0.17, 3.0, 0.0, -0.45, 0.7)
QUAD = LogSvParams(0.25, 0.17, 3.0, 5.0, 0.45, 0.7)
GARCH = GarchDiffusionParams(0.03, 0.05, 2.0, 1.25, -0.4)
THREE = ThreeHalvesParams(0.04, 1.5, 10.0, 2.5, 0.6)
CASES = (HESTON, SIGNED, EXP, LINEAR, QUAD, GARCH, THREE)
FAMILY_PARAMS = (
    ("gaussian_vol", SIGNED), ("exp_ou", EXP),
    ("garch_diffusion", GARCH), ("three_halves", THREE),
)


def test_parameter_base_owner() -> None:
    """The shared base is a leaf module and the pricer re-exports the same class."""
    from stochvolmodels.models import base
    from stochvolmodels.pricers.model_pricer import ModelParams

    assert base.__name__ == "stochvolmodels.models.base"
    assert Path(base.__file__).name == "base.py"
    assert base.ModelParams is ModelParams
    assert ModelParams.__module__ == base.__name__


@pytest.mark.parametrize("family,p", FAMILY_PARAMS)
def test_parameter_owner_and_copy(family, p) -> None:
    """The package, generator and registry share one native parameter class."""
    from stochvolmodels.models.base import ModelParams

    package = import_module(f"stochvolmodels.models.{family}")
    owner = import_module(package.__name__ + ".params")
    cls = type(p)
    assert cls.__module__ == owner.__name__ == package.__name__ + ".params"
    assert Path(owner.__file__).name == "params.py"
    assert getattr(owner, cls.__name__) is getattr(package, cls.__name__) is cls
    assert issubclass(cls, ModelParams)
    copied = cls.copy(p)
    assert type(copied) is cls and copied == p and copied is not p
    assert sv.factor_spec(copied) is import_module(package.__name__ + ".factor").SPEC


@pytest.mark.parametrize("family,p", FAMILY_PARAMS)
def test_parameter_module_rejects_nested_factor(family, p) -> None:
    """A params module cannot expose a second copy of the family generator."""
    name = f"stochvolmodels.models.{family}.params.factor"
    with pytest.raises(ModuleNotFoundError) as exc:
        import_module(name)
    assert exc.value.name == name
    assert sv.factor_spec(p) is import_module(f"stochvolmodels.models.{family}.factor").SPEC


def test_parameter_imports_keep_transitions_lazy() -> None:
    """Check fresh imports independently of other tests that exercised Monte Carlo."""
    script = """
import sys
from importlib import import_module

sys.path.insert(0, sys.argv[1])
from stochvolmodels.models import one_factor

for family in sys.argv[2:]:
    package = import_module("stochvolmodels.models." + family)
    params = import_module(package.__name__ + ".params")
    assert params is not package
    assert package.__name__ + ".simulation" not in sys.modules
assert "stochvolmodels.models._simulation" not in sys.modules
assert "stochvolmodels.pricers.one_factor_sv" not in sys.modules
"""
    root = str(Path(sv.__file__).resolve().parents[2])
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, root, *(name for name, _ in FAMILY_PARAMS)],
        check=True,
    )


def test_registry_uses_only_family_imports() -> None:
    """A parameter class has one owner, even when it covers two drift specifications."""
    classes = {type(p) for p in CASES}
    assert len(classes) == 6
    assert classes == set(get_args(sv.OneFactorParams)) == set(sv._FAMILIES)
    for cls in classes:
        assert not hasattr(sv, cls.__name__)
    assert sv.factor_spec(LINEAR) is sv.factor_spec(QUAD)
    assert sv.factor_spec(QUAD).coordinate == sv.factor_spec(EXP).coordinate
    assert sv.factor_spec(QUAD).boundary is Boundary.LOG_LEVEL
    assert sv.factor_spec(EXP).boundary is Boundary.NEUMANN
    assert sv.factor_spec(HESTON).boundary is Boundary.HESTON
    assert sv.factor_spec(SIGNED).coordinate is Coordinate.SIGNED_VOLATILITY
    with pytest.raises(TypeError, match="unsupported.*str"):
        sv.factor_spec("unknown")


@pytest.mark.parametrize("p", CASES)
def test_initial_state_and_local_rates(p: sv.OneFactorParams) -> None:
    spec = sv.factor_spec(p)
    spec.validate(p)
    state = spec.initial_state(p)
    assert state == (p.v0 if p is HESTON else 0.0)
    v = p.v0 if hasattr(p, "v0") else p.sigma0**2
    rates = sv.factor_coefficients(p, np.array([state]))
    np.testing.assert_allclose(rates.return_variance, [v])
    assert all(field.shape == (1,) for field in rates)
    assert sv.deterministic_variance(p, np.array([0.1])) is None
    rho = p.beta / np.hypot(p.beta, p.volvol) if isinstance(p, LogSvParams) else p.rho
    np.testing.assert_allclose(rates.covariance, rho * np.sqrt(v * rates.variance))


@pytest.mark.parametrize("p", [LINEAR, QUAD, replace(QUAD, beta=-0.7)])
def test_log_coordinates_against_independent_adi_generator(p: LogSvParams) -> None:
    """Transform the physical-volatility ADI operator, including its Itô drift."""
    grid = TensorGrid2D(Grid1D.uniform(-1, 1, 5), Grid1D.uniform(0.025, 1.25, 19))
    physical = LogSvPdeCoefficients(LogSvModel(p)).evaluate(0.125, grid)
    s = grid.y_mesh
    rates = sv.factor_coefficients(p, np.log(s / p.sigma0))
    expected = (
        physical.drift_y / s - physical.variance_y / s**2,
        2 * physical.variance_y / s**2,
        physical.covariance_xy / s,
        2 * physical.variance_x,
    )
    for actual, reference in zip(rates, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=2e-14, atol=2e-15)


def test_sign_and_attainable_boundaries() -> None:
    """A signed loading changes leverage sign, and variance can start at zero."""
    s = np.array([-0.18, 0., 0.18])
    signed = sv.factor_coefficients(SIGNED, s - SIGNED.sigma0)
    np.testing.assert_allclose(signed.covariance, SIGNED.rho * SIGNED.volvol * s)
    np.testing.assert_allclose(signed.return_variance, s**2)
    p = replace(HESTON, v0=0.0)
    assert sv.factor_width(p) > 0
    b, a, c, v = sv.factor_coefficients(p, np.array([0.]))
    np.testing.assert_array_equal([b[0], a[0], c[0], v[0]], [p.kappa*p.theta, 0, 0, 0])
    assert sv.factor_width(replace(THREE, c=0.25, volvol=1., rho=0.75)) > 0
    assert sv.factor_width(replace(QUAD, beta=QUAD.kappa2)) > 0
    assert sv.factor_width(replace(LINEAR, beta=0.)) > 0


@pytest.mark.parametrize(("p", "expected"), [
    (HESTON, max(5 * HESTON.v0, 5 * HESTON.theta + 8 * HESTON.volvol**2 / HESTON.kappa)),
    (SIGNED, 0.30 + 8 * 0.32 / 2),
    (replace(EXP, m=np.log(EXP.sigma0) + 9), 9 + 8 * 0.8 / 2),
    (LINEAR, 4.5),
    (replace(QUAD, theta=QUAD.sigma0*np.exp(-8)), 10.),
    (replace(GARCH, theta=GARCH.v0*np.exp(7)), 9.),
    (replace(THREE, v0=THREE.a/THREE.c*np.exp(-9)), 11.),
])
def test_prototype_width_for_separated_levels(p: sv.OneFactorParams, expected: float) -> None:
    assert sv.factor_width(p) == pytest.approx(expected)


def test_explicit_grid_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the width and degree actually reaching the differentiation matrices."""
    calls = []
    original = cheb._operator

    def record(p: sv.OneFactorParams, degree: int, width: float, ratio: float) -> tuple:
        calls.append((degree, width))
        return original(p, degree, width, ratio)

    monkeypatch.setattr(cheb, "_operator", record)
    cheb.chebyshev_transform(LINEAR, [0.1], [-0.5])
    cheb.chebyshev_transform(LINEAR, [0.1], [-0.5], grid=cheb.ChebyshevGrid(56, 3.2))
    assert calls == [(80, 4.5), (56, 3.2)]


@pytest.mark.parametrize(("p", "message"), [
    (replace(HESTON, v0=-0.03), "v0.*-0.03"),
    (replace(SIGNED, rho=1.3), "rho.*1.3"),
    (replace(SIGNED, theta=np.inf), "theta.*inf"),
    (replace(EXP, sigma0=0.), "sigma0.*0.0"),
    (replace(GARCH, rho=0.2), "rho.*0.2"),
    (replace(QUAD, beta=5.1), "beta.*5.1"),
    (replace(THREE, c=0.2, volvol=1., rho=0.9), "rho.*0.9"),
])
def test_domain_errors_name_values(p: sv.OneFactorParams, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sv.factor_width(p)


@pytest.mark.parametrize("p", CASES)
def test_deterministic_integral_against_physical_flow(p: sv.OneFactorParams) -> None:
    """Integrate each noiseless SDE and cumulative variance in physical coordinates."""
    q = replace(p, volvol=0., **({"beta": 0.} if isinstance(p, LogSvParams) else {}))
    times = np.array([0., 0.1, 1.2])
    start = q.v0 if hasattr(q, "v0") else q.sigma0

    def rhs(t: float, state: np.ndarray) -> tuple[float, float]:
        x = state[0]
        if isinstance(q, ThreeHalvesParams):
            return x * (q.a - q.c * x), x
        if isinstance(q, LogSvParams):
            return (q.kappa1 + q.kappa2 * x) * (q.theta - x), x**2
        if isinstance(q, ExpOUParams):
            return q.kappa * x * (q.m - np.log(x)), x**2
        return q.kappa * (q.theta - x), x**2 if isinstance(q, GaussianVolParams) else x

    ref = solve_ivp(rhs, (0., times[-1]), [start, 0.], t_eval=times, method="DOP853",
                    atol=1e-14, rtol=1e-12)
    assert ref.success
    actual = sv.deterministic_variance(q, times)
    np.testing.assert_allclose(actual, ref.y[1], atol=5e-14, rtol=1e-11)


@pytest.mark.parametrize("p", [replace(GARCH, volvol=2.), replace(LINEAR, beta=-1., volvol=1.)])
def test_moment_threshold_does_not_restrict_prices(p: sv.OneFactorParams) -> None:
    assert sv.factor_width(p) > 0
    with pytest.raises(ValueError, match="infinite second moment"):
        sv.stationary_moments(p)
    assert np.isfinite(sv.stationary_moments(replace(p, volvol=p.volvol*0.999))).all()


def test_logsv_stationary_density_and_limiting_regimes() -> None:
    """Check the Bessel ratios by integrating the density directly."""
    p = QUAD
    r = 2 / (p.volvol**2 + p.beta**2)

    def integral(power: int) -> float:
        def integrand(s: float) -> float:
            return np.exp((power + r*(p.kappa2*p.theta-p.kappa1) - 2)*np.log(s)
                          - r*(p.kappa1*p.theta/s + p.kappa2*s))

        return quad(integrand, 0., np.inf, epsabs=1e-13, epsrel=1e-12)[0]

    expected = np.array([integral(2), integral(4)]) / integral(0)
    np.testing.assert_allclose(sv.stationary_moments(p), expected, rtol=1e-10, atol=0.)
    static = replace(p, beta=0., volvol=0.)
    np.testing.assert_allclose(sv.stationary_moments(static), [p.theta**2, p.theta**4])
    gamma = replace(p, kappa1=0., kappa2=2., theta=1., beta=0., volvol=1.)
    np.testing.assert_allclose(sv.stationary_moments(gamma), [12/16, 360/256])
    with pytest.raises(ValueError, match="gamma law"):
        sv.stationary_moments(replace(gamma, theta=0.2))
    with pytest.raises(ValueError, match="no unique"):
        sv.stationary_moments(replace(LINEAR, kappa1=0.))


@pytest.mark.parametrize("p", CASES)
def test_variance_moments_are_consistent(p: sv.OneFactorParams) -> None:
    mean, second = sv.stationary_moments(p)
    assert second > mean**2 > 0
