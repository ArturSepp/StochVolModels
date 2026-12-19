"""Transform dispatch, raw payoff, numerical checks and compatibility of SV pricing."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models import one_factor as factors
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers import one_factor_sv as sv
from stochvolmodels.pricers.heston_pricer import HestonPricer
from stochvolmodels.pricers.logsv_pricer import LogSVPricer
from stochvolmodels.utils import mgf_pricer as mgf

H = HestonParams(v0=0.04, theta=0.05, kappa=2., rho=-0.5, volvol=0.3)
L = LogSvParams(0.24, 0.22, 2., 4., -0.05, 0.10)
G = GaussianVolParams(-0.18, -0.20, 2., 0.1, 0.3)
E = ExpOUParams(0.2, np.log(0.22), 2., 0.65, -0.25)
C = sv.SVMethod.CHEBYSHEV
A = sv.SVMethod.AFFINE_EXPANSION
P = sv.SVMethod.PATH_EXPANSION
X = sv.SVMethod.EXACT_TRANSFORM
PLAN = sv.quadrature.FourierPlan(np.r_[0., 2.**np.arange(-1, 9)])
FIXED = sv.SVSettings(plan=PLAN)
PRICER = sv.OneFactorSVPricer()


def chain() -> OptionChain:
    """Use ragged maturities, two different discounts and both sides at one strike."""
    return OptionChain(
        ttms=np.array([0.08, 0.19]), forwards=np.array([100., 102.]),
        discfactors=np.array([0.99, 0.96]), ids=np.array(["short", "long"]),
        strikes_ttms=(np.array([99., 101.]), np.array([98., 102., 102., 106.])),
        optiontypes_ttms=(np.array(["P", "C"]), np.array(["P", "C", "P", "C"])),
    )


def test_method_registry() -> None:
    assert set(sv.SVMethod) == {C, X, A, P}
    assert set(sv._METHODS) == set(factors._FAMILIES)
    for family, methods in sv._METHODS.items():
        assert methods == ((C, X) if family is type(H) else (C, A, P) if family is type(L)
                           else (C,))
    assert sv.supported_methods(replace(L, kappa2=0.)) == (C, A, P)
    assert sv.resolve_transform(G).method is C
    with pytest.raises(TypeError, match="unsupported parameters"):
        sv.supported_methods(object())
    with pytest.raises(TypeError, match="cannot evaluate"):
        sv.resolve_transform(G)(H, [0.1], [-0.5])


@pytest.mark.parametrize("params,method", [(H, A), (H, P), (L, X), (E, X), (G, A), (G, P),
                                           (G, None), (H, "MC")])
def test_reject_before_kernel(monkeypatch, params, method) -> None:
    monkeypatch.setattr(sv, "_prices", lambda *args: pytest.fail("reached a pricing kernel"))
    with pytest.raises(ValueError, match="supported"):
        PRICER.price_chain(chain(), params, method=method)


def test_measure_product_and_settings_guards(monkeypatch) -> None:
    monkeypatch.setattr(sv, "_prices", lambda *args: pytest.fail("reached a pricing kernel"))
    with pytest.raises(TypeError, match="SVSettings"):
        PRICER.price_chain(chain(), H, settings={})
    with pytest.raises(ValueError, match="state grid"):
        PRICER.price_chain(chain(), H, method=X, settings=sv.SVSettings(grid=sv.ChebyshevGrid()))
    for kwargs in ({"variable_type": None}, {"is_spot_measure": False}):
        with pytest.raises(ValueError, match="money-market"):
            PRICER.price_chain(chain(), H, **kwargs)
    bad = chain()
    bad.optiontypes_ttms = (bad.optiontypes_ttms[0], np.array(["P", "C", "IP", "C"]))
    with pytest.raises(ValueError, match="IP"):
        PRICER.price_chain(bad, H)


@pytest.mark.parametrize("kwargs", [
    dict(u=[1]), dict(du_weights=[1]), dict(u=[0], du_weights=[1], plan=PLAN),
    dict(u=[], du_weights=[]), dict(u=[1], du_weights=[1, 1]),
    dict(u=[0, 0], du_weights=[1, 1]), dict(u=[-1], du_weights=[1]),
    dict(u=[np.inf], du_weights=[1]), dict(u=[1], du_weights=[np.nan]),
    dict(u=[1], du_weights=[0]), dict(u=[1], du_weights=[-1]),
    dict(u=[[1]], du_weights=[[1]]), dict(grid="other"), dict(plan=object()),
    dict(spatial_tol=0), dict(spatial_tol=np.inf),
])
def test_reject_ambiguous_or_invalid_settings(kwargs) -> None:
    with pytest.raises((ValueError, TypeError)):
        sv.SVSettings(**kwargs)


@pytest.mark.parametrize("adapter,p", [(HestonPricer(), H), (LogSVPricer(), L)])
@pytest.mark.parametrize("method", [None, C])
def test_legacy_keyword_guards(adapter, p, method) -> None:
    with pytest.raises(TypeError, match="OneFactorSVPricer"):
        adapter.price_chain(None, p, method=method)
    with pytest.raises(TypeError, match="OneFactorSVPricer"):
        adapter.calibrate_model_params_to_chain(None, p, method=method)


@pytest.mark.parametrize("params,method", [(H, C), (H, X), (L, A), (L, P)])
def test_selected_method_only_and_forwarding(monkeypatch, params, method) -> None:
    """Force every other method to fail and compare against the actual chain entry."""
    def unexpected(*args, **kwargs):
        pytest.fail("unselected transform was called")

    for tag, attr in [(C, "chebyshev_transform"), (X, "HestonModel"), (A, "_expansion_logs"),
                      (P, "_path_expansion_logs")]:
        if tag is not method:
            monkeypatch.setattr(sv, attr, unexpected)
    c = chain()
    options = dict(method=method, settings=FIXED)
    prices, vols = PRICER.compute_chain_prices_with_vols(c, params, **options)
    only = PRICER.compute_model_ivols_for_chain(c, params, **options)
    np.testing.assert_allclose(only[1], vols[1], rtol=0, atol=1e-10)
    f, t, d = c.forwards[1], c.ttms[1], c.discfactors[1]
    px, iv = PRICER.price_slice(params, t, f, c.strikes_ttms[1], c.optiontypes_ttms[1],
                                d, **options)
    single, v = PRICER.price_vanilla(params, t, f, 106., "C", d, **options)
    assert np.isfinite(vols[1]).all()
    np.testing.assert_allclose(px, prices[1], atol=f*1e-12, rtol=0)
    np.testing.assert_allclose(iv, vols[1], atol=1e-10, rtol=0)
    assert abs(single-prices[1][-1]) <= f*1e-12
    assert abs(v-vols[1][-1]) <= 1e-10


def test_plot_forwards_pricing_options(monkeypatch) -> None:
    from stochvolmodels.pricers import model_pricer
    calls = []

    def trace(option_chain, params, **kwargs):
        calls.append(kwargs)
        return [np.full_like(k, 0.2) for k in option_chain.strikes_ttms]

    monkeypatch.setattr(PRICER, "compute_model_ivols_for_chain", trace)
    monkeypatch.setattr(model_pricer.plot, "model_vols_ts", lambda **kwargs: None)
    # A plot needs a single ordinate per strike. Keep paired quotes for parity tests.
    smile = chain()
    smile.strikes_ttms[1][1] = 101.
    PRICER.plot_model_ivols(smile, H, ax=object(), method=X, settings=FIXED)
    assert calls == [dict(method=X, settings=FIXED)]


def test_exact_dispatch_once_and_reuse_with_new_state(monkeypatch) -> None:
    original = sv.HestonModel.log_mgf_grid
    calls = []

    def track(self, **kwargs):
        calls.append(kwargs["ttm"])
        return original(self, **kwargs)

    monkeypatch.setattr(sv.HestonModel, "log_mgf_grid", track)
    z = np.array([-.5, -.5+2j])
    fn = sv.resolve_transform(H, method=X)
    q = replace(H, v0=.09)
    a, b = fn(H, [.1, .2], z), fn(q, [.1, .2], z)
    assert calls == [.1, .2, .1, .2]
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(b[1], np.exp(original(sv.HestonModel(q), ttm=.2, phi_grid=z)))


def test_raw_capped_payoff_and_zero_terms() -> None:
    z = -.5 + 1j*PLAN.nodes
    log = .5*.04*.25*z*(1+z)
    k = np.array([89., 100., 109., 109.])
    types = np.array(["P", "C", "P", "C"])
    f, d = 102., .96
    args = (z, PLAN.weights, f, k, types, d)
    raw = np.exp(log)
    expected = mgf._vanilla_slice_with_weights(log, *args, True)
    actual = mgf._vanilla_slice_with_raw_weights(raw, *args)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12*d*f)
    raw[::5] = 0.
    value = mgf._vanilla_slice_with_raw_weights(raw, *args)
    kernel = raw*PLAN.weights/(PLAN.nodes**2+.25)
    cap = d*np.sqrt(k*f)/np.pi*(np.exp(1j*np.outer(np.log(k/f), PLAN.nodes)) @ kernel).real
    np.testing.assert_allclose(value, d*np.where(types == "C", f, k)-cap, rtol=0, atol=1e-12*d*f)
    raw[1] = np.nan
    with pytest.raises(FloatingPointError, match="nonfinite"):
        mgf._vanilla_slice_with_raw_weights(raw, *args)


def test_frozen_weights_and_explicit_grid(monkeypatch) -> None:
    u, w = PLAN.nodes.copy(), PLAN.weights.copy()
    fixed = sv.SVSettings(u=u, du_weights=w)
    u[:] = 0
    w[:] = 99.
    assert not fixed.u.flags.writeable and not fixed.du_weights.flags.writeable
    calls = []
    original = sv.chebyshev_transform

    def count(*args, grid):
        calls.append(grid)
        return original(*args, grid=grid)

    monkeypatch.setattr(sv, "chebyshev_transform", count)
    first = PRICER.price_chain(chain(), H, method=C, settings=FIXED)
    other = PRICER.price_chain(chain(), H, method=C, settings=fixed)
    assert calls == [sv.ChebyshevGrid()]*2
    np.testing.assert_array_equal(np.concatenate(first), np.concatenate(other))


def test_refinement_and_zero_expiry(monkeypatch) -> None:
    calls = []
    original = sv._prices

    def observe(transform, *args):
        calls.append(transform.settings.grid)
        return original(transform, *args)

    monkeypatch.setattr(sv, "_prices", observe)
    value, iv = PRICER.price_vanilla(H, 0., 100., 95., "C", .99, method=X)
    assert value == .99*5 and np.isnan(iv) and not calls
    c = chain()
    c.ttms[0] = 0.
    result = PRICER.price_chain(c, H)
    np.testing.assert_array_equal(result[0], [0., 0.])
    width = factors.factor_width(H)
    assert calls == [sv.ChebyshevGrid(80, width), sv.ChebyshevGrid(120, 1.2*width)]
    calls.clear()
    PRICER.price_chain(chain(), H, method=X)
    PRICER.price_chain(chain(), replace(H, volvol=0.))
    assert calls == [None, None]
    zero = PRICER.price_chain(chain(), replace(G, sigma0=0., theta=0., volvol=0.))
    np.testing.assert_array_equal(zero[1], [0., 0., 0., 0.])


def test_spatial_failure_has_context() -> None:
    with pytest.raises(FloatingPointError, match="state grid price change.*expiry=.*grid="):
        PRICER.price_chain(chain(), E, settings=sv.SVSettings(grid=sv.ChebyshevGrid(24, .1)))


@pytest.mark.parametrize("value", [np.inf, np.nan, 1.001, -2j])
def test_reject_invalid_transform_node(value, monkeypatch) -> None:
    def fail(*args, **kwargs):
        return np.array([[1., value]])

    monkeypatch.setattr(sv, "chebyshev_transform", fail)
    with pytest.raises(FloatingPointError, match="HestonParams/CHEBYSHEV.*expiry=0.1, u=2"):
        sv.resolve_transform(H)(H, [.1], [-.5, -.5+2j])


@pytest.mark.parametrize("end,success", [(.04, True), (.1, False)])
def test_incomplete_expansion_ode(monkeypatch, end, success) -> None:
    sol = SimpleNamespace(t=[end], y=np.zeros((5, 1)), success=success, message="test")
    monkeypatch.setattr(sv, "solve_ivp", lambda *args, **kwargs: sol)
    with pytest.raises(FloatingPointError, match="incomplete coefficient ODE.*expiry=0.1, u=80"):
        sv.resolve_transform(L, method=A)(L, [.1], [-.5+80j])


def test_expansion_log_guard_precedes_exponential(monkeypatch) -> None:
    y = np.zeros((5, 1))
    y[0] = 1e6
    sol = SimpleNamespace(t=[.1], y=y, success=True)
    monkeypatch.setattr(sv, "solve_ivp", lambda *args, **kwargs: sol)
    with pytest.raises(FloatingPointError, match="invalid log modulus.*u=80"):
        sv.resolve_transform(L, method=A)(L, [.1], [-.5+80j])


@pytest.mark.parametrize("values,reason", [
    ([10., 5., 5., 1.], "open Black bounds"),
    ([13., 5., 6., 1.], "put-call parity"),
    ([13., 5., 5., 6.], "monotonicity"),
    ([12., 8., 8., 1.], "convexity"),
])
def test_quote_rejections(values, reason) -> None:
    with pytest.raises(FloatingPointError, match=reason+".*quote="):
        sv._validate_premiums("test", .2, 100., 1., np.array([90., 100., 100., 110.]),
                              np.array(["C", "P", "C", "C"]), np.asarray(values))


def test_standalone_width_policy_and_overrides() -> None:
    wide = replace(E, volvol=4.)
    distant = replace(wide, m=np.log(wide.sigma0) - 7.)
    three = ThreeHalvesParams(.04, 1.5, 10., 2.5, .6)
    assert sv._adaptive_grid(wide, None).width == 6.
    assert sv._adaptive_grid(distant, None).width == 9.
    assert sv._adaptive_grid(three, None).width == 8.
    for p in (H, L, replace(L, kappa2=0.), GarchDiffusionParams(.04, .05, 2., 1., -.4)):
        assert sv._adaptive_grid(p, None).width == factors.factor_width(p)
    for p in (wide, distant, three):
        grid = sv.ChebyshevGrid(76, 5.5)
        assert sv._adaptive_grid(p, grid) is grid


def test_unsupported_transform_shapes_and_controls() -> None:
    fn = sv.resolve_transform(H)
    for t, z in [([-.1], [-.5]), ([.1], [1]), ([], [-.5]), ([.1], [np.nan])]:
        with pytest.raises(ValueError):
            fn(H, t, z)
    with pytest.raises(ValueError, match="spatial tolerance"):
        sv.resolve_transform(H, method=X, settings=sv.SVSettings(spatial_tol=1e-4))


@pytest.mark.parametrize("method,rtol", [(A, 1e-13), (P, 1e-9)])
def test_noiseless_quadratic_expansion_matches_integrated_variance(method, rtol) -> None:
    p = replace(L, sigma0=.4, theta=.1, kappa2=5., volvol=0., beta=0.)
    t = np.array([0., .1, .5])
    phi = np.array([-.5, -.5+3j])
    expected = sv.resolve_transform(p, method=C)(p, t, phi)
    actual = sv.resolve_transform(p, method=method)(p, t, phi)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-15)


@pytest.mark.parametrize("method,attr", [(A, "_expansion_logs"), (P, "_path_expansion_logs")])
def test_failed_batch_identifies_actual_expiry(monkeypatch, method, attr) -> None:
    def late_error(p, t, z):
        raise FloatingPointError(f"incomplete coefficient ODE at expiry={t[-1]}, u={z[0].imag}")

    monkeypatch.setattr(sv, attr, late_error)
    with pytest.raises(FloatingPointError, match=f"{method.name}.*expiry=0.19, u=") as error:
        PRICER.price_chain(chain(), L, method=method)
    assert "QuadratureDiagnostics" not in str(error.value)
