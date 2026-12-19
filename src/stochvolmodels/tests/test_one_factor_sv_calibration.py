"""Calibration contract, admissibility boundaries and recovery on public synthetic data."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.fitters.diagnostics import diagnose_fit
from stochvolmodels.pricers import _sv_calibration as sc
from stochvolmodels.pricers import one_factor_sv as sv
from stochvolmodels.pricers._sv_parameters import ParameterMap
from stochvolmodels.pricers.model_pricer import CalibrationError
from stochvolmodels.utils._fourier_quadrature import FourierPlan


PRICER = sv.OneFactorSVPricer()
EXACT = sv.SVMethod.EXACT_TRANSFORM
EXPANSION = sv.SVMethod.AFFINE_EXPANSION
FINITE = sv.SVMomentPolicy.FINITE_VARIANCE_SECOND_MOMENT
HESTON = HestonParams(v0=.04, theta=.05, kappa=2., rho=-.35, volvol=.5)
LINEAR = LogSvParams(sigma0=.2, theta=.22, kappa1=2., kappa2=0., beta=-.25, volvol=.4)
QUAD = replace(LINEAR, kappa2=3.)
GARCH = GarchDiffusionParams(v0=.04, theta=.05, kappa=2., rho=-.4, volvol=.6)
OU = ExpOUParams(sigma0=.2, m=np.log(.22), kappa=2., rho=-.4, volvol=.4)
GAUSS = GaussianVolParams(sigma0=.2, theta=.22, kappa=2., rho=-.4, volvol=.09)
THREE = ThreeHalvesParams(v0=.04, a=2., c=40., rho=-.4, volvol=3.)
PLAN = FourierPlan(np.r_[0., 2. ** np.arange(-1, 10)])
BASE = sv.SVFitSpec(bounds={"v0": (.01, .1)}, min_abs_delta=.05)
NOISE = sv.SVFitSpec(bounds={"beta": (-3., 1.), "volvol": (.2, 5.)}, moment_policy=FINITE)


def _chain():
    return OptionChain(
        ttms=np.array([.15, .6]), forwards=np.array([100., 102.]), discfactors=np.array([.98, .95]),
        ids=np.array(["a", "b"]), strikes_ttms=[np.arange(92., 112., 4.), np.arange(84., 124., 8.)],
        optiontypes_ttms=[np.array(list("PPCCC")) for _ in range(2)],
        mid_ivs=[np.full(5, .2), np.full(5, .21)],
    )


def _market(p=HESTON, method=EXACT, settings=None):
    c = _chain()
    prices = PRICER.price_chain(c, p, method=method, settings=settings)
    c.mid_ivs = list(c.compute_model_ivols_from_chain_data(prices))
    return c


@pytest.mark.parametrize("p,width", [
    (HESTON, 1.25), (GAUSS, .65), (OU, 2.), (LINEAR, 3.),
    (QUAD, 3.), (GARCH, 4.), (THREE, 5.),
])
def test_recover_smile(p, width):
    """Perturb all four coordinates. Value targets on a finer independent state grid."""
    degree = 52 if p is OU or p is GAUSS else 36
    search = sv.SVSettings(plan=PLAN, grid=sv.ChebyshevGrid(degree, width))
    fine = replace(search, grid=sv.ChebyshevGrid(degree+24, 1.2 * width))
    c = _market(p, sv.SVMethod.CHEBYSHEV, fine)
    if isinstance(p, LogSvParams):
        bounds = dict(sigma0=(.1, .3), theta=(.1, .35), beta=(-1., .2), volvol=(.2, 1.))
    else:
        bounds = dict(v0=(.02, .08), theta=(.02, .09)) if p is HESTON else dict(
            initial_vol=(.1, .3), target_vol=(.1, .35),
        )
        bounds.update(rho=(-.9, .8), volvol=(p.volvol/2, 2*p.volvol))
    spec = sv.SVFitSpec(bounds=bounds, moment_policy=FINITE, min_abs_delta=.05,
                        validation_settings=(fine,), max_nfev=35, diff_step=1e-5)
    mapper = ParameterMap(p, spec)
    start = mapper.decode(mapper.x0 * [1.02, .98, .96, 1.03])
    fit = PRICER.fit_chain(c, start, spec=spec, settings=search)
    assert fit.nfev > 1 and fit.final_settings is fine and fit.method is sv.SVMethod.CHEBYSHEV
    assert fit.fixed_fields == mapper.fixed
    assert fit.numerical_checks["grid_0_gap_pp"] < .005
    residual = np.concatenate(fit.ivols) - np.concatenate(fit.selected_chain.mid_ivs)
    assert np.max(np.abs(residual))*100 < .005
    assert fit.objective == pytest.approx(1e4*np.dot(np.concatenate(fit.weights), residual**2))
    assert fit.numerical_checks["variance_second"] > 0
    if p is HESTON:
        assert fit.numerical_checks["feller_slack"] < 0
    replay = PRICER.price_chain(fit.selected_chain, fit.params, settings=fit.final_settings)
    np.testing.assert_array_equal(np.concatenate(replay), np.concatenate(fit.prices))
    print(type(p).__name__, "recovery_pp", np.max(np.abs(residual))*100, "nfev", fit.nfev)


def test_frozen_adaptive_nodes_and_parameter_wrapper(monkeypatch):
    c = _market()
    start = replace(HESTON, v0=.037)
    calls = []
    transform = sv._Resolved.__call__
    original = sc.least_squares
    solving = False

    def observe(self, p, t, phi):
        if solving:
            calls.append((id(phi), p.v0, len(t)))
        return transform(self, p, t, phi)

    def run(*args, **kwargs):
        nonlocal solving
        solving = True
        try:
            return original(*args, **kwargs)
        finally:
            solving = False

    monkeypatch.setattr(sv._Resolved, "__call__", observe)
    monkeypatch.setattr(sc, "least_squares", run)
    fit = PRICER.fit_chain(c, start, spec=BASE, method=EXACT)
    assert len({x[0] for x in calls}) == 1 and len({x[1] for x in calls}) > 1
    assert all(n == 2 for _, _, n in calls)
    assert fit.search_settings.plan is not None
    assert {"resolution_error", "tail_estimate"} <= fit.numerical_checks.keys()
    assert PRICER.calibrate_model_params_to_chain(c, start, spec=BASE, method=EXACT) == fit.params
    original_mid = c.mid_ivs[0][0]
    start.theta = .12
    c.mid_ivs[0][0] = .8
    assert fit.selected_chain.mid_ivs[0][0] == original_mid
    assert fit.params.theta == HESTON.theta
    assert json.loads(json.dumps(fit.to_dict(), allow_nan=False))["weight_label"] == "vega"


def test_default_final_refinement():
    fit = PRICER.fit_chain(_market(), HESTON, spec=BASE)
    assert fit.final_settings.grid.degree > fit.search_settings.grid.degree
    assert fit.final_settings.grid.width > fit.search_settings.grid.width
    assert fit.numerical_checks["price_change"] <= fit.final_settings.spatial_tol
    assert fit.params.v0 == pytest.approx(.04, abs=1e-6)


@pytest.mark.parametrize("loss", list(sv.SVLoss))
@pytest.mark.parametrize("vega", [False, True])
def test_realised_weights_and_reporting(loss, vega):
    c = _market()
    c.mid_ivs[0][1] *= 1.01
    c.mid_ivs[1][-1] = np.nan
    fit = PRICER.fit_chain(c, HESTON, spec=replace(BASE, loss=loss, is_vega_weighted=vega),
                           method=EXACT)
    assert (1, 4, "invalid midpoint") in fit.rejected
    assert fit.weight_label == ("vega" if vega else "uniform")
    for row in fit.weights:
        assert sum(row) == pytest.approx(.5)
        assert (np.ptp(row) > 0) == vega
    report = diagnose_fit(fit.selected_chain, model_prices=fit.prices, model_ivols=fit.ivols,
                          price_unit="USD", spread_floor=.01, weights=fit.weights,
                          weight_label=fit.weight_label)
    summary = report.table("summary").iloc[0]
    metric = "iv_weighted_relative_rmse" if loss is sv.SVLoss.RELATIVE_IV else "iv_weighted_rmse"
    assert (100*summary[metric])**2 == pytest.approx(fit.objective)
    assert summary.iv_coverage_status == "not_checked"
    assert summary.n_iv_coverage == 0 and summary.iv_weighted_inside_bid_ask_fraction is None
    json.dumps(report.to_dict(), allow_nan=False)


def test_iv_coverage_has_own_denominator_and_inclusive_edges():
    c = _chain()
    c.bid_ivs = [row - .01 for row in c.mid_ivs]
    c.ask_ivs = [row + .01 for row in c.mid_ivs]
    c.ask_ivs[0][-1] = np.nan
    values = [np.array([c.bid_ivs[0][0], c.ask_ivs[0][1], .4, .4, .2]), np.full(5, .21)]
    report = diagnose_fit(c, model_ivols=values, price_unit="USD", spread_floor=.01,
                          weights=[np.arange(1., 6.), np.zeros(5)], weight_label="test")
    summary = report.table("summary").iloc[0]
    assert summary.n_iv == 10 and summary.n_iv_coverage == 9 and summary.n_iv_inside_bid_ask == 7
    assert summary.iv_weighted_inside_bid_ask_fraction == pytest.approx(.3)
    assert summary.iv_weighted_relative_rmse == pytest.approx(np.sqrt((3*.05**2+7)/15))
    assert report.table("expiries").iloc[1].iv_coverage_status == "not_checked"
    assert summary.price_inside_bid_ask_fraction is None
    table = json.loads(json.dumps(report.to_dict(), allow_nan=False))["tables"]["expiries"]
    assert table["data"][1][table["columns"].index("iv_weighted_inside_bid_ask_fraction")] is None


def test_exact_delta_exclusions_and_empty_expiry(monkeypatch):
    c = _chain()
    boundary = np.array([-.05, .05, -.051, np.nextafter(.05, 1.), np.nan])
    monkeypatch.setattr(OptionChain, "get_chain_deltas", lambda self: [boundary]*len(self.ttms))
    data = sc.select(c, BASE)
    assert [ix.tolist() for ix in data.indices] == [[2, 3], [2, 3]]
    assert len(data.rejected) == 6
    with pytest.raises(ValueError, match="empty expiry"):
        sc.select(c, replace(BASE, min_abs_delta=.06))
    c.ttms[0] = 0.
    assert sc.select(c, BASE).expiries.tolist() == [1]
    monkeypatch.setattr(OptionChain, "get_chain_vegas", lambda self, **kw: [np.zeros(2)])
    with pytest.raises(ValueError, match="weights"):
        sc.select(c, BASE)
    c.mid_ivs[1][:] = 0
    with pytest.raises(ValueError, match="positive finite mids"):
        sc.select(c, BASE)


def test_arc_roundtrip_zero_room_and_partial_box():
    for b, e in [(0., .2), (-.5, .2), (-.2, .5), (-.3, .6)]:
        p = replace(LINEAR, beta=b, volvol=e)
        mapper = ParameterMap(p, NOISE)
        if b == 0:
            assert mapper.x0[0] == 0
        decoded = mapper.decode(mapper.x0)
        assert (decoded.beta, decoded.volvol) == pytest.approx((b, e))
    spec = replace(NOISE, bounds={"beta": (-.5, -.1), "volvol": (.2, .6)})
    mapper = ParameterMap(LINEAR, spec)
    for eta in np.linspace(*mapper.bounds[:, 1], 7):
        for q in (0., .5, 1.):
            trial = mapper.decode(np.array([q, eta]))
            mapper.check(trial)
            assert np.hypot(trial.beta, trial.volvol) == pytest.approx(eta)
    with pytest.raises(ValueError, match="empty feasible"):
        ParameterMap(LINEAR, replace(NOISE, bounds={"beta": (-3., -2.), "volvol": (.2, 1.)}))


@pytest.mark.parametrize("p", [GARCH, LINEAR])
def test_moment_threshold_and_fixed_noise(p):
    cap = np.sqrt(2*p.kappa*(1-1e-4)) if p is GARCH else np.sqrt(
        2*p.kappa1*(1-1e-4)/3-p.beta**2
    )
    spec = replace(NOISE, bounds={"volvol": (.1, 5.)})
    edge = replace(p, volvol=cap)
    mapper = ParameterMap(edge, spec)
    assert mapper.active(edge)["moment"] == "upper"
    assert mapper.check(edge)["moment_usage"] == pytest.approx(.9999)
    high = replace(edge, volvol=cap+1e-6)
    with pytest.raises(ValueError, match="outside"):
        ParameterMap(high, spec)
    other = "rho" if p is GARCH else "beta"
    with pytest.raises(ValueError):
        ParameterMap(high, replace(spec, bounds={other: (-1., 0.)}))
    ParameterMap(high, replace(spec, moment_policy=sv.SVMomentPolicy.NONE))


def test_martingales_and_aliases():
    for p in (OU, GARCH):
        spec = sv.SVFitSpec(bounds={"rho": (-1.5, 1.)})
        assert ParameterMap(p, spec).box["rho"] == (-1., 0.)
        ParameterMap(replace(p, volvol=0., rho=.5), spec)
        with pytest.raises(ValueError, match="rho"):
            ParameterMap(replace(p, rho=.01), spec)
    edge = replace(THREE, c=.5, rho=1., volvol=1.)
    ParameterMap(edge, BASE)
    with pytest.raises(ValueError, match="volvol"):
        ParameterMap(replace(edge, c=.49), BASE)
    ParameterMap(replace(HESTON, v0=0.), replace(BASE, bounds={"v0": (0., .1)}))
    assert ParameterMap(QUAD, NOISE).box["beta"][1] == 1.
    short = replace(QUAD, kappa2=.5, beta=.5, volvol=2.)
    assert ParameterMap(short, NOISE).box["beta"][1] == .5
    with pytest.raises(ValueError, match="beta"):
        ParameterMap(replace(short, beta=.51), NOISE)
    free = replace(NOISE, moment_policy=sv.SVMomentPolicy.NONE)
    assert ParameterMap(LINEAR, free).box["beta"][1] == 0
    with pytest.raises(ValueError, match="duplicate"):
        ParameterMap(OU, replace(BASE, bounds={"m": (-4., 0.), "target_vol": (.1, .3)}))
    with pytest.raises(ValueError, match="unsupported"):
        ParameterMap(HESTON, NOISE)
    with pytest.raises(ValueError, match="outside"):
        ParameterMap(HESTON, replace(BASE, bounds={"v0": (.05, .08)}))


def test_trial_penalty_is_local_and_final_vector_rechecked(monkeypatch):
    c = _market()

    def solver(fun, start, **kw):
        np.testing.assert_array_equal(fun(np.array([np.nan])), np.full(10, 1000.))
        assert max(abs(fun(start))) < 1e-8
        return SimpleNamespace(success=True, x=start, status=1, nfev=2, message="test")

    monkeypatch.setattr(sc, "least_squares", solver)
    fit = PRICER.fit_chain(c, HESTON, spec=BASE, method=EXACT)
    assert fit.invalid_trials == 1 and len(fit.invalid_reasons) == 1
    for success, x in [(False, [.04]), (True, [np.nan]), (True, [.04, .04]), (True, [.15])]:
        monkeypatch.setattr(sc, "least_squares", lambda *a, **kw: SimpleNamespace(
            success=success, x=x, message="bad solver result",
        ))
        with pytest.raises(CalibrationError):
            PRICER.fit_chain(c, HESTON, spec=BASE, method=EXACT)


def test_numerical_penalty_and_programming_errors(monkeypatch):
    c = _market()

    def broken(*args):
        raise FloatingPointError("trial failed")

    def solver(fun, start, **kw):
        np.testing.assert_array_equal(fun(start), np.full(10, 1000.))
        return SimpleNamespace(success=True, x=start, message="invalid final")

    monkeypatch.setattr(sc, "least_squares", solver)
    monkeypatch.setattr(sc, "_contract_raw", broken)
    with pytest.raises(CalibrationError, match="trial failed"):
        PRICER.fit_chain(c, HESTON, spec=BASE, method=EXACT)

    def bug(*args):
        raise TypeError("bug")

    monkeypatch.setattr(sc, "_contract_raw", bug)
    with pytest.raises(TypeError, match="bug"):
        PRICER.fit_chain(c, HESTON, spec=BASE, method=EXACT)


def test_bad_grid_and_incompatible_requests():
    c = _market()
    bad = sv.SVSettings(u=np.array([0., 1.]), du_weights=np.ones(2))
    with pytest.raises(CalibrationError):
        PRICER.fit_chain(c, HESTON, method=EXACT, spec=replace(BASE, validation_settings=(bad,)))
    with pytest.raises(ValueError, match="AFFINE_EXPANSION"):
        PRICER.fit_chain(c, HESTON, spec=replace(BASE, expansion_gap_tol_pp=.01))
    with pytest.raises(ValueError, match="state grid"):
        grid = sv.SVSettings(plan=PLAN, grid=sv.ChebyshevGrid())
        PRICER.fit_chain(c, HESTON, spec=replace(BASE, validation_settings=(grid,)), method=EXACT)
    with pytest.raises(ValueError, match="LOG_RETURN"):
        PRICER.fit_chain(c, HESTON, spec=BASE, is_spot_measure=False)


@pytest.mark.parametrize("expansion", [EXPANSION, sv.SVMethod.PATH_EXPANSION])
@pytest.mark.parametrize("unavailable", [False, True])
def test_expansion_checked_once_and_never_substituted(monkeypatch, unavailable, expansion):
    cfg = sv.SVSettings(plan=PLAN)
    c = _market(QUAD, expansion, cfg)
    spec = sv.SVFitSpec(bounds={"sigma0": (.1, .3)})
    original = sc._final
    methods = []

    def record(fn, *args, **kw):
        methods.append(fn.method)
        if unavailable and fn.method is sv.SVMethod.CHEBYSHEV:
            raise FloatingPointError("benchmark failure")
        return original(fn, *args, **kw)

    monkeypatch.setattr(sc, "_final", record)
    fit = PRICER.fit_chain(c, QUAD, spec=spec, method=expansion, settings=cfg)
    assert methods == [expansion, sv.SVMethod.CHEBYSHEV]
    assert fit.method is expansion and fit.objective < 1e-14
    if unavailable:
        assert fit.expansion_status == "unavailable" and fit.expansion_gap_pp is None
        assert "benchmark failure" in fit.benchmark_failure
    else:
        assert fit.expansion_status == "checked" and fit.expansion_gap_pp > 0
        assert fit.benchmark_settings.fixed and fit.worst_expiry in c.ttms
        assert fit.worst_strike in np.concatenate(c.strikes_ttms)
    with pytest.raises(CalibrationError, match="unavailable" if unavailable else "expansion gap"):
        PRICER.fit_chain(c, QUAD, spec=replace(spec, expansion_gap_tol_pp=0.),
                         method=expansion, settings=cfg)
    assert methods == [expansion, sv.SVMethod.CHEBYSHEV]*2


@pytest.mark.parametrize("bad", [
    {"min_abs_delta": 1.}, {"min_abs_delta": np.nan}, {"is_vega_weighted": 1},
    {"loss": "relative_iv"}, {"moment_policy": "none"}, {"moment_margin": 0.},
    {"max_nfev": 0}, {"bounds": {}}, {"expansion_gap_tol_pp": -1.},
    {"validation_settings": (sv.SVSettings(),)},
])
def test_bad_fit_spec_rejected(bad):
    with pytest.raises((ValueError, TypeError)):
        replace(BASE, **bad)


def test_final_state_comparison_must_pass():
    c = _market()
    bad = sv.SVSettings(plan=PLAN, grid=sv.ChebyshevGrid(12, 1.25))
    with pytest.raises(CalibrationError):
        PRICER.fit_chain(c, HESTON, method=sv.SVMethod.CHEBYSHEV, settings=bad,
                         spec=replace(BASE, iv_tol_pp=1e-12))


def test_linear_round_trip_with_fixed_loading():
    for key in ("beta", "volvol"):
        spec = replace(NOISE, bounds={key: NOISE.bounds[key]})
        mapper = ParameterMap(LINEAR, spec)
        for x in mapper.bounds:
            trial = mapper.decode(x)
            mapper.check(trial)
            if key == "beta":
                assert trial.volvol == LINEAR.volvol
            else:
                assert trial.beta == LINEAR.beta


def test_signed_levels_and_direct_three_halves_inequality():
    signed = replace(GAUSS, sigma0=-.2, theta=-.22)
    spec = sv.SVFitSpec(bounds={"initial_vol": (-.3, -.1), "target_vol": (-.3, -.1)})
    model = ParameterMap(signed, spec)
    assert model.decode(model.x0) == signed
    edge = replace(THREE, c=.5, rho=1., volvol=1.)
    direct = ParameterMap(edge, replace(BASE, bounds={"c": (.1, 1.)}))
    with pytest.raises(sc.Inadmissible, match="volvol"):
        direct.decode(np.array([.49]))


def test_search_policy_keeps_nodes_and_records_solved_domain(monkeypatch):
    """Recompute state width only, preserving the requested solver scaling."""
    seen = []
    solver = sc.least_squares

    def observe(fun, x0, **kwargs):
        assert kwargs["x_scale"] == "jac"
        return solver(fun, x0, **kwargs)

    def trial_width(p):
        seen.append(p.v0)
        return 1.2 + p.v0

    monkeypatch.setattr(sc, "least_squares", observe)
    spec = replace(BASE, x_scale="jac", search_width=trial_width)
    cfg = sv.SVSettings(plan=PLAN, grid=sv.ChebyshevGrid(40))
    fit = PRICER.fit_chain(_market(), replace(HESTON, v0=.038), spec=spec, settings=cfg)
    assert len(set(seen)) > 1
    assert fit.search_settings.plan is PLAN
    assert fit.search_settings.grid.width == 1.2 + fit.params.v0
    assert fit.params.v0 == pytest.approx(.04, abs=1e-6)


def test_search_controls_reject_ambiguous_requests():
    for scale in (0., -1., True, np.nan, "auto"):
        with pytest.raises(ValueError, match="x_scale"):
            replace(BASE, x_scale=scale)
    with pytest.raises(TypeError, match="search_width"):
        replace(BASE, search_width=.5)
    spec = replace(BASE, search_width=lambda p: 1.)
    cfg = sv.SVSettings(plan=PLAN, grid=sv.ChebyshevGrid(40, 1.2))
    for settings in (None, cfg):
        with pytest.raises(ValueError, match="search_width"):
            PRICER.fit_chain(_chain(), HESTON, spec=spec, settings=settings)
