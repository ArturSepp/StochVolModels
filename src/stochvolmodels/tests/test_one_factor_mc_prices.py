"""Conditional and direct one-factor pricing, paired uncertainty and Black-IV replay."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.models.one_factor import OneFactorPathModel
from stochvolmodels.pricers import _one_factor_mc as mc
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVMethod
from stochvolmodels.tests._one_factor_mc_cases import REFERENCE_CASES, SEED
from stochvolmodels.utils.config import VariableType
from stochvolmodels.utils.mc_payoffs import _conditional_amounts, compute_conditional_mc_payoff

PRICER = OneFactorSVPricer()
H, G = (c.params for c in REFERENCE_CASES[:2])


def _chain():
    """Keep duplicate maturities, nonconstant forwards and unsorted strikes."""
    return SimpleNamespace(
        ttms=np.array([.25, .1, .25, 0.]), forwards=np.array([101., 102., 98., 100.]),
        discfactors=np.array([.95, .99, .91, 1.]),
        strikes_ttms=[np.array([101., 100., 101.]), np.array([100.]), np.array([98., 98.]),
                      np.array([95., 105.])],
        optiontypes_ttms=[np.array(["P", "C", "C"]), np.array(["P"]), np.array(["C", "P"]),
                          np.array(["C", "P"])],
    )


def _black(log_h, b, k, call, capped):
    """Use SciPy's log normal CDF independently of the compiled kernel."""
    sd = np.sqrt(b)
    d = (log_h-np.log(k))/sd + sd/2
    cap = np.exp(log_h+log_ndtr(-d))+k*ndtr(d-sd)
    return ((1. if capped else np.exp(log_h)) if call else k) - cap


def test_cap_and_control():
    """The forward correction has coefficient one on calls and zero on puts."""
    h = np.array([-1., -.1, 0., .4, .8])
    b = np.array([.2, .03, .01, .4, .01])
    k = 1.12
    out = {}
    for call in (False, True):
        for cap in (False, True):
            a = _conditional_amounts(h, b, k, call, cap)
            np.testing.assert_allclose(a, _black(h, b, k, call, cap), atol=1e-14, rtol=0)
            out[call, cap] = a
    np.testing.assert_allclose(out[True, True]-out[False, True], 1-k, atol=1e-14)
    np.testing.assert_allclose(out[True, False]-out[True, True], np.expm1(h), atol=1e-14)
    np.testing.assert_array_equal(out[False, True], out[False, False])
    assert min(out[True, True]) < 0


def test_log_tail_and_atom():
    """Neither the log-CDF product nor the atom at zero variance may overflow."""
    h = np.array([1000., 800., 1200., -1000.])
    b = np.array([2000., 1., 2390., 10.])
    for call in (False, True):
        actual = _conditional_amounts(h, b, 1.2, call, True)
        np.testing.assert_allclose(actual, _black(h, b, 1.2, call, True), atol=2e-13, rtol=0)
        actual = _conditional_amounts(h, b*0, 1.2, call, True)
        np.testing.assert_allclose(actual, (1. if call else 1.2)-np.array([1.2, 1.2, 1.2, 0.]))
    with pytest.raises(FloatingPointError):
        _conditional_amounts(h, b, 1.2, True, False)
    for bad in (-1., np.inf, np.nan):
        with pytest.raises(ValueError):
            _conditional_amounts(h, np.full(4, bad), 1., True, True)
    with pytest.raises(ValueError):
        _conditional_amounts(h, b[:-1], 1., False, True)


def test_group_arithmetic():
    """The SE belongs to the extrapolated per-pair cash flows."""
    x = np.array([.6, 1.1, 2., 1.4, 1., .9])
    y = np.array([1., 1.3, 1.7, 1.1, .9, 1.1])
    ids = np.array([4, 5, 6, 4, 5, 6])
    plans = [SimpleNamespace(stream_id="shared", group_size=2) for _ in range(2)]
    snapshots = [(np.log(v), v*0, None, None, ids) for v in (x, y)]
    result = mc._estimate(plans, snapshots, 1., True, .96, True, False)
    cash = .96*(2*np.maximum(y-1., 0.)-np.maximum(x-1., 0.))
    pairs = (cash[:3]+cash[3:])/2
    assert result.n_groups == 3 and result.group_values is None
    np.testing.assert_allclose([result.value, result.standard_error],
                               [pairs.mean(), pairs.std(ddof=1)/np.sqrt(3)], atol=1e-14)
    plans[1].stream_id = "different"
    with pytest.raises(ValueError, match="common stream"):
        mc._estimate(plans, snapshots, 1., True, .96, True, False)


def test_pricing_guards():
    """Reject unsupported estimators, parameters and contracts before simulation."""
    for change in (dict(estimator="bad"), dict(estimator="direct", richardson=True),
                   dict(richardson=True, refinement=8), dict(refinement=-1),
                   dict(refinement=True), dict(variable_type=VariableType.Q_VAR),
                   dict(is_spot_measure=False), dict(measure="Q_INVERSE"),
                   dict(nb_path=2), dict(nb_path=6, config=LSVMonteCarloConfig(paths=8))):
        with pytest.raises(ValueError):
            PRICER.model_mc_price_chain(_chain(), G, **change)
    for change in (dict(capped=1), dict(richardson=None), dict(diagnostics=[]),
                   dict(method=SVMethod.CHEBYSHEV)):
        with pytest.raises(TypeError):
            PRICER.model_mc_price_chain(_chain(), G, **change)
    with pytest.raises(ValueError, match="non-Heston"):
        PRICER.model_mc_price_chain(_chain(), H, richardson=True)
    for attr, value in (("ttms", [-1.]), ("ttms", [np.nan]), ("ttms", []),
                        ("forwards", [1.]), ("discfactors", [0.]*4),
                        ("optiontypes_ttms", [np.array(["IC"])]*4)):
        chain = _chain()
        setattr(chain, attr, value)
        with pytest.raises(ValueError):
            PRICER.model_mc_price_chain(chain, G)


def test_bounds_warning(monkeypatch):
    """Report an invalid premium to the IV caller without replacing it."""
    chain = OptionChain.slice_to_chain(.1, 1., np.array([1.]), np.array(["C"]), .95)
    bad = SimpleNamespace(value=-.02, standard_error=.03)
    monkeypatch.setattr(mc, "_reduce", lambda *args: [[bad]])
    info = {}
    with pytest.warns(RuntimeWarning, match="Black bounds"):
        prices, _ = PRICER.model_mc_price_chain(chain, G, diagnostics=info)
    assert prices[0][0] == -.02 and info["noninvertible"] == ((0, 0),)


@pytest.mark.slow
def test_legacy_conditional_reduction():
    """The independent-path legacy estimator has no unit-forward control."""
    h, b = np.log([.9, 1.4, 2.1]), np.array([.3, .2, .01])
    price, se = compute_conditional_mc_payoff(h, b, 100., np.array([105., 105.]),
                                              np.array(["C", "P"]), .93)
    for i, call in enumerate((True, False)):
        values = 93*_black(h, b, 1.05, call, False)
        np.testing.assert_allclose([price[i], se[i]],
                                   [values.mean(), values.std(ddof=1)/np.sqrt(3)], atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("case", REFERENCE_CASES, ids=lambda c: c.model+c.contract.market)
def test_prices_and_pairs(case):
    """Reconstruct all three estimators independently on a ragged multi-expiry grid."""
    cfg = LSVMonteCarloConfig(512, 24, SEED)
    chain = _chain()
    opts = dict(config=cfg, groups_per_block=69)
    times = np.unique(chain.ttms)
    model = OneFactorPathModel(case.params)
    plan = model._simulation(observation_times=times, **opts, refinement=0, spot0=1.,
                             measure="Q_MMA", terminal_only=False)
    data = []
    for block in range(plan.blocks):
        data.append(list(plan.expiries(block, paired_direct=True)))
    paths = model.simulate_paths(observation_times=times, **opts)
    ids = paths.provenance["independent_group_ids"]
    for estimator, capped in (("direct", True), ("conditional", True), ("conditional", False)):
        info = {}
        prices, se = PRICER.model_mc_price_chain(
            chain, case.params, **opts, estimator=estimator, capped=capped, diagnostics=info,
        )
        assert info["partition"] == tuple(times) and info["groups"] == 256
        for i, expiry in enumerate(chain.ttms):
            j = np.searchsorted(times, expiry)
            m, b, x = (np.concatenate([block[j][s] for block in data]) for s in range(3))
            np.testing.assert_allclose(x, paths.states["log_zero_drift_return"][:, j], atol=1e-14)
            f = chain.forwards[i]
            for q, strike in enumerate(chain.strikes_ttms[i]):
                call = chain.optiontypes_ttms[i][q] == "C"
                k = strike/f
                if estimator == "direct" or expiry == 0:
                    a = np.maximum((1 if call else -1)*(np.exp(x)-k), 0)
                else:
                    a = _black(m+.5*b, b, k, call, capped)
                pair = np.bincount(ids, weights=f*chain.discfactors[i]*a)/2
                np.testing.assert_allclose([prices[i][q], se[i][q]],
                                           [pair.mean(), pair.std(ddof=1)/16], atol=2e-12, rtol=0)


@pytest.mark.slow
def test_grid_pairing():
    """Compare against explicit aligned raw contributions on two grids."""
    chain = _chain()
    config = LSVMonteCarloConfig(129, 32, SEED, False)
    opts = dict(config=config, groups_per_block=37)
    info = {}
    prices, se = PRICER.model_mc_price_chain(chain, G, **opts, refinement=1, richardson=True,
                                             diagnostics=info)
    assert info["finest_level"] == 2 and info["interval_steps"] == (16, 20)
    grid = info["partition"]
    for j, t in enumerate(chain.ttms[:3]):
        samples = []
        for level in (1, 2):
            plan = OneFactorPathModel(G)._simulation(
                **opts, observation_times=grid, refinement=level, terminal_only=False,
                spot0=1., measure="Q_MMA",
            )
            snapshots = [list(plan.expiries(i))[grid.index(t)] for i in range(plan.blocks)]
            m, b = (np.concatenate([s[k] for s in snapshots]) for k in (0, 1))
            k = chain.strikes_ttms[j][0]/chain.forwards[j]
            call = chain.optiontypes_ttms[j][0] == "C"
            samples.append(_black(m+.5*b, b, k, call, True))
        cash = chain.forwards[j]*chain.discfactors[j]*(2*samples[1]-samples[0])
        np.testing.assert_allclose([prices[j][0], se[j][0]],
                                   [cash.mean(), cash.std(ddof=1)/np.sqrt(129)], atol=1e-13)


@pytest.mark.slow
def test_inherited_iv():
    """The inherited IV helper forwards settings, path count, prices and grouped SEs."""
    chain = OptionChain.slice_to_chain(.25, 100., np.array([98., 102.]), np.array(["P", "C"]), .97)
    cfg = LSVMonteCarloConfig(128, 48, SEED)
    p = replace(G, sigma0=.2, theta=.2, volvol=0.)
    with pytest.raises(ValueError, match="conflicting"):
        PRICER.compute_mc_chain_implied_vols(chain, p, config=cfg)
    out = PRICER.compute_mc_chain_implied_vols(chain, p, nb_path=128, config=cfg, richardson=True)
    np.testing.assert_allclose(out[3][0], [.2, .2], atol=1e-8)
    np.testing.assert_allclose(out[-1][0], 0., atol=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("case", [c for c in REFERENCE_CASES if c.model == "Gaussian"])
def test_fixed_analytic(case):
    """Check a frozen GLD call and SPXW put against the exact Gaussian transform."""
    c = case.contract
    chain = OptionChain.slice_to_chain(c.ttm, 1., np.array([c.strike]), np.array([c.side]), 1.)
    sd = case.reference_iv*np.sqrt(c.ttm)
    d = -np.log(c.strike)/sd+sd/2
    sign = 1 if c.side == "C" else -1
    exact = sign*(ndtr(sign*d)-c.strike*ndtr(sign*(d-sd)))
    vega = np.exp(-.5*d*d)*np.sqrt(c.ttm/(2*np.pi))
    estimates = []
    for level in (3, 4):
        prices, errors = PRICER.model_mc_price_chain(
            chain, case.params, nb_path=32768, seed=SEED, refinement=level,
        )
        estimates.append(prices[0][0])
    assert abs(estimates[-1]-exact) <= max(1e-12, 3*errors[0][0])
    assert 100*abs(estimates[-1]-estimates[0])/vega <= .02
