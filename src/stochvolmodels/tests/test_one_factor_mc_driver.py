"""Block, stream and QE-M contracts of the one-factor money-market adapter."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtri, roots_hermitenorm, roots_laguerre

from stochvolmodels.models import PathModel, _simulation as sim
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston import HestonParams
from stochvolmodels.models.heston.kernels import _qe_m_step
from stochvolmodels.models.heston.simulation import dynamics
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.models.one_factor import OneFactorPathModel
from stochvolmodels.tests import _one_factor_mc_cases as cases
from stochvolmodels.valuation import reduce_discounted_mc

HESTON = HestonParams(v0=0.04, theta=0.025, kappa=1.5, rho=-0.6, volvol=0.85)
GAUSSIAN = GaussianVolParams(-0.25, 0.2, 2.0, 0.4, 0.5)
EXP = next(c.params for c in cases.REFERENCE_CASES if c.model == "ExpOU")
CONFIG = LSVMonteCarloConfig(paths=14, steps_per_year=8, seed=20261218)
GRID = np.array(cases.TIMES)


def request(**changes):
    """Three logical blocks of three, three and one independent pair."""
    return dict(dict(config=CONFIG, observation_times=GRID, groups_per_block=3,
                     measure="Q_MMA", spot0=102.0, refinement=0, terminal_only=False), **changes)


def test_absent_and_invalid_inputs(monkeypatch):
    """All validation must precede any sample generation."""
    monkeypatch.setattr(sim, "_normals", lambda *a: pytest.fail("drew a shock"))
    for case in cases.REFERENCE_CASES:
        plan = OneFactorPathModel(case.params)._simulation(**request(observation_times=[0.0]))
        assert plan.partition == (0.0,)
    with pytest.raises(TypeError, match="unsupported"):
        OneFactorPathModel(object()).simulate_paths(**request())
    for kwargs in (dict(measure="Q_INVERSE"), dict(spot0=0), dict(config=object()),
                   dict(refinement=9), dict(refinement=-1), dict(refinement=True),
                   dict(groups_per_block=0), dict(groups_per_block=1.2), dict(terminal_only=1)):
        with pytest.raises((TypeError, ValueError)):
            OneFactorPathModel(HESTON).simulate_paths(**request(**kwargs))
    for times in ([], [0, np.inf], [0, np.nan], [1], [0, 1, 1], [0, -1], [[0]], ["0"]):
        with pytest.raises(ValueError):
            OneFactorPathModel(GAUSSIAN).simulate_paths(**request(observation_times=times))
    with pytest.raises(ValueError, match="martingale"):
        OneFactorPathModel(replace(EXP, rho=0.1)).simulate_paths(**request())
    with pytest.raises(ValueError, match="rho"):
        OneFactorPathModel(replace(HESTON, rho=-1.1)).simulate_paths(**request())


def test_zero_time_and_subclass(monkeypatch):
    """An initial observation alone consumes no shocks, even for refined runs."""
    class Subclass(GaussianVolParams):
        pass

    monkeypatch.setattr(sim, "_normals", lambda *a: pytest.fail("unexpected shock"))
    model = OneFactorPathModel(Subclass(**vars(GAUSSIAN)))
    assert isinstance(model, PathModel)
    paths = model.simulate_paths(**request(observation_times=[0.0], refinement=8))
    assert paths.assets.shape == (CONFIG.paths, 1, 1)
    np.testing.assert_array_equal(paths.assets, 102.0)
    np.testing.assert_array_equal(paths.states["sigma"], GAUSSIAN.sigma0)
    np.testing.assert_array_equal(paths.states["variance"], GAUSSIAN.sigma0**2)
    np.testing.assert_array_equal(paths.states["quadratic_variance"], 0.0)
    assert paths.provenance["interval_step_counts"] == ()


def _streams(level):
    """Construct the prescribed streams separately from the simulation request."""
    return [np.random.default_rng(np.random.SeedSequence(CONFIG.seed, spawn_key=(2, j)))
            for j in range(level+1)]


@pytest.mark.parametrize("speed", [0.0, 7.0])
def test_normal_tree(speed):
    """Couple every level to its parent, including across successive base steps."""
    streams = [_streams(level) for level in range(4)]
    reference = _streams(0)[0]
    for h in (0.12, 0.05):
        weights = [sim.split_weights(speed, h/2**j) for j in range(3)]
        parent = None
        for level, rngs in enumerate(streams):
            pairs = np.array(list(sim._shocks(rngs, weights[:level], 6, True)))
            assert pairs.shape == (2**level, 2, 6)
            np.testing.assert_array_equal(pairs[:, :, 3:], -pairs[:, :, :3])
            if level == 0:
                np.testing.assert_array_equal(pairs[0, :, :3], reference.standard_normal((2, 3)))
            else:
                a = np.exp(-speed*h/2**level)
                z = (a*pairs[::2, 0]+pairs[1::2, 0])/np.sqrt(1+a*a)
                u = (pairs[::2, 1]+pairs[1::2, 1])/np.sqrt(2.0)
                np.testing.assert_allclose(z, parent[:, 0], atol=1e-12, rtol=0)
                np.testing.assert_allclose(u, parent[:, 1], atol=1e-12, rtol=0)
            parent = pairs


@pytest.mark.slow
@pytest.mark.parametrize("p", [HESTON, GAUSSIAN, EXP])
@pytest.mark.parametrize("antithetic", [True, False])
def test_scheduling_storage_and_groups(p, antithetic):
    """Terminal storage, streaming and out-of-order execution give the same observations."""
    model = OneFactorPathModel(p)
    cfg = replace(CONFIG, antithetic=antithetic, paths=14 if antithetic else 7)
    opts = request(config=cfg, refinement=2)
    full = model.simulate_paths(**opts)
    terminal = model.simulate_paths(**dict(opts, terminal_only=True))
    blocks = list(model.iter_path_blocks(**opts))
    plan = model._simulation(**opts)
    reverse = [plan.block(i) for i in (2, 1, 0)]
    np.testing.assert_array_equal(terminal.assets, full.assets[:, [0, -1]])
    np.testing.assert_array_equal(full.observation_times, GRID)
    np.testing.assert_array_equal(terminal.observation_times, GRID[[0, -1]])
    assert full.asset_ids == ("zero_drift_price",)
    assert full.sampling_measure == full.target_measure == "Q_MMA"
    assert full.numeraire == "money_market_account"
    assert not full.assets.flags.writeable
    assert full.provenance["interval_step_counts"] == (8, 12)
    assert full.provenance["interval_dts"] == tuple(dt/4 for dt in cases.DTS)
    size = 2 if antithetic else 1
    ids = np.concatenate([np.tile(idxs, size) for idxs in ([0, 1, 2], [3, 4, 5], [6])])
    np.testing.assert_array_equal(full.provenance["independent_group_ids"], ids)
    assert full.provenance["group_size"] == size
    assert full.provenance["block_id"] == (0, 1, 2)
    assert full.provenance["stream_id"] == terminal.provenance["stream_id"]
    assert full.provenance["stream_id"] == model._simulation(**dict(opts, refinement=1)).stream_id
    assert plan.stream_id != model._simulation(**dict(opts, groups_per_block=4)).stream_id
    assert len(blocks) == len(reverse) == 3
    estimates = []
    for i, (a, b) in enumerate(zip(blocks, reversed(reverse), strict=True)):
        assert a.provenance["block_id"] == i
        np.testing.assert_array_equal(a.assets, b.assets)
        estimates.append(reduce_discounted_mc(
            a.assets[:, -1, 0], a.provenance["independent_group_ids"], group_size=size,
            stream_id=a.provenance["stream_id"], keep_groups=True,
        ))
    merged = estimates[0].merge(estimates[1]).merge(estimates[2])
    whole = reduce_discounted_mc(full.assets[:, -1, 0], ids, group_size=size,
                                 stream_id=plan.stream_id, keep_groups=True)
    assert merged.paired_difference(whole).standard_error == 0
    np.testing.assert_array_equal(np.concatenate([b.assets for b in blocks]), full.assets)
    for key, values in full.states.items():
        assert not values.flags.writeable
        np.testing.assert_array_equal(values, np.concatenate([b.states[key] for b in blocks]))
        np.testing.assert_array_equal(values[:, [0, -1]], terminal.states[key])


@pytest.mark.slow
@pytest.mark.parametrize("xi", [0.85, 0.0])
def test_qe_supplied_normals(xi):
    """Direct QE-M uses exactly the old transition, including both residual branches."""
    p = replace(HESTON, volvol=xi)
    x, v, area = np.array(cases.QE_INITIAL)
    z, u = np.array(cases.QE_NORMALS)
    original = v.copy()
    step = dynamics(p).prepare(0.0, 0.125, 1)
    end, dx, b, di = step(v, z, u, 0)
    conditional, m, residual, _ = step(v, z, None, 0)
    np.testing.assert_array_equal(v, original)
    direct = np.array([x+dx, end, area+di])
    _qe_m_step(x, v, area, p.theta, p.kappa, p.rho, p.volvol, 0.125, z, u)
    np.testing.assert_array_equal(direct, [x, v, area])
    np.testing.assert_array_equal(end, conditional)
    np.testing.assert_array_equal(b, residual)
    np.testing.assert_array_equal(b, (1-p.rho**2)*di if xi else di)
    np.testing.assert_allclose(dx, m+np.sqrt(b)*u, atol=1e-15, rtol=0)
    if xi:
        assert end[0] == 0.0
        np.testing.assert_allclose(direct, cases.QE_EXPECTED, atol=1e-12, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("v", [0.001, 0.16])
def test_qe_branch_moments(v):
    """Integrate the Gaussian branch or atom plus exponential tail independently."""
    h = 0.125
    p = HESTON
    decay = np.exp(-p.kappa*h)
    mean = p.theta+(v-p.theta)*decay
    var = p.volvol**2*(1-decay)*(v*decay+0.5*p.theta*(1-decay))/p.kappa
    psi = var/mean**2
    if psi <= 1.5:
        atom = 0.0
        z, w = roots_hermitenorm(64)
        w /= np.sqrt(2*np.pi)
    else:
        tail = 2/(1+psi)
        atom = 1-tail
        y, weights = roots_laguerre(64)
        z = np.r_[ndtri(atom/2), -ndtri(tail*np.exp(-y))]
        w = np.r_[atom, tail*weights]
    end, m, b, _ = dynamics(p).prepare(0.0, h, 1)(np.full_like(z, v), z, None, 0)
    np.testing.assert_allclose(
        [w@end, w@((end-mean)**2), w[end == 0].sum(), w@np.exp(m+b/2)],
        [mean, var, atom, 1.0], atol=1e-12, rtol=0,
    )


@pytest.mark.slow
@pytest.mark.parametrize("v,branch", [(20.0, "mixture"), (100.0, "quadratic")])
def test_qe_moment_failure(v, branch):
    """A nonexistent exponential moment must terminate the simulation."""
    p = HestonParams(v, 0.04, 3.0, 1.0, 4.0)
    step = dynamics(p).prepare(0.0, 1.0, 1)
    with pytest.raises(FloatingPointError, match=branch):
        step(np.array([v]), np.zeros(1), None, 0)
