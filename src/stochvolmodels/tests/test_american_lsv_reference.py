"""Repository-only sparse complementarity and independent two-driver simulation checks.

The unsplit solve shares spatial stencils. The Bermudan lower bound shares neither the
PDE discretisation nor its exercise rule. See validation/american_lsv.py for wider meshes.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from stochvolmodels.data.american import AmericanMarket, Dividend, RateCurve
from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.lsv import LSVModel
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pricers.american_lsv import AmericanLSVPricer, _operator
from stochvolmodels.pricers.lsv_mc_pricer import LSVMonteCarloPricer

PATHS = 32_768


def _case(beta: float, cash: float, date: float) -> tuple[AmericanMarket, LSVModel]:
    """Return one of two unit-leverage cases with five percent funding."""
    market = AmericanMarket(
        100., RateCurve((1.,), (.05,)), RateCurve((1.,), (0.,)), 1.,
        (Dividend(date, cash),) if cash else (),
    )
    model = LSVModel.from_params(LogSvParams(
        sigma0=.2, theta=.2, kappa1=2., kappa2=2., beta=beta, volvol=.45,
    ))
    return market, model


def _unsplit(
    generator: sparse.csc_matrix, levels: np.ndarray, centre: int,
    sign: int, cash: float, count: int,
) -> tuple[float, float, int]:
    """Use backward Euler and solve every obstacle row by sparse policy iteration."""
    h = 1. / count
    matrix = sparse.eye(levels.size, format="csr") - h * generator
    base = (100. - cash * np.exp(-.025)) * levels

    def payoff(t: float, left: bool = False) -> np.ndarray:
        """Compute PV directly from the prepaid forward for this cash schedule."""
        paid = t > .5 or (t == .5 and not left)
        prepaid = base if paid else base + cash * np.exp(-.025)
        return np.maximum(0., sign * (prepaid - 100. * np.exp(-.05 * t)))

    u = payoff(1.)
    worst = 0.
    iterations = 0
    for i in reversed(range(count)):
        t = i * h
        g, rhs = payoff(t), u
        for _ in range(100):
            active = (u - g) < (matrix @ u - rhs)
            system = matrix.multiply((~active)[:, None]) + sparse.diags(active.astype(float))
            u = spsolve(system.tocsc(), np.where(active, g, rhs))
            gap, slack = u - g, matrix @ u - rhs
            error = np.max(np.abs(np.minimum(gap, slack)))
            iterations += 1
            if error <= 1e-9:
                assert np.all(gap >= -1e-9) and np.all(slack >= -1e-9)
                worst = max(worst, error)
                break
        else:
            raise AssertionError(f"policy failed at {i=} {count=} {error=}")
        if cash and t == .5:
            before = payoff(t, left=True)
            after = u
            u = np.maximum(after, before)
            assert np.all(np.minimum(u - before, u - after) == 0.)
    return float(u[centre]), worst, iterations


@pytest.mark.slow
@pytest.mark.repository_only
@pytest.mark.parametrize("beta,side,cash", [(-.35, "P", 0.), (.35, "C", 5.)])
def test_unsplit_policy(
    beta: float, side: str, cash: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare two time levels of the independent reference with HV-IT."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "validation").is_dir():
        pytest.skip("unsplit reference is repository-only")
    monkeypatch.syspath_prepend(str(root))
    from validation.pde_unsplit import Unsplit2DReference

    market, model = _case(beta, cash, .5)
    engine = AmericanLSVPricer()
    grid = engine.grid(model, 1.)
    gen = Unsplit2DReference.from_split(_operator(model, grid, .5)).backward
    index = np.ravel_multi_index((50, np.searchsorted(grid.y.nodes, .2)), grid.shape)
    sign = 1 if side == "C" else -1
    levels = np.exp(grid.x_mesh.ravel())
    coarse, fine = [_unsplit(gen, levels, index, sign, cash, n) for n in (256, 512)]
    result = engine.price(market, model, 1., 100., side)
    print("unsplit", side, coarse, fine, result.raw_american, result.american)
    assert abs(coarse[0] - fine[0]) <= .01
    assert abs(result.raw_american - fine[0]) <= .02
    assert abs(result.american - fine[0]) <= .02


def _simulate(
    beta: float, dates: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate log return and log volatility, coupling eight and four Euler substeps."""
    rng = np.random.Generator(np.random.Philox(seed))
    states = np.empty((len(dates), 2, PATHS))
    fine = np.zeros((2, PATHS))
    fine[1] = np.log(.2)
    coarse = fine.copy()

    def advance(pair: np.ndarray, dt: float, dw: np.ndarray) -> None:
        """Use two independent increments and the Ito drift of log sigma."""
        x, y = pair
        s = np.exp(y)
        x += s * dw[0] - .5 * dt * s**2
        drift = (2. / s + 2.) * (.2 - s) - .5 * (beta**2 + .45**2)
        y += drift * dt + beta * dw[0] + .45 * dw[1]

    for i, dt in enumerate(np.diff(dates, prepend=0.) / 8):
        for _ in range(4):
            a, b = np.sqrt(dt) * rng.standard_normal((2, 2, PATHS))
            advance(fine, dt, a)
            advance(fine, dt, b)
            advance(coarse, 2 * dt, a + b)
        states[i] = fine
    assert np.isfinite(states).all() and np.isfinite(coarse).all()
    return states[:, 0], np.exp(states[:, 1]), coarse[0]


def _basis(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Fit continuation in both states with a cross term."""
    z, v = x / .2, (sigma - .2) / .1
    return np.column_stack([np.ones_like(z), z, v, z**2, z * v, v**2, z**3])


@pytest.mark.slow
@pytest.mark.parametrize("beta,side,cash", [(-.35, "P", 0.), (.35, "C", 5.)])
def test_independent_policy(beta: float, side: str, cash: float) -> None:
    """Train at seed 4101, then value only the first stopping date on fresh paths."""
    market, model = _case(beta, cash, .43)
    dates = np.arange(1, 25) / 24.
    if cash:
        dates = np.sort(np.append(dates, .43))
    pv = cash * np.exp(-.05 * .43)
    base = 100. - pv
    sign = 1 if side == "C" else -1

    def reward(t: float, x: np.ndarray) -> np.ndarray:
        """Give exercise priority over any ex-date at the same time."""
        diff = base * np.exp(x) + pv * (t <= .43) - 100. * np.exp(-.05 * t)
        return np.maximum(sign * diff, 0.)

    x, sigma, _ = _simulate(beta, dates, 4101)
    value = reward(1., x[-1])
    rules = []
    for i in reversed(range(len(dates) - 1)):
        g = reward(dates[i], x[i])
        itm = g > 0.
        design = _basis(x[i], sigma[i])
        coeff = np.linalg.lstsq(design[itm], value[itm], rcond=None)[0]
        rules.append(coeff)
        value = np.where(itm & (g > design @ coeff), g, value)

    x, sigma, coarse = _simulate(beta, dates, 4102)
    eu = reward(1., x[-1])
    bias = abs(np.mean(eu - reward(1., coarse)))
    policy = eu.copy()
    alive = np.ones(PATHS, dtype=bool)
    for i, coeff in enumerate(reversed(rules)):
        g = reward(dates[i], x[i])
        stop = alive & (g > 0.) & (g > _basis(x[i], sigma[i]) @ coeff)
        policy[stop] = g[stop]
        alive[stop] = False

    chain = OptionChain(
        ttms=np.array([1.]), forwards=np.array([base * np.exp(.05)]),
        strikes_ttms=[np.array([100.])], optiontypes_ttms=[np.array([side])],
        ids=None, discfactors=np.array([np.exp(-.05)]),
    )
    mc = LSVMonteCarloPricer(config=LSVMonteCarloConfig(
        paths=PATHS, steps_per_year=192, seed=4102, antithetic=False,
    ))
    means, errors = mc.model_mc_price_chain(chain, model)
    eu_se, policy_se = [np.std(v, ddof=1) / np.sqrt(PATHS) for v in (eu, policy)]
    limit = 4 * np.hypot(eu_se, errors[0][0]) + bias
    low, high = [p.price(market, model, 1., 100., side).american for p in
                 (AmericanLSVPricer(), AmericanLSVPricer(201, 81, 128))]
    print("simulation", side, len(dates), eu.mean(), eu_se, means[0][0], errors[0][0],
          bias, limit, policy.mean(), policy_se, low, high, np.sum(~alive))
    assert abs(eu.mean() - means[0][0]) <= limit
    assert policy.mean() - 4 * policy_se <= high + abs(high - low)
