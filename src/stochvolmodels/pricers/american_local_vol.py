"""Provisional local-volatility pricing of listed American calls and puts.

Write x = log((S - D) / H) with ex-dividend settlement at expiry. Roll back
time-zero values with generator a(t,x)^2 (dxx - dx)/2. Exercise is immediate.
See Wiedemann, Jacquier and Gonon (2026), equations (1)–(16) and section 2.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
import vanilla_option_pricers as vop

from stochvolmodels.data.american import AmericanMarket, MarketState, _option_code, _same_date
from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.lsv.local_vol import (
    CoordinateSystem,
    LocalVolCoefficientProvider1D,
    LocalVolSurface,
)
from stochvolmodels.pde_solvers import BoundaryPair1D, Grid1D, PDEDirection
from stochvolmodels.pde_solvers.obstacle_1d import ObstacleError, ObstacleStep, solve_obstacle
from stochvolmodels.pde_solvers.operators_1d import Operator1D
from stochvolmodels.pde_solvers.tridiagonal import TridiagonalOperator
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer


class Exercise(str, Enum):
    """Expiry only, selected dates before distributions, or continuous exercise."""

    EUROPEAN = "european"
    SPECIFIED = "specified"
    AMERICAN = "american"


class PricingError(RuntimeError):
    """A failed rollback with quote and grid details and a chained numerical cause."""


@dataclass(frozen=True, slots=True)
class ExerciseStep:
    """Optional exercise mask, log-state interface midpoints and raw step errors."""

    time: float
    pre_dividend: bool
    active: NDArray[np.bool_]
    boundaries: tuple[float, ...]
    iterations: int
    residual: float
    negative_slack: float
    continuation_error: float


@dataclass(frozen=True, slots=True)
class AmericanPrice:
    """Nominal time-zero prices per share and the unmodified signed premium.

    The reported price adds the raw signed premium to the European reference
    and respects intrinsic whenever immediate exercise is allowed. The floor
    leaves both raw solutions and the signed premium intact. The European field
    is the independent shifted-price reference. iv_defined indicates whether
    time and the shifted strike admit a pure-stock volatility quote.
    """

    quote_id: str | None
    status: str
    american: float
    european: float
    raw_american: float
    raw_european: float
    premium: float
    iv_defined: bool
    expiry_ex_dividend: bool
    steps: tuple[ExerciseStep, ...]
    grid: Grid1D | None

    @property
    def floor_adjustment(self) -> float:
        """Return the increase in reported price due to the intrinsic floor."""
        return self.american - (self.european + self.premium)


def _sides(optiontypes: Sequence[str], size: int) -> np.ndarray:
    """Keep enum values intact and validate full codes before choosing a string width."""
    codes = np.asarray(optiontypes, dtype=object)
    if codes.shape != (size,):
        raise ValueError("supply one C or P code per strike")
    sides = [_option_code(side) for side in codes]
    if any(side not in ('C', 'P') for side in sides):
        raise ValueError("supply one C or P code per strike")
    return np.asarray(sides)


def _payoff(
    state: MarketState, levels: np.ndarray, strike: float, sign: int,
) -> np.ndarray:
    """Compute P(t) [s (D(t) + H(t) exp(x) - K)] positive part, discounted once."""
    spot = state.floor + state.pure_forward * levels
    return state.discount * np.maximum(sign * (spot - strike), 0.)


def _references(
    state: MarketState, surface: LocalVolSurface, ttm: float, strikes: np.ndarray,
    sides: np.ndarray,
) -> np.ndarray:
    """Project one shifted density per expiry or use Black for a constant law."""
    k = strikes - state.floor
    valid = k > 0
    values = np.where(sides == "C", state.discount * (state.forward - strikes), 0.)
    if not valid.any():
        return values
    # Each row ends at its knot. Only the last row extends beyond the final knot.
    first = min(np.searchsorted(surface.times, 0., side="right"), len(surface.times) - 1)
    last = np.searchsorted(surface.times, ttm)
    # Match the rollback calendar when the terminal knot rounds just below the ex-date.
    while last > first and _same_date(surface.times[last - 1], ttm):
        last -= 1
    active = surface.values[first:last + 1]
    vol = active[0, 0]
    if np.all(active == vol):
        for i in np.flatnonzero(valid):
            values[i] = vop.compute_bsm_vanilla_price(
                state.pure_forward, k[i], ttm, vol, str(sides[i]), state.discount,
            )
    else:
        if last < len(surface.times) and surface.times[last] < ttm:
            surface = LocalVolSurface(
                np.r_[surface.times[:last], ttm], surface.grid, surface.values[:last + 1],
            )
        chain = OptionChain(
            ttms=np.array([ttm]), forwards=np.array([state.pure_forward]),
            strikes_ttms=[k[valid]], optiontypes_ttms=[sides[valid]], ids=None,
            discfactors=np.array([state.discount]),
        )
        values[valid] = LocalVolPdePricer().price_chain(chain, surface)[0]
    return values


def _schedule(
    market: AmericanMarket, surface: LocalVolSurface, ttm: float,
    exercise: Exercise, exercise_times: Sequence[float],
) -> tuple[tuple[float, ...], set[float], set[float]]:
    """Keep exact dividend dates when different clocks round the same knot."""
    dates = tuple(
        ttm if np.isfinite(t) and _same_date(t, ttm) else t for t in map(float, exercise_times)
    )
    if (exercise is Exercise.SPECIFIED) != bool(dates):
        raise ValueError("supply exercise dates for specified exercise only")
    if any(not 0 <= t <= ttm for t in dates) or any(
        b <= a or _same_date(a, b) for a, b in zip(dates, dates[1:])
    ):
        raise ValueError("exercise dates must be distinct, increasing and within the contract")
    events = {d.time for d in market.dividends if d.time <= ttm}
    knots = {0., ttm, *events}

    def insert(t: float) -> float:
        """Map rounding neighbours to their existing calendar anchor."""
        for anchor in knots:
            if _same_date(t, anchor):
                return anchor
        knots.add(t)
        return t

    specified = {insert(t) for t in dates}
    for t in (*market.rates.times, *market.income.times, *surface.times):
        if 0 < t < ttm:
            insert(float(t))
    return tuple(sorted(knots)), events, specified


def _record(
    t: float, grid: Grid1D, active: np.ndarray, step: ObstacleStep | None = None,
    *, pre_dividend: bool = False,
) -> ExerciseStep:
    """Record all interfaces, including disjoint exercise regions."""
    mask = active.copy()
    mask.setflags(write=False)
    changes = np.flatnonzero(mask[1:] != mask[:-1])
    edges = .5 * (grid.nodes[changes] + grid.nodes[changes + 1])
    return ExerciseStep(
        t, pre_dividend, mask, tuple(edges), step.iterations if step else 0,
        step.residual if step else 0., step.negative_slack if step else 0.,
        step.continuation_error if step else 0.,
    )


@dataclass(frozen=True, slots=True)
class _Interval:
    """An interval with one local-volatility row and one backward Euler matrix."""

    start: float
    end: float
    count: int
    matrix: TridiagonalOperator


def _mesh(
    surface: LocalVolSurface, knots: tuple[float, ...], nodes: int,
    steps_per_year: int, width: float,
) -> tuple[Grid1D, list[_Interval]]:
    """Split at every calendar knot and evaluate coefficients in each open interval."""
    provider = LocalVolCoefficientProvider1D(surface)
    periods = list(zip(knots, knots[1:]))
    variance = sum(
        (b - a) * np.max(surface.evaluate(.5 * (a + b), surface.grid.nodes)) ** 2
        for a, b in periods
    )
    sd = max(np.sqrt(variance), 1e-5)
    limit = 6 * width * sd
    grid = Grid1D.concentrated(-limit, limit, nodes, 0., sd)
    intervals = []
    # A single per-expiry minimum, distributed over the exact calendar knots.
    density = max(steps_per_year, 64. / knots[-1])
    for a, b in periods:
        count = max(1, int(np.ceil((b - a) * density - 1e-12)))
        coefficients = provider.evaluate(.5 * (a + b), grid)
        operator = Operator1D.build(grid, coefficients, BoundaryPair1D.dirichlet(0., 0.))
        matrix = operator.implicit_matrix(PDEDirection.BACKWARD, (b - a) / count, 1.)
        intervals.append(_Interval(a, b, count, matrix))
    return grid, intervals


@dataclass(frozen=True, slots=True)
class AmericanLocalVolPricer:
    """Backward Euler in pure-stock log coordinates with paired European control.

    Parameters
    ----------
    nodes : int
        Odd number of log-state nodes with x = 0 at the centre.
    steps_per_year : int
        Annual density with a minimum of 64 steps per positive expiry. Round
        up between calendar knots to preserve the original event times.
    width : float
        Multiplier on the six-standard-deviation half-domain.
    max_iterations : int
        Policy solve limit per time step.
    """

    nodes: int = 201
    steps_per_year: int = 128
    width: float = 1.
    max_iterations: int = 1024

    def __post_init__(self) -> None:
        """Check mesh and iteration parameters."""
        for n in (self.nodes, self.steps_per_year, self.max_iterations):
            if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
                raise ValueError("use positive integer mesh and iteration counts")
        if self.nodes < 5 or self.nodes % 2 == 0 or not 0 < self.width < np.inf:
            raise ValueError("use an odd mesh of at least five nodes and positive finite width")

    def price(
        self, market: AmericanMarket, surface: LocalVolSurface, ttm: float, strike: float,
        optiontype: str, *, exercise: Exercise = Exercise.AMERICAN,
        exercise_times: Sequence[float] = (), quote_id: str | None = None,
        diagnostics: bool = False,
    ) -> AmericanPrice:
        """Return the paired valuation of a single call or put. See price_slice."""
        return self.price_slice(
            market, surface, ttm, [strike], [optiontype], exercise=exercise,
            exercise_times=exercise_times, quote_ids=[quote_id], diagnostics=diagnostics,
        )[0]

    def price_slice(
        self, market: AmericanMarket, surface: LocalVolSurface, ttm: float,
        strikes: ArrayLike, optiontypes: Sequence[str], *,
        exercise: Exercise = Exercise.AMERICAN, exercise_times: Sequence[float] = (),
        quote_ids: Sequence[str | None] | None = None, diagnostics: bool = False,
    ) -> tuple[AmericanPrice, ...]:
        """Price one expiry in input order with one reference European projection.

        Parameters
        ----------
        market : AmericanMarket
            Curves and full payment horizon, including dividends after expiry.
        surface : LocalVolSurface
            Annual decimal volatilities in log pure-forward coordinates.
        ttm : float
            Years to ex-dividend settlement. Zero gives immediate intrinsic.
        strikes, optiontypes : sequences
            Positive nominal strikes and matching 'C' or 'P' codes.
        exercise, exercise_times : Exercise, sequence of float
            Selected exercise dates in years act immediately before any event.
            Expiry settlement always includes the post-event payoff.
        quote_ids : sequence of str, optional
            Identifiers retained in the output and in numerical errors.
        diagnostics : bool
            Retain per-step exercise information and the state grid.
        """
        exercise = Exercise(exercise)
        if surface.coordinate is not CoordinateSystem.LOG_FORWARD:
            raise ValueError("the pure-stock state requires log-forward coordinates")
        ttm = market._contract_time(ttm)
        if not 0 <= ttm <= market.horizon:
            raise ValueError("maturity must lie within the market horizon")
        k = np.asarray(strikes, dtype=float)
        if k.ndim != 1 or not k.size or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("supply a non-empty vector of positive finite strikes")
        sides = _sides(optiontypes, k.size)
        ids = tuple(quote_ids) if quote_ids is not None else (None,) * k.size
        if len(ids) != k.size:
            raise ValueError("supply one identifier per strike")
        knots, events, specified = _schedule(market, surface, ttm, exercise, exercise_times)
        if ttm == 0:
            intrinsic = np.maximum(0., np.where(sides == "C", 1., -1.) * (market.spot - k))
            return tuple(
                AmericanPrice(name, "ok", v, v, v, v, 0., False, False, (), None)
                for name, v in zip(ids, intrinsic, strict=True)
            )

        state = market.at(ttm)
        refs = _references(state, surface, ttm, k, sides)
        grid, intervals = _mesh(surface, knots, self.nodes, self.steps_per_year, self.width)
        results = []
        immediate = exercise is Exercise.AMERICAN or 0. in specified
        for quote, strike, side, ref in zip(ids, k, sides, refs, strict=True):
            sign = 1 if side == "C" else -1
            try:
                raw, linear, steps = self._rollback(
                    market, grid, intervals, events, specified, strike,
                    sign, exercise, diagnostics,
                )
                if not np.isfinite([raw, linear, ref]).all():
                    raise FloatingPointError("non-finite price")
            except (ObstacleError, FloatingPointError, np.linalg.LinAlgError) as error:
                raise PricingError(
                    f"{quote=} {strike=} {ttm=} {side=} grid={grid.nodes[[0, -1]]} "
                    f"{self} {exercise=} {market=} {surface=}: {error}"
                ) from error
            premium = raw - linear
            price = ref + premium
            if immediate:
                price = max(price, sign * (market.spot - strike), 0.)
            results.append(AmericanPrice(
                quote, "ok", price, ref, raw, linear, premium,
                bool(strike > state.floor), ttm in events, steps, grid if diagnostics else None,
            ))
        return tuple(results)

    def _rollback(
        self, market: AmericanMarket, grid: Grid1D, intervals: list[_Interval],
        events: set[float], specified: set[float], strike: float, sign: int,
        exercise: Exercise, diagnostics: bool,
    ) -> tuple[float, float, tuple[ExerciseStep, ...]]:
        """Advance the pair and project on the cum-dividend payoff at fixed x."""
        levels = np.exp(grid.nodes)
        expiry = intervals[-1].end
        european = _payoff(market.at(expiry), levels, strike, sign)
        american = european
        eu_ends = BoundaryPair1D.dirichlet(european[0], european[-1])
        history = []
        continuous = exercise is Exercise.AMERICAN

        def project(t: float, values: np.ndarray) -> np.ndarray:
            """Apply one pointwise exercise decision without shifting the mesh."""
            g = _payoff(market.at(t, left=t in events), levels, strike, sign)
            if diagnostics:
                history.append(_record(t, grid, g > values, pre_dividend=t in events))
            return np.maximum(values, g)

        if expiry in events and (continuous or expiry in specified):
            american = project(expiry, american)

        for interval in reversed(intervals):
            dt = (interval.end - interval.start) / interval.count
            for i in reversed(range(interval.count)):
                t = interval.start + i * dt
                eu_step = solve_obstacle(
                    interval.matrix, european, None, time=t, boundaries=eu_ends,
                )
                same = american is european
                european = eu_step.values
                g = _payoff(market.at(t), levels, strike, sign) if continuous else None
                if g is None and same:
                    step = eu_step
                else:
                    # At both tails discounted affine payoffs have deterministic
                    # expectations. Retain the best eligible exercise value there.
                    ends = american[[0, -1]]
                    if g is not None:
                        ends = np.maximum(ends, g[[0, -1]])
                    step = solve_obstacle(
                        interval.matrix, american, g, time=t,
                        boundaries=BoundaryPair1D.dirichlet(*ends),
                        max_iterations=self.max_iterations,
                    )
                american = step.values
                if diagnostics:
                    mask = step.active.copy()
                    if g is not None:
                        mask &= g > 0
                        mask[[0, -1]] = ((g == american) & (g > 0))[[0, -1]]
                    history.append(_record(t, grid, mask, step))
                if (continuous and t in events) or t in specified:
                    american = project(t, american)
        centre = self.nodes // 2
        return float(american[centre]), float(european[centre]), tuple(history)
