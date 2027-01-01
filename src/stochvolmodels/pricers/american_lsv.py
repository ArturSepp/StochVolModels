"""Provisional American pricing under a supplied money-market LogSV-LSV law.

Use the pure-stock state of Wiedemann, Jacquier and Gonon (2026), equations
(1)-(16), and the SVM LogSV generator. In (x, sigma) the mixed coefficient is
eta L beta sigma**2. Time-zero cash units remove killing and keep x continuous
at a distribution. Exercise is immediate and expiry settlement is ex-dividend.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from stochvolmodels.data.american import AmericanMarket, MarketState, _same_date
from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.lsv import LSVModel
from stochvolmodels.pde_solvers import (
    BoundaryPair1D, BoundarySet2D, Grid1D, PDEDirection, TensorGrid2D,
)
from stochvolmodels.pde_solvers.adi import adi_step
from stochvolmodels.pde_solvers.obstacle_2d import (
    OBSTACLE_ADI, ObstacleStep2D, adi_obstacle_step, project_obstacle,
)
from stochvolmodels.pde_solvers.operators_2d import SplitOperator2D
from stochvolmodels.pde_solvers.tridiagonal import TridiagonalOperator
from stochvolmodels.pricers.american_local_vol import Exercise, PricingError, _payoff
from stochvolmodels.pricers.logsv_pde_pricer import LogSvPdePricer


@dataclass(frozen=True, slots=True)
class LSVExerciseStep:
    """Mask on (x, sigma), all x interfaces per sigma and absolute step errors.

    One pair of directional sweeps counts as a single step. Event projections
    have zero iterations and no implicit residual. The split residual is the
    minimum-map complementarity error in time-zero currency.
    """

    time: float
    pre_dividend: bool
    active: NDArray[np.bool_]
    boundaries: tuple[tuple[float, ...], ...]
    iterations: int
    residual: float
    negative_slack: float
    continuation_error: float
    negative_multiplier: float
    complementarity: float
    implicit_residual: float | None
    max_multiplier: float


@dataclass(frozen=True, slots=True)
class AmericanLSVPrice:
    """Paired time-zero PVs per share, signed raw premium and exercise diagnostics.

    The European field is the shifted forward-density reference. The reported
    American price adds the raw premium and respects intrinsic when exercise
    is possible today. iv_defined requires positive time and shifted strike.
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
    steps: tuple[LSVExerciseStep, ...]
    grid: TensorGrid2D | None

    @property
    def floor_adjustment(self) -> float:
        """Return the increase due to the immediate-exercise floor."""
        return self.american - (self.european + self.premium)


@dataclass(frozen=True, slots=True)
class _Interval:
    """A fixed generator between two exact economic or model times."""

    start: float
    end: float
    count: int
    operator: SplitOperator2D


def _operator(model: LSVModel, grid: TensorGrid2D, t: float) -> SplitOperator2D:
    """Close the volatility endpoints with their one-sided inward drift.

    At zero only kappa1 theta times the right derivative survives. At the
    upper truncation assume zero curvature and use the left derivative.
    All volatility lines share the same dynamics and zero discount.
    """
    c = model.evaluate(t, grid)
    b = BoundaryPair1D.natural()
    op = SplitOperator2D.build(grid, c, BoundarySet2D(b, b))
    line = op.y_lines[0]
    a = line.backward
    lower, diag, upper = a.lower.copy(), a.diagonal.copy(), a.upper.copy()
    upper[0] = c.drift_y[0, 0] / grid.y.spacings[0]
    lower[-1] = -c.drift_y[0, -1] / grid.y.spacings[-1]
    diag[0], diag[-1] = -upper[0], -lower[-1]
    w = grid.y.quadrature_weights
    line = replace(
        line, backward=TridiagonalOperator(lower, diag, upper),
        forward=TridiagonalOperator(upper * w[:-1] / w[1:], diag, lower * w[1:] / w[:-1]),
    )
    closed = replace(op, y_lines=(line,) * grid.x.size)
    # Only the pure sigma bands changed. Retain the packed mixed derivatives
    # while allowing the directional solver to factor the new bands afresh.
    closed._mixed_derivatives.update(op._mixed_derivatives)
    return closed


def _schedule(
    market: AmericanMarket, model: LSVModel, ttm: float,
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
    for t in (*market.rates.times, *market.income.times, *model.time_knots):
        if 0 < t < ttm:
            insert(float(t))
    return tuple(sorted(knots)), events, specified


def _record(
    t: float, grid: TensorGrid2D, step: ObstacleStep2D | None, payoff: np.ndarray | None,
    *, pre_dividend: bool = False,
) -> LSVExerciseStep:
    """Retain disjoint exercise regions and distinguish event projections."""
    if step is None:
        mask = np.zeros(grid.shape, dtype=bool)
    else:
        mask = step.active & (payoff > 0.)
    mask.setflags(write=False)
    mid = .5 * (grid.x.nodes[1:] + grid.x.nodes[:-1])
    edges = tuple(tuple(mid[col[1:] != col[:-1]]) for col in mask.T)
    if step is None:
        return LSVExerciseStep(t, False, mask, edges, 1, 0., 0., 0., 0., 0., None, 0.)
    return LSVExerciseStep(
        t, pre_dividend, mask, edges, int(step.implicit_residual is not None),
        step.complementarity, step.negative_slack, step.continuation_error,
        step.negative_multiplier, step.complementarity, step.implicit_residual,
        float(step.multiplier.max()),
    )


def _references(
    state: MarketState, model: LSVModel, grid: TensorGrid2D, ttm: float, density: float,
    strikes: np.ndarray, sides: np.ndarray,
) -> np.ndarray:
    """Project all positive shifted strikes from one European law at expiry."""
    k = strikes - state.floor
    valid = k > 0.
    values = np.where(sides == "C", state.discount * (state.forward - strikes), 0.)
    if valid.any():
        chain = OptionChain(
            ttms=np.array([ttm]), forwards=np.array([state.pure_forward]),
            strikes_ttms=[k[valid]], optiontypes_ttms=[sides[valid]], ids=None,
            discfactors=np.array([state.discount]),
        )
        times = model.time_knots
        spans = np.diff(np.r_[0., times[(times > 0.) & (times < ttm)], ttm])
        count = max(1, int(np.ceil(density * spans.max() - 1e-12)))
        pricer = LogSvPdePricer(
            grid=grid, steps_per_interval=count, adi=OBSTACLE_ADI, quadratic_start=False,
        )
        values[valid] = pricer.price_chain(chain, model)[0]
    return values


def _check_model(model: LSVModel) -> None:
    """LSVModel enforces the continuous H=0.5 kernel at construction."""
    if not isinstance(model, LSVModel):
        raise TypeError("supply a money-market LSVModel")
    jump = model.jump
    if jump is not None and jump.intensity > 0. and jump.jump_size != 0.:
        raise ValueError("active jumps are unsupported for American LSV")


@dataclass(frozen=True, slots=True)
class AmericanLSVPricer:
    """Price a supplied LSV model using a paired HV-IT backward solve.

    Parameters
    ----------
    x_nodes, sigma_nodes : int
        Tensor dimensions with an odd number of pure-stock log nodes.
    steps_per_year : int
        Annual time density with at least 64 intervals per positive expiry.
    x_width : float
        Half-width in units of the integrated maximum loading times the
        larger of the initial and long-run volatility.
    sigma_width : float
        Upper volatility endpoint in multiples of the larger volatility.
    """

    x_nodes: int = 101
    sigma_nodes: int = 41
    steps_per_year: int = 64
    x_width: float = 7.
    sigma_width: float = 6.

    def __post_init__(self) -> None:
        """Require finite domains and an interior initial state."""
        for n in (self.x_nodes, self.sigma_nodes, self.steps_per_year):
            if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
                raise ValueError("use positive integer mesh counts")
        if min(self.x_nodes, self.sigma_nodes) < 5 or self.x_nodes % 2 == 0:
            raise ValueError("use at least five nodes per axis and an odd x count")
        if not (0. < self.x_width < np.inf and 1. < self.sigma_width < np.inf):
            raise ValueError("require finite x_width > 0 and sigma_width > 1")

    def grid(self, model: LSVModel, ttm: float) -> TensorGrid2D:
        """Construct two sinh meshes passing exactly through (0, sigma0)."""
        _check_model(model)
        if not 0. < ttm < np.inf:
            raise ValueError("the grid requires a positive finite maturity")
        times = model.time_knots
        knots = np.r_[0., times[(times > 0.) & (times < ttm)], ttm]
        total = 0.
        for start, end in zip(knots, knots[1:]):
            model.validate_mma(end)
            total += (end - start) * model.max_return_loading(end)**2
        params = model.dynamics.params
        s = params.sigma0
        scale = max(s, params.theta)
        sd = max(scale * np.sqrt(total), 1e-5)
        bound = self.x_width * sd
        x = Grid1D.concentrated(-bound, bound, self.x_nodes, 0., .6 * sd).nodes.copy()
        x[self.x_nodes // 2] = 0.
        top = self.sigma_width * scale
        width = .25 * s
        left, right = np.arcsinh(np.array([s, top - s]) / width)
        n = self.sigma_nodes - 1
        i = int(np.clip(np.rint(n * left / (left + right)), 1, n - 1))
        z = np.r_[np.linspace(-left, 0., i + 1), np.linspace(0., right, n - i + 1)[1:]]
        sigma = s + width * np.sinh(z)
        sigma[0], sigma[i], sigma[-1] = 0., s, top
        return TensorGrid2D(Grid1D(x), Grid1D(sigma))

    def price(
        self, market: AmericanMarket, model: LSVModel, ttm: float, strike: float,
        optiontype: str, *, exercise: Exercise = Exercise.AMERICAN,
        exercise_times: Sequence[float] = (), quote_id: str | None = None,
        diagnostics: bool = False,
    ) -> AmericanLSVPrice:
        """Return the paired valuation of a single call or put. See price_slice."""
        return self.price_slice(
            market, model, ttm, [strike], [optiontype], exercise=exercise,
            exercise_times=exercise_times, quote_ids=[quote_id], diagnostics=diagnostics,
        )[0]

    def price_slice(
        self, market: AmericanMarket, model: LSVModel, ttm: float,
        strikes: ArrayLike, optiontypes: Sequence[str], *,
        exercise: Exercise = Exercise.AMERICAN, exercise_times: Sequence[float] = (),
        quote_ids: Sequence[str | None] | None = None, diagnostics: bool = False,
    ) -> tuple[AmericanLSVPrice, ...]:
        """Price one expiry in input order with one reference European projection.

        Parameters
        ----------
        market : AmericanMarket
            Curves and full payment horizon, including dividends after expiry.
        model : LSVModel
            Markovian LogSV with supplied leverage and backbone, without active jumps.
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
        _check_model(model)
        # Use the event's exact year fraction for both the terminal forward
        # and the calendar. Do this before excluding payments after expiry.
        if np.isfinite(ttm) and ttm > 0:
            ttm = next((d.time for d in market.dividends if _same_date(ttm, d.time)), ttm)
        if not 0 <= ttm <= market.horizon:
            raise ValueError("maturity must lie within the market horizon")
        k = np.asarray(strikes, dtype=float)
        sides = np.asarray(optiontypes)
        if k.ndim != 1 or not k.size or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("supply a non-empty vector of positive finite strikes")
        if sides.shape != k.shape or not np.isin(sides, ["C", "P"]).all():
            raise ValueError("supply one C or P code per strike")
        ids = tuple(quote_ids) if quote_ids is not None else (None,) * k.size
        if len(ids) != k.size:
            raise ValueError("supply one identifier per strike")
        knots, events, specified = _schedule(market, model, ttm, exercise, exercise_times)
        if ttm == 0:
            intrinsic = np.maximum(0., np.where(sides == "C", 1., -1.) * (market.spot - k))
            return tuple(
                AmericanLSVPrice(name, "ok", v, v, v, v, 0., False, False, (), None)
                for name, v in zip(ids, intrinsic, strict=True)
            )

        state = market.at(ttm)
        grid = self.grid(model, ttm)
        density = max(self.steps_per_year, 64. / ttm)
        refs = _references(state, model, grid, ttm, density, k, sides)
        intervals = []
        operators = {}
        for start, end in zip(knots, knots[1:]):
            mid = .5 * (start + end)
            bucket = np.searchsorted(model.time_knots, mid)
            if bucket not in operators:
                operators[bucket] = _operator(model, grid, mid)
            count = max(1, int(np.ceil(density * (end - start) - 1e-12)))
            intervals.append(_Interval(start, end, count, operators[bucket]))
        centre = self.x_nodes // 2, int(np.searchsorted(grid.y.nodes, model.dynamics.params.sigma0))
        results = []
        immediate = exercise is Exercise.AMERICAN or 0. in specified
        for quote, strike, side, ref in zip(ids, k, sides, refs, strict=True):
            sign = 1 if side == "C" else -1
            try:
                raw, linear, steps = self._rollback(
                    market, grid, intervals, events, specified, strike,
                    sign, exercise, diagnostics, centre,
                )
                if not np.isfinite([raw, linear, ref]).all():
                    raise FloatingPointError("non-finite price")
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                raise PricingError(
                    f"{quote=} {strike=} {ttm=} {side=} {grid.x.bounds=} {grid.y.bounds=} "
                    f"{self} {exercise=} {market=} {model=}: {error}"
                ) from error
            premium = raw - linear
            price = ref + premium
            if immediate:
                price = max(price, sign * (market.spot - strike), 0.)
            results.append(AmericanLSVPrice(
                quote, "ok", price, ref, raw, linear, premium,
                bool(strike > state.floor), ttm in events, steps, grid if diagnostics else None,
            ))
        return tuple(results)

    def _rollback(
        self, market: AmericanMarket, grid: TensorGrid2D, intervals: list[_Interval],
        events: set[float], specified: set[float], strike: float, sign: int,
        exercise: Exercise, diagnostics: bool, centre: tuple[int, int],
    ) -> tuple[float, float, tuple[LSVExerciseStep, ...]]:
        """Propagate the paired PVs at fixed x and reset at exercise events."""
        levels = np.exp(grid.x_mesh)
        expiry = intervals[-1].end
        european = _payoff(market.at(expiry), levels, strike, sign)
        american = european
        source = None
        history = []
        continuous = exercise is Exercise.AMERICAN

        def project(t: float, values: np.ndarray) -> ObstacleStep2D:
            """Compare continuation with the left-limit exercise value."""
            g = _payoff(market.at(t, left=t in events), levels, strike, sign)
            event = project_obstacle(values, g)
            if diagnostics:
                history.append(_record(t, grid, event, g, pre_dividend=t in events))
            return event

        if expiry in events and (continuous or expiry in specified):
            american = project(expiry, american).values

        for interval in reversed(intervals):
            op = interval.operator
            h = (interval.end - interval.start) / interval.count
            for i in reversed(range(interval.count)):
                t = interval.start + i * h
                same = american is european
                european = adi_step(op, european, PDEDirection.BACKWARD, h, OBSTACLE_ADI)
                step = g = None
                if continuous:
                    g = _payoff(market.at(t), levels, strike, sign)
                    step = adi_obstacle_step(op, american, g, h, multiplier=source)
                    american, source = step.values, step.multiplier
                elif same:
                    american = european
                else:
                    american = adi_step(op, american, PDEDirection.BACKWARD, h, OBSTACLE_ADI)
                if diagnostics:
                    history.append(_record(t, grid, step, g))
                if (continuous and t in events) or t in specified:
                    event = project(t, american)
                    american, source = event.values, event.multiplier
        return float(american[centre]), float(european[centre]), tuple(history)
