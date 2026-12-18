"""Coupled Monte Carlo paths under the money-market measure (Q_MMA).

Supply observation times in years starting at zero. Each interval gets its
own base grid. Refinement bisects its steps while preserving the parent
innovations. Keep the seed, observation partition, base frequency, group
count and block size fixed when comparing two levels.

Dynamics converts each family's internal state into variance and volatility.
A step returns the next state, log increment, residual variance and integrated
variance increment. Omitting the residual normal gives the conditional log
mean increment. Residual variance can differ from total variance area.

One antithetic pair counts as one independent group. Estimate uncertainty
from group averages. Refine time separately to measure discretisation error.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from stochvolmodels.data.model_paths import ModelPaths
from stochvolmodels.models.logsv import _positive_float
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig, _normals
from stochvolmodels.utils.funcs import set_time_grid

if TYPE_CHECKING:
    from typing import TypeVar

    from stochvolmodels.models.exp_ou.params import ExpOUParams
    from stochvolmodels.models.garch_diffusion.params import GarchDiffusionParams
    from stochvolmodels.models.gaussian_vol.params import GaussianVolParams
    from stochvolmodels.models.logsv.params import LogSvParams

    _OU = TypeVar("_OU", GaussianVolParams, ExpOUParams)
    _Log = TypeVar("_Log", GarchDiffusionParams, LogSvParams)

# A prepared step returns state, log increment, residual variance and variance area.
# A missing orthogonal shock requests the conditional mean instead of the increment.
Step = Callable[
    [np.ndarray, np.ndarray, np.ndarray | None, int],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class Dynamics:
    """Bind a family's internal coordinate and its joint step once per simulation."""

    scheme: str
    initial: float
    levels: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    prepare: Callable[[float, float, int], Step]
    ou_speed: float = 0.0


def split_weights(speed: float, h: float) -> tuple[float, float]:
    """Couple two half-step innovations to a full-step factor shock.

    Parameters
    ----------
    speed : float
        OU mean reversion per year. Use zero for Brownian increments.
    h : float
        Parent step length in years.

    Returns
    -------
    tuple of float
        Earlier and later weights with unit sum of squares.
    """
    a = np.exp(-0.5 * speed * h)
    norm = np.hypot(a, 1.0)
    return a / norm, 1.0 / norm


def _shocks(streams, weights, size, antithetic, level=0, parent=None):
    """Visit leaves left to right, keeping only the outstanding sibling at each level."""
    rng = streams[level]
    z = _normals(rng, size, antithetic)
    u = _normals(rng, size, antithetic)
    if parent is not None:
        w1, w2 = weights[level - 1]
        p, q = parent
        # Draw one independent split per parent, including the reserved residual.
        children = ((w1*p + w2*z, (q+u)/np.sqrt(2.0)),
                    (w2*p - w1*z, (q-u)/np.sqrt(2.0)))
    else:
        children = ((z, u),)
    if level == len(weights):
        yield from children
    else:
        for pair in children:
            yield from _shocks(streams, weights, size, antithetic, level + 1, pair)


def ou_coefficients(kappa: float, rho: float, h: float) -> tuple[float, float, float]:
    """Compute the exact Ornstein–Uhlenbeck (OU) innovation coefficients.

    Parameters
    ----------
    kappa : float
        Reversion rate per year.
    rho : float
        Instantaneous return and factor correlation.
    h : float
        Time step in years.

    Returns
    -------
    tuple of float
        One minus the decay, integrated squared kernel and correlation of
        the normalised factor innovation with the return Brownian increment.
    """
    kh = kappa*h
    if kh == 0:
        return 0.0, h, rho
    # Squaring the normalized leverage integral gives 2*tanh(kh/2)/(kh).
    r = rho * np.sqrt(2*np.tanh(0.5*kh)/kh)
    return -np.expm1(-kh), -np.expm1(-2*kh) / (2*kappa), r


@njit(cache=False)
def _ou_step(y, z, u, center, loss, scale, h, r, exponential, deterministic_area):
    """Exact OU endpoint with predictable leverage and trapezoidal residual variance."""
    end = np.empty_like(y)
    dx = np.empty_like(y)
    b = np.empty_like(y)
    area = np.empty_like(y)
    for j in range(y.size):
        end[j] = y[j] + loss*(center-y[j]) + scale*z[j]
        if deterministic_area >= 0:
            area[j] = b[j] = deterministic_area
            dx[j] = -0.5*deterministic_area
        else:
            s = np.exp(y[j]) if exponential else y[j]
            t = np.exp(end[j]) if exponential else end[j]
            if exponential and (t == 0.0 or not np.isfinite(t)):
                raise FloatingPointError("unrepresentable ExpOU volatility")
            area[j] = 0.5*h*(s*s+t*t)
            b[j] = (1-r*r)*area[j]
            loading = r*s*np.sqrt(h)
            dx[j] = loading*z[j] - 0.5*(loading*loading+b[j])
        if u is not None:
            dx[j] += np.sqrt(b[j])*u[j]
    return end, dx, b, area


def ou_dynamics(
    p: _OU, center: float, exponential: bool, scheme: str,
    deterministic_variance: Callable[[_OU, np.ndarray], np.ndarray | None],
) -> Dynamics:
    """Bind an OU transition to a signed or exponential asset loading.

    Parameters
    ----------
    p : GaussianVolParams or ExpOUParams
        Validated volatility parameters.
    center : float
        Long-run level of the simulated OU state.
    exponential : bool
        True for log volatility. False retains the signed loading.
    scheme : str
        Scheme identifier recorded with the paths.
    deterministic_variance : callable
        Cumulative variance curve for zero factor noise.

    Returns
    -------
    Dynamics
        Exact OU endpoints with a predictable leverage loading and
        trapezoidal variance area when the factor is stochastic.
    """
    initial = np.log(p.sigma0) if exponential else p.sigma0

    def levels(state):
        """Expose signed sigma even on paths crossing zero."""
        sigma = np.exp(state) if exponential else state
        return sigma*sigma, sigma

    def prepare(start, h, count):
        """Compute deterministic areas once per grid, independently of the path count."""
        loss, q, r = ou_coefficients(p.kappa, p.rho, h)
        scale = p.volvol*np.sqrt(q)
        areas = None
        if p.volvol == 0:
            times = start + h*np.arange(count+1)
            areas = np.diff(deterministic_variance(p, times))
            if not np.all(np.isfinite(areas) & (areas >= 0)):
                raise FloatingPointError("invalid deterministic OU area")

        def step(state, z, u, index):
            """Advance one group of states with the supplied factor and residual draws."""
            area = -1.0 if areas is None else areas[index]
            return _ou_step(state, z, u, center, loss, scale, h, r, exponential, area)

        return step

    return Dynamics(scheme, initial, levels, prepare, p.kappa)


def deterministic_step(
    times: np.ndarray, endpoints: np.ndarray, integrated: np.ndarray
) -> Step:
    """Prepare increments along a deterministic state trajectory.

    Parameters
    ----------
    times : np.ndarray
        Grid times in years, including the initial point.
    endpoints : np.ndarray
        Internal state at each grid point.
    integrated : np.ndarray
        Cumulative variance on the same grid.

    Returns
    -------
    Step
        Transition with the full return variance in the residual shock.
    """
    areas = np.diff(integrated)
    if (not np.isfinite(endpoints).all() or not np.isfinite(areas).all()
            or np.any(areas < 0)):
        raise FloatingPointError(f"invalid deterministic trajectory on {times[0]} to {times[-1]}")

    def step(state, z, u, index):
        """With no factor shock the full return variance is orthogonal."""
        area = np.full_like(state, areas[index])
        dx = -0.5*area
        if u is not None:
            dx += np.sqrt(area)*u
        return np.full_like(state, endpoints[index+1]), dx, area, area

    return step


@njit(cache=False, inline="always")
def _positive_return(s, t, h, rho, z):
    """Condition on the factor innovation, keeping the signed leverage predictable."""
    area = 0.5*h*(s*s+t*t)
    b = (1-rho*rho)*area
    loading = rho*s*np.sqrt(h)
    return loading*z - 0.5*(loading*loading+b), b, area


@njit(cache=False)
def _log_equation(x, c, a, d):
    """Evaluate the monotone BEM residual and derivative, including one-sided drifts."""
    left = a*np.exp(-x) if a else 0.0
    right = d*np.exp(x) if d else 0.0
    return (x-c) + (right-left), 1.0 + left + right


_LOG_ITERATIONS = 64
_LOG_TOL = 1e-12


@njit(cache=False)
def _solve_log(c, a, d, limit=_LOG_ITERATIONS):
    """Return root, iteration count and signed residual of x - a exp(-x) + d exp(x) = c.

    On the negative half-line the root is above both c-d and log(a/(d-c)).
    On the positive half-line it is below both c+a and log((c+a)/d).
    Omit a logarithmic bound when its coefficient vanishes. A sign check
    precedes Newton iteration. Callers must reject a nonfinite or large residual.
    """
    if not (np.isfinite(c) and np.isfinite(a) and np.isfinite(d)) or a < 0 or d < 0:
        return np.nan, 0, np.nan
    f0 = (d-a)-c
    if f0 == 0.0:
        return 0.0, 0, 0.0
    if f0 > 0:
        lo, hi = c-d, 0.0
        if a > 0:
            lo = max(lo, np.log(a)-np.log(d-c))
        flo, _ = _log_equation(lo, c, a, d)
        fhi = f0
    else:
        lo, hi = 0.0, c+a
        if d > 0:
            hi = min(hi, np.log(c+a)-np.log(d))
        flo = f0
        fhi, _ = _log_equation(hi, c, a, d)
    if not (np.isfinite(flo) and np.isfinite(fhi) and flo <= _LOG_TOL and fhi >= -_LOG_TOL):
        return np.nan, 0, np.nan

    x = min(max(c, lo), hi)
    residual = np.nan
    for i in range(1, limit+1):
        residual, derivative = _log_equation(x, c, a, d)
        if not (np.isfinite(residual) and np.isfinite(derivative)):
            return x, i, np.nan
        if abs(residual) <= 1e-14 or i == limit:
            return x, i, residual
        if residual < 0:
            lo = x
        else:
            hi = x
        proposal = x - residual/derivative
        if proposal == x and abs(residual) <= _LOG_TOL:
            return x, i, residual
        x = proposal if lo < proposal < hi else 0.5*(lo+hi)
    return x, 0, residual


@njit(cache=False)
def _log_step(y, z, u, h, a, d, drift, scale, rho, power, limit):
    """Perform log-BEM in volatility or variance. Never continue past a failed path."""
    end = np.empty_like(y)
    dx = np.empty_like(y)
    b = np.empty_like(y)
    area = np.empty_like(y)
    for j in range(y.size):
        c = y[j]+drift+scale*z[j]
        x, iterations, residual = _solve_log(c, a, d, limit)
        if not np.isfinite(residual) or abs(residual) > _LOG_TOL:
            raise FloatingPointError("log-BEM solve", j, residual, iterations)
        end[j] = x
        s, t = np.exp(power*y[j]), np.exp(power*x)
        dx[j], b[j], area[j] = _positive_return(s, t, h, rho, z[j])
        if u is not None:
            dx[j] += np.sqrt(b[j])*u[j]
        if not (s > 0 and t > 0 and np.isfinite(dx[j]) and np.isfinite(area[j])):
            raise FloatingPointError("log-BEM transition", j, residual, iterations)
    return end, dx, b, area


def log_dynamics(
    p: _Log, scheme: str, initial: float, k1: float, k2: float, eta: float,
    rho: float, power: float,
    deterministic_variance: Callable[[_Log, np.ndarray], np.ndarray | None],
) -> Dynamics:
    """Bind a drift-implicit step for the logarithm of a positive level S.

    Parameters
    ----------
    p : LogSvParams or GarchDiffusionParams
        Native parameters with target level theta.
    scheme : str
        Identifier recorded with the paths.
    initial : float
        Positive initial S in levels.
    k1, k2 : float
        Reversion speed is k1 + k2 S per year.
    eta, rho : float
        Total log-state noise and its correlation with the return shock.
    power : float
        Volatility equals S raised to this power. Use 1 for LogSV or
        0.5 for GARCH variance.
    deterministic_variance : callable
        Cumulative variance curve used when eta is zero.

    Returns
    -------
    Dynamics
        Log-state transition and conversion to variance and volatility.
    """
    def levels(state):
        """Convert internal log levels to annualized variance and volatility."""
        sigma = np.exp(power*state)
        return sigma*sigma, sigma

    def prepare(start, h, count):
        """Bind the constant coefficients of each equal-step interval."""
        if eta == 0:
            times = start+h*np.arange(count+1)
            speed = k1+k2*p.theta
            decay = np.exp(-speed*times)
            integral = -np.expm1(-speed*times)/speed if speed else times
            weight = (k1+k2*initial)*integral
            path = (initial*decay+p.theta*weight)/(decay+weight)
            return deterministic_step(times, np.log(path), deterministic_variance(p, times))
        a, d = h*k1*p.theta, h*k2
        drift = h*(k2*p.theta-k1-0.5*eta**2)
        scale = eta*np.sqrt(h)

        def step(state, z, u, index):
            """Identify the failing local path and time before propagating a solver error."""
            try:
                return _log_step(state, z, u, h, a, d, drift, scale, rho, power, _LOG_ITERATIONS)
            except FloatingPointError as exc:
                reason, path, residual, iterations = exc.args
                raise FloatingPointError(
                    f"{scheme} {reason} failed at interval start={start}, step={index}, "
                    f"dt={h}, path={path}, residual={residual}, iterations={iterations}, "
                    f"params={p!r}"
                ) from exc

        return step

    return Dynamics(scheme, np.log(initial), levels, prepare)


@dataclass(frozen=True)
class _Interval:
    """A base step, its coupling tree and a precomputed transition on the leaf grid."""

    parents: int
    dt: float
    weights: tuple[tuple[float, float], ...]
    step: Step


def _intervals(times, config, dynamics, refinement):
    """Follow the legacy per-interval rule, then bisect exactly at each level."""
    for start, duration in zip(times[:-1], np.diff(times), strict=True):
        parents, dt, _ = set_time_grid(float(duration), int(config.steps_per_year))
        h = dt / (1 << refinement)
        if h <= 0:
            raise ValueError("time step underflows at requested refinement")
        weights = tuple(split_weights(dynamics.ou_speed, dt / (1 << level))
                        for level in range(refinement))
        step = dynamics.prepare(start, h, parents << refinement)
        yield _Interval(parents, h, weights, step)


class Simulation:
    """Plan independent blocks and their coupled time grids before drawing shocks.

    Parameters
    ----------
    dynamics : Dynamics
        Bound family transition and state conversion.
    observation_times : np.ndarray
        Strictly increasing times in years starting at zero.
    config : LSVMonteCarloConfig
        Path count, base steps per year, seed and antithetic convention.
    spot0 : float
        Positive initial zero-drift asset level.
    measure : str
        Only Q_MMA is supported.
    groups_per_block : int
        Maximum independent groups per block.
    refinement : int
        Number of bisections of each base step, from zero to eight.
    terminal_only : bool
        Store only initial and final path states while preserving the grid.
    """

    def __init__(
        self, dynamics: Dynamics, observation_times: np.ndarray, config: LSVMonteCarloConfig,
        *, spot0: float, measure: str, groups_per_block: int, refinement: int, terminal_only: bool,
    ) -> None:
        """Validate the full request and freeze its grid before any random draws."""
        if measure != "Q_MMA":
            raise ValueError("one-factor simulation supports only Q_MMA")
        if not isinstance(config, LSVMonteCarloConfig):
            raise TypeError("expected LSVMonteCarloConfig")
        if type(groups_per_block) is not int or groups_per_block < 1:
            raise ValueError("groups_per_block must be a positive integer")
        if type(refinement) is not int or not 0 <= refinement <= 8:
            raise ValueError("refinement must be an integer from 0 to 8")
        if type(terminal_only) is not bool:
            raise TypeError("terminal_only must be boolean")
        times = np.asarray(observation_times)
        if times.dtype.kind not in "iuf" or times.ndim != 1 or not times.size:
            raise ValueError("expected a nonempty vector of real observation times")
        times = times.astype(float, copy=True)
        if times[0] != 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("finite observation times must strictly increase from zero")
        self.spot = _positive_float(spot0, "spot0")
        self.dynamics = dynamics
        self.config = config
        self.refinement = refinement
        self.group_size = 2 if config.antithetic else 1
        self.groups = int(config.paths) // self.group_size
        self.block_size = groups_per_block
        self.blocks = (self.groups + groups_per_block - 1) // groups_per_block
        self.intervals = tuple(_intervals(times, config, dynamics, refinement))
        self.partition = tuple(times.tolist())
        self.times = times[[0, -1]] if terminal_only and len(times) > 1 else times
        self.times.setflags(write=False)
        # The identity describes the common draws. Refinement and storage do not alter it.
        identity = ("sv_v1", int(config.seed), self.partition, int(config.steps_per_year),
                    self.groups, self.group_size, groups_per_block)
        self.stream_id = sha256(repr(identity).encode("ascii")).hexdigest()

    def _streams(self, block_id):
        """Address a logical block identically in path and European modes."""
        if type(block_id) is not int or not 0 <= block_id < self.blocks:
            raise ValueError("block_id outside simulation")
        first = block_id * self.block_size
        groups = min(self.block_size, self.groups - first)
        ids = first + np.tile(np.arange(groups), self.group_size)
        cfg = self.config
        streams = [
            np.random.default_rng(np.random.SeedSequence(int(cfg.seed), spawn_key=(block_id, lvl)))
            for lvl in range(self.refinement+1)
        ]
        return ids, streams

    def expiries(
        self, block_id: int, *, conditional: bool = True, paired_direct: bool = False,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Stream snapshots at time zero and each observation in the full partition.

        Parameters
        ----------
        block_id : int
            Zero-based logical block number.
        conditional : bool
            Integrate out the independent normal when true.
        paired_direct : bool
            Also reconstruct the direct return on the same conditional draws.

        Yields
        ------
        tuple of np.ndarray
            Conditional log mean, residual variance, direct log return,
            instantaneous variance and group IDs, all by path. The direct
            return stays zero in conditional-only mode. The first two
            arrays stay zero in direct-only mode.
        """
        ids, streams = self._streams(block_id)
        n = ids.size
        y = np.full(n, self.dynamics.initial, dtype=float)
        m, b, x = np.zeros(n), np.zeros(n), np.zeros(n)
        yield m.copy(), b.copy(), x.copy(), self.dynamics.levels(y)[0], ids
        for interval in self.intervals:
            index = 0
            for _ in range(interval.parents):
                for z, u in _shocks(streams, interval.weights, n, self.config.antithetic):
                    try:
                        y, dx, v, _ = interval.step(y, z, None if conditional else u, index)
                    except FloatingPointError as exc:
                        raise FloatingPointError(f"block={block_id}, {exc}") from exc
                    if conditional:
                        m += dx
                        b += v
                        if paired_direct:
                            x += dx + np.sqrt(v)*u
                    else:
                        x += dx
                    index += 1
            var = self.dynamics.levels(y)[0]
            if (not np.all(np.isfinite(m) & np.isfinite(b) & np.isfinite(x) & np.isfinite(var))
                    or np.any(b < 0) or np.any(var < 0)):
                raise FloatingPointError(
                    f"invalid {self.dynamics.scheme} expiry in block {block_id}"
                )
            yield m.copy(), b.copy(), x.copy(), var, ids

    def block(self, block_id: int) -> ModelPaths:
        """Simulate one block independently of scheduling order.

        Parameters
        ----------
        block_id : int
            Zero-based logical block number.

        Returns
        -------
        ModelPaths
            Asset levels and factor states with absolute group IDs in provenance.
        """
        ids, streams = self._streams(block_id)
        size = ids.size
        cfg = self.config
        x, integrated = np.zeros(size), np.zeros(size)
        y = np.full(size, self.dynamics.initial, dtype=float)
        data = np.empty((3, size, self.times.size))
        data[:, :, 0] = x, y, integrated
        with np.errstate(over="raise", invalid="raise"):
            for j, interval in enumerate(self.intervals, 1):
                index = 0
                for _ in range(interval.parents):
                    for z, u in _shocks(streams, interval.weights, size, cfg.antithetic):
                        try:
                            y, dx, _, area = interval.step(y, z, u, index)
                        except FloatingPointError as exc:
                            raise FloatingPointError(f"block={block_id}, {exc}") from exc
                        x += dx
                        integrated += area
                        index += 1
                if self.times.size > 2 or j == len(self.intervals):
                    data[:, :, min(j, self.times.size-1)] = x, y, integrated
            returns, state, qvar = data
            variance, sigma = self.dynamics.levels(state)
            assets = self.spot * np.exp(returns[:, :, None])
        if (not np.isfinite(data).all() or not np.all(np.isfinite(assets) & (assets > 0))
                or not np.all(np.isfinite(variance) & (variance >= 0))
                or np.any(np.diff(qvar, axis=1) < 0)):
            raise FloatingPointError(f"invalid {self.dynamics.scheme} paths in block {block_id}")
        return self._paths(assets, returns, variance, sigma, qvar, ids, block_id)

    def _paths(self, assets, returns, variance, sigma, qvar, ids, block_id):
        """Use the same units and state names as the existing Heston adapter."""
        states = {"log_zero_drift_return": returns, "variance": variance,
                  "sigma": sigma, "quadratic_variance": qvar}
        for a in (assets, ids, *states.values()):
            a.setflags(write=False)
        return ModelPaths(
            observation_times=self.times, assets=assets, asset_ids=("zero_drift_price",),
            sampling_measure="Q_MMA", target_measure="Q_MMA", numeraire="money_market_account",
            scheme=self.dynamics.scheme, states=states,
            state_units={"log_zero_drift_return": "log return", "variance": "annualized variance",
                         "sigma": "annualized volatility",
                         "quadratic_variance": "integrated variance"},
            provenance={
                "scheme": self.dynamics.scheme, "seed": int(self.config.seed),
                "generator": "numpy.random.default_rng", "bit_generator": "PCG64",
                "numpy_version": np.__version__, "stream_id": self.stream_id,
                "draw_ordering": "per_parent_factor_then_orthogonal_split_by_level",
                "normal_convention": "standard_normals", "refinement": self.refinement,
                "steps_per_year": int(self.config.steps_per_year),
                "interval_step_counts": tuple(i.parents << self.refinement for i in self.intervals),
                "interval_dts": tuple(i.dt for i in self.intervals),
                "observation_partition": self.partition, "block_id": block_id,
                "groups_per_block": self.block_size, "group_size": self.group_size,
                "antithetic": self.config.antithetic, "independent_group_ids": ids,
            },
            diagnostics={"failed_path_count": 0, "qvar_decrease_count": 0},
        )

    def iter_blocks(self) -> Iterator[ModelPaths]:
        """Stream complete groups in logical block order.

        Yields
        ------
        ModelPaths
            One block per iteration, with a possibly shorter final block.
        """
        for block_id in range(self.blocks):
            yield self.block(block_id)

    def paths(self) -> ModelPaths:
        """Collect all paths in logical block order.

        Returns
        -------
        ModelPaths
            Read-only asset and state arrays with the requested observation grid.
        """
        if self.blocks == 1:
            return self.block(0)
        n = int(self.config.paths)
        assets = np.empty((n, self.times.size, 1))
        ids = np.empty(n, dtype=np.int64)
        states = np.empty((4, n, self.times.size))
        for block in self.iter_blocks():
            first = block.provenance["block_id"] * self.block_size * self.group_size
            rows = slice(first, first+len(block.assets))
            assets[rows] = block.assets
            ids[rows] = block.provenance["independent_group_ids"]
            for i, key in enumerate(("log_zero_drift_return", "variance", "sigma",
                                     "quadratic_variance")):
                states[i, rows] = block.states[key]
        return self._paths(assets, *states, ids, tuple(range(self.blocks)))
