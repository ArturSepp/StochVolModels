"""European pricing, simulation and calibration under the money-market measure.

OneFactorSVPricer accepts ordinary calls and puts with a forward F and a
discount factor D for each maturity in years. Supply annualised decimal
volatility or squared volatility for variance fields. Chebyshev pricing
covers all seven specifications. Heston also has an exact transform. LogSV
has the second-order affine expansion and a path-centred expansion of degree
six. Use supported_methods for transform choices and model_mc_price_chain
for an independent simulation estimate.

For log forward return X, the transform is E[exp(-phi X)]. The capped
payoff in Sepp and Rakhmonov (2023), Eq. (5.4), uses the expected value
of min(F exp(X), K). Subtract it from F for a call or K for a put, then
multiply by D. Transform methods share this inversion.

For calibration, fit_chain fixes quote selection and market weights before
optimisation. Inspect the final grid, rejected quotes and active bounds in
SVFitResult. Replay the selected chain using the recorded final settings.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Callable, Mapping

import numpy as np
from numba.typed import List
from scipy.integrate import solve_ivp

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.model import HestonModel
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv import affine_expansion as expansion
from stochvolmodels.models.logsv import path_expansion
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import OneFactorParams, factor_spec, factor_width
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from stochvolmodels.pricers.model_pricer import ModelPricer
from stochvolmodels.utils import _fourier_quadrature as quadrature
from stochvolmodels.utils.config import VariableType
from stochvolmodels.utils.mgf_pricer import _vanilla_slice_with_raw_weights

if TYPE_CHECKING:
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig


class SVMethod(str, Enum):
    """Available one-factor return transform algorithms.

    AFFINE_EXPANSION is the second-order expansion of Sepp and Rakhmonov
    (2023), Eq. (4.24), centred at theta. PATH_EXPANSION uses a degree-six
    polynomial centred on the zero-noise volatility path from sigma0; see
    ``stochvolmodels.models.logsv.path_expansion``.
    """

    CHEBYSHEV = "chebyshev"
    EXACT_TRANSFORM = "exact_transform"
    AFFINE_EXPANSION = "affine_expansion"
    PATH_EXPANSION = "path_expansion"


_COLLOCATION = (SVMethod.CHEBYSHEV,)
_EXPANSIONS = (SVMethod.AFFINE_EXPANSION, SVMethod.PATH_EXPANSION)
_METHODS = {
    HestonParams: _COLLOCATION + (SVMethod.EXACT_TRANSFORM,),
    GaussianVolParams: _COLLOCATION,
    ExpOUParams: _COLLOCATION,
    LogSvParams: _COLLOCATION + _EXPANSIONS,
    GarchDiffusionParams: _COLLOCATION,
    ThreeHalvesParams: _COLLOCATION,
}
_MODULUS_TOL = 1e-10


def _family(params: OneFactorParams) -> type:
    """Return the registered owner, including for subclasses."""
    for owner in type(params).__mro__:
        if owner in _METHODS:
            return owner
    choices = ", ".join(cls.__name__ for cls in _METHODS)
    raise TypeError(f"unsupported parameters {params!r}, expected one of {choices}")


def supported_methods(params: OneFactorParams) -> tuple[SVMethod, ...]:
    """List transform algorithms for a parameter family.

    Parameters
    ----------
    params : OneFactorParams
        The class identifies the family. Parameter validation occurs on resolution.

    Returns
    -------
    tuple of SVMethod
        Chebyshev first, followed by any family-specific alternative.
    """
    return _METHODS[_family(params)]


@dataclass(frozen=True, eq=False)
class SVSettings:
    """Spatial and frequency settings for one pricing call.

    Parameters
    ----------
    grid : ChebyshevGrid, optional
        Starting grid for adaptive collocation or actual grid for fixed replay.
        Other transforms have no spatial grid.
    plan : FourierPlan, optional
        Fixed Gauss–Kronrod panels. Omit for adaptive integration or explicit nodes.
    u, du_weights : np.ndarray, optional
        Increasing nonnegative frequencies and positive **unscaled** du weights.
        Supply both instead of a plan. The arrays are copied and frozen.
    spatial_tol : float
        Maximum change in adaptive Chebyshev prices divided by discounted forward.
        An explicit frequency grid replays once without automatic spatial refinement.
    """

    grid: ChebyshevGrid | None = None
    plan: quadrature.FourierPlan | None = None
    u: np.ndarray | None = None
    du_weights: np.ndarray | None = None
    spatial_tol: float = 2e-6

    def __post_init__(self) -> None:
        if self.grid is not None and not isinstance(self.grid, ChebyshevGrid):
            raise TypeError(f"expected ChebyshevGrid, got {self.grid!r}")
        if self.plan is not None and not isinstance(self.plan, quadrature.FourierPlan):
            raise TypeError(f"expected FourierPlan, got {self.plan!r}")
        if (isinstance(self.spatial_tol, bool)
                or not isinstance(self.spatial_tol, (float, int, np.floating, np.integer))
                or not np.isfinite(self.spatial_tol) or self.spatial_tol <= 0):
            raise ValueError(f"spatial_tol must be finite and positive, got {self.spatial_tol!r}")
        if self.u is None and self.du_weights is None:
            return
        if self.plan is not None or self.u is None or self.du_weights is None:
            raise ValueError("supply either plan or both u and du_weights")
        for name, value in (("u", self.u), ("du_weights", self.du_weights)):
            arr = np.asarray(value)
            if (arr.dtype.kind not in "iuf" or arr.ndim != 1 or not arr.size
                    or not np.isfinite(arr).all()):
                raise ValueError(f"expected a nonempty finite real vector for {name}, got {arr!r}")
            fixed = np.frombuffer(arr.astype(float).tobytes(), dtype=float)
            object.__setattr__(self, name, fixed)
        if self.u.shape != self.du_weights.shape:
            raise ValueError(f"unequal lengths: {self.u.size=}, {self.du_weights.size=}")
        if self.u[0] < 0 or np.any(np.diff(self.u) <= 0) or np.any(self.du_weights <= 0):
            raise ValueError("require strictly increasing nonnegative u and positive du_weights")

    @property
    def fixed(self) -> bool:
        """Return whether pricing must use the exact requested quadrature."""
        return self.plan is not None or self.u is not None


class SVLoss(str, Enum):
    """Residual in IV points or percent of the market midpoint."""

    ABSOLUTE_IV = "absolute_iv"
    RELATIVE_IV = "relative_iv"


class SVMomentPolicy(str, Enum):
    """Optional stationary restriction, separate from pricing admissibility."""

    NONE = "none"
    FINITE_VARIANCE_SECOND_MOMENT = "finite_variance_second_moment"


@dataclass(frozen=True)
class SVFitSpec:
    """Bounded least-squares request with equally weighted expiries.

    For M retained expiries the market weight of a quote is its Black
    vega divided by M times the vega sum for that expiry. Equal strike
    weights use 1/(M times the strike count). The solver multiplies each
    decimal implied volatility difference by 100 times the square root
    of its weight. Relative loss also divides by the market midpoint.

    Parameters
    ----------
    bounds : mapping
        Free coordinate names and finite lower/upper bounds. Omitted fields
        retain their starting values. See the model table in the API guide.
    min_abs_delta : float, optional
        Keep absolute market forward deltas strictly above this threshold.
        The validated study range is above 0.05.
    is_vega_weighted : bool
        Use market Black vegas within each expiry, or equal strike weights.
    loss : SVLoss
        Absolute or relative implied volatility errors.
    moment_policy : SVMomentPolicy
        Optionally require a finite second moment of stationary variance.
    moment_margin : float
        Fractional safety margin on finite-moment diffusion bounds.
    expansion_gap_tol_pp : float, optional
        Reject an unavailable or larger final Chebyshev discrepancy in IV points.
    validation_settings : tuple of SVSettings
        Fixed validation grids in order, ending with the returned valuation.
        Empty requests automatic refinement for Chebyshev.
    iv_tol_pp : float
        Maximum IV change in points from search and intermediate grids to final.
    max_nfev : int
        Maximum solver evaluations.
    ftol, xtol, gtol : float
        Relative cost, step and gradient stopping tolerances.
    diff_step : float, optional
        Relative finite difference step. Omit for SciPy's automatic choice.
    x_scale : float or "jac"
        Solver scale or inverse Jacobian column norms.
    search_width : callable, optional
        Map trial parameters to a positive Chebyshev domain width. Requires
        fixed quadrature with no explicit search width. Validation grids stay fixed.
    """

    bounds: Mapping[str, tuple[float, float]]
    min_abs_delta: float | None = None
    is_vega_weighted: bool = True
    loss: SVLoss = SVLoss.ABSOLUTE_IV
    moment_policy: SVMomentPolicy = SVMomentPolicy.NONE
    moment_margin: float = 1e-4
    expansion_gap_tol_pp: float | None = None
    validation_settings: tuple[SVSettings, ...] = ()
    iv_tol_pp: float = 0.005
    max_nfev: int = 100
    ftol: float = 1e-9
    xtol: float = 1e-9
    gtol: float = 1e-9
    diff_step: float | None = None
    x_scale: float | str = 1.0
    search_width: Callable[[OneFactorParams], float] | None = None

    def __post_init__(self) -> None:
        if self.search_width is not None and not callable(self.search_width):
            raise TypeError(f"expected callable search_width, got {self.search_width!r}")
        scale = self.x_scale
        if not (isinstance(scale, str) and scale == "jac") and (
            isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating))
            or not np.isfinite(scale) or scale <= 0
        ):
            raise ValueError(f"expected positive x_scale or 'jac', got {scale!r}")
        if not isinstance(self.bounds, Mapping) or not self.bounds:
            raise ValueError(f"expected a nonempty bounds mapping, got {self.bounds!r}")
        if not isinstance(self.loss, SVLoss) or not isinstance(self.moment_policy, SVMomentPolicy):
            raise TypeError(f"expected SVLoss and SVMomentPolicy, got "
                            f"{self.loss!r}, {self.moment_policy!r}")
        if type(self.is_vega_weighted) is not bool:
            raise TypeError(f"expected bool is_vega_weighted, got {self.is_vega_weighted!r}")
        if type(self.max_nfev) is not int or self.max_nfev <= 0:
            raise ValueError(f"expected positive integer max_nfev, got {self.max_nfev!r}")
        for name in ("ftol", "xtol", "gtol", "iv_tol_pp", "moment_margin",
                     "min_abs_delta", "expansion_gap_tol_pp", "diff_step"):
            v = getattr(self, name)
            if v is None and name in ("min_abs_delta", "expansion_gap_tol_pp", "diff_step"):
                continue
            if (isinstance(v, bool) or not isinstance(v, (int, float, np.floating))
                    or not np.isfinite(v) or v < 0
                    or (name in ("min_abs_delta", "moment_margin") and v >= 1)
                    or (name in ("diff_step", "iv_tol_pp", "moment_margin") and v == 0)
                    or (name in ("ftol", "xtol", "gtol") and v < np.finfo(float).eps)):
                raise ValueError(f"invalid {name}={v!r}")
        if not isinstance(self.validation_settings, tuple) or any(
            not isinstance(grid, SVSettings) or not grid.fixed for grid in self.validation_settings
        ):
            raise ValueError(f"expected a tuple of fixed SVSettings, got "
                             f"{self.validation_settings!r}")


def _serialise(value):
    """Convert nested fit data to strict JSON primitives, including typed lists."""
    if is_dataclass(value):
        return {f.name: _serialise(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {k: _serialise(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, list, tuple, List)):
        return [_serialise(v) for v in value]
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass(frozen=True, eq=False)
class SVFitResult:
    """Detached final valuation, original quote indices, and calibration evidence.

    Scores are squared residual norms in volatility points squared for
    absolute loss or squared percentage errors for relative loss.
    The caller can pass the selected chain, prices, IVs and realised weights
    directly to fitters.diagnostics.diagnose_fit.
    """

    params: OneFactorParams
    coordinates: dict[str, float]
    fixed_fields: dict[str, object]
    active_bounds: dict[str, str]
    selected_chain: OptionChain
    expiry_indices: np.ndarray
    selected_indices: tuple[np.ndarray, ...]
    rejected: tuple[tuple[int, int, str], ...]
    weights: tuple[np.ndarray, ...]
    weight_label: str
    loss: SVLoss
    prices: tuple[np.ndarray, ...]
    ivols: tuple[np.ndarray, ...]
    objective: float
    search_objective: float
    method: SVMethod
    search_settings: SVSettings
    final_settings: SVSettings
    numerical_checks: dict[str, float]
    status: int
    message: str
    nfev: int
    invalid_trials: int
    invalid_reasons: dict[str, int]
    timings: dict[str, float]
    expansion_status: str = "not_applicable"
    expansion_gap_pp: float | None = None
    worst_expiry: float | None = None
    worst_strike: float | None = None
    benchmark_settings: SVSettings | None = None
    benchmark_failure: str | None = None

    def to_dict(self) -> dict:
        """Export a detached record of the calibration.

        Returns
        -------
        dict
            JSON-compatible parameters, grids, selected quotes and diagnostics.
        """
        return _serialise(self)


def _expansion_logs(p: LogSvParams, times: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Solve the second-order coefficient system, IJTAF Eqs. (4.14) and (4.24).

    Each requested tenor starts at the terminal condition. This makes a single
    expiry independent of other tenors in the chain. Inspect the log modulus
    before exponentiation, including at nodes that would overflow.
    """
    # In the zero-noise limit the quadratic drift still moves volatility.
    # Integrate that path exactly instead of truncating its state dependence.
    integrated = factor_spec(p).deterministic_variance(p, times)
    if integrated is not None:
        return 0.5 * integrated[:, None] * (phi * (1 + phi))
    powers = (p.sigma0 - p.theta) ** np.arange(5)
    logs = np.zeros((times.size, phi.size), dtype=complex)
    for j, z in enumerate(phi):
        if z == 0 or z == -1:
            continue
        args = expansion.func_a_ode_quadratic_terms(
            p.theta, p.kappa1, p.kappa2, p.beta, p.volvol, z, 0j,
            expansion_order=expansion.ExpansionOrder.SECOND,
        )
        for i, t in enumerate(times):
            if t == 0:
                continue
            at = f"expiry={t:g}, u={z.imag:g}"
            sol = solve_ivp(expansion.func_rhs, (0., t), np.zeros(5, complex), args=args,
                            method="DOP853", rtol=1e-11, atol=1e-13)
            if (not sol.success or not len(sol.t) or sol.t[-1] != t
                    or not np.isfinite(sol.y).all()):
                reached = sol.t[-1] if len(sol.t) else None
                raise FloatingPointError(
                    f"incomplete coefficient ODE at {at}, reached={reached}: {sol.message}"
                )
            log = sol.y[:, -1] @ powers
            if not np.isfinite(log) or log.real > np.log1p(_MODULUS_TOL):
                raise FloatingPointError(f"invalid log modulus {log.real:g} at {at}")
            logs[i, j] = log
    return logs


def _path_expansion_logs(p: LogSvParams, times: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Solve the degree-six system centred on the zero-noise path from sigma0.

    Each tenor starts at the terminal condition, and the log modulus is checked
    before exponentiation, as for the affine expansion. With zero noise the
    centre follows the deterministic path and the result is exact.
    """
    return path_expansion.path_expansion_logs(
        p, times, phi, center=path_expansion.ExpansionCenter.PATH,
        degree=path_expansion.DEFAULT_DEGREE,
    )


class _TransformError(FloatingPointError):
    """Transform failure carrying its own expiry and node context."""


@dataclass(frozen=True)
class _Resolved:
    """Bind a family and numerical policy without capturing a trial parameter vector."""

    family: type
    method: SVMethod
    settings: SVSettings

    @property
    def label(self) -> str:
        """Identify a model and method in numerical errors."""
        return f"{self.family.__name__}/{self.method.name}"

    def __call__(self, params: OneFactorParams, ttms: np.ndarray, phi: np.ndarray) -> np.ndarray:
        if _family(params) is not self.family:
            raise TypeError(f"{self.label} cannot evaluate {type(params).__name__}")
        factor_spec(params).validate(params)
        t = np.asarray(ttms, dtype=float)
        z = np.asarray(phi, dtype=complex)
        if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(t < 0):
            raise ValueError(f"expected finite nonnegative maturities, got {t!r}")
        if (z.ndim != 1 or not z.size or not np.isfinite(z).all()
                or (z.real < -1).any() or (z.real > 0).any()):
            raise ValueError(f"expected a vector with -1 <= Re(phi) <= 0, got {z!r}")
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                if self.method is SVMethod.CHEBYSHEV:
                    values = chebyshev_transform(
                        params, t, z, grid=self.settings.grid or ChebyshevGrid(),
                    )
                elif self.method is SVMethod.EXACT_TRANSFORM:
                    model = HestonModel(params)
                    values = np.exp([model.log_mgf_grid(ttm=x, phi_grid=z) for x in t])
                elif self.method is SVMethod.AFFINE_EXPANSION:
                    values = np.exp(_expansion_logs(params, t, z))
                else:
                    values = np.exp(_path_expansion_logs(params, t, z))
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
            raise _TransformError(
                f"{self.label}, expiries={t}, u={z.imag.min():g}..{z.imag.max():g}: {exc}"
            ) from exc
        if values.shape != (t.size, z.size):
            raise _TransformError(
                f"{self.label} incomplete transform {values.shape}, expected {(t.size, z.size)}"
            )
        invalid = ~np.isfinite(values) | (np.abs(values) > 1 + _MODULUS_TOL)
        if invalid.any():
            i, j = np.argwhere(invalid)[0]
            raise _TransformError(
                f"{self.label} invalid transform {values[i,j]!r} at expiry={t[i]:g}, "
                f"u={z[j].imag:g}, modulus limit 1 + {_MODULUS_TOL:g}"
            )
        return values


def resolve_transform(
    params: OneFactorParams, *, method: SVMethod = SVMethod.CHEBYSHEV,
    settings: SVSettings | None = None,
) -> _Resolved:
    """Bind a transform policy while allowing new parameters at each trial.

    Parameters
    ----------
    params : OneFactorParams
        Select and validate the pricing family.
    method : SVMethod
        A transform returned by supported_methods(params).
    settings : SVSettings, optional
        Only Chebyshev accepts a spatial grid or nondefault spatial tolerance.

    Returns
    -------
    callable
        Pass parameters, maturities in years and complex frequencies phi
        with -1 <= Re(phi) <= 0. The result is a complex transform matrix
        indexed by maturity and frequency. The modulus tolerance is 1e-10.
    """
    family = _family(params)
    choices = _METHODS[family]
    if not isinstance(method, SVMethod) or method not in choices:
        raise ValueError(f"{family.__name__} cannot use {method!r}, supported: {choices}")
    if settings is None:
        settings = SVSettings()
    if not isinstance(settings, SVSettings):
        raise TypeError(f"expected SVSettings or None, got {settings!r}")
    if method is not SVMethod.CHEBYSHEV and settings.grid is not None:
        raise ValueError(f"{method.name} has no state grid, got {settings.grid!r}")
    if method is not SVMethod.CHEBYSHEV and settings.spatial_tol != 2e-6:
        raise ValueError(f"{method.name} has no spatial tolerance, got {settings.spatial_tol!r}")
    factor_spec(params).validate(params)
    return _Resolved(family, method, settings)


def _validate_premiums(
    label: str, t: float, forward: float, discount: float, strikes: np.ndarray,
    codes: np.ndarray, prices: np.ndarray,
) -> None:
    """Check open Black bounds and static arbitrage in discounted call equivalents."""
    scale = discount * forward
    k = strikes / forward
    call = codes == "C"
    price = prices / scale
    # Check in premium units before normalising. Subtracting after division
    # can move an exactly intrinsic quote inside the open interval.
    lo = discount * np.maximum(np.where(call, forward - strikes, strikes - forward), 0.)
    hi = discount * np.where(call, forward, strikes)

    def fail(reason: str, i: int) -> None:
        raise FloatingPointError(
            f"{label} {reason} at expiry={t:g}, quote={i}, K={strikes[i]:g}, "
            f"{codes[i]} premium={prices[i]:.12g}"
        )

    bad = ~np.isfinite(price) | (prices <= lo) | (prices >= hi)
    if bad.any():
        fail("outside open Black bounds", int(np.flatnonzero(bad)[0]))
    order = np.argsort(k)
    calls = (price + np.where(call, 0., 1 - k))[order]
    step = np.diff(k[order])
    change = np.diff(calls)
    tol = 1e-12
    for reason, invalid in (
        ("put-call parity", (step == 0) & (np.abs(change) > tol)),
        ("monotonicity", (change > tol) | (change < -step - tol)),
    ):
        if invalid.any():
            fail(reason, int(order[np.flatnonzero(invalid)[0]+1]))
    unique = np.r_[True, step > 0]
    widths = np.diff(k[order][unique])
    slopes = np.diff(calls[unique]) / widths
    invalid = np.diff(slopes) < -tol * (1 / widths[:-1] + 1 / widths[1:])
    if invalid.any():
        fail("convexity", int(order[unique][np.flatnonzero(invalid)[0]+1]))


def _adaptive_grid(params: OneFactorParams, grid: ChebyshevGrid | None) -> ChebyshevGrid:
    """Choose a starting domain for standalone pricing, respecting explicit widths.

    A very wide exponential OU domain amplifies the high-level potential.
    Keep the log target in range. Three-halves requires more room at the
    upper end to resolve fast variance reversion. Preserve the prototype
    suggestions for other families and for fixed-grid experiments.
    """
    grid = grid or ChebyshevGrid()
    if grid.width is not None:
        return grid
    width = factor_width(params)
    if isinstance(params, ExpOUParams):
        distance = abs(np.log(params.sigma0) - params.m)
        width = min(width, max(6., distance + 2.))
    elif isinstance(params, ThreeHalvesParams):
        width = max(8., width)
    return ChebyshevGrid(grid.degree, float(width))


def _prices(
    transform: _Resolved, params: OneFactorParams, times: np.ndarray, forwards: np.ndarray,
    discounts: np.ndarray, strikes: list[np.ndarray], types: list[np.ndarray],
) -> list[np.ndarray]:
    """Apply a fixed plan or select the adaptive panels with the same raw contraction."""
    settings = transform.settings
    if settings.fixed:
        if settings.plan is not None:
            u, weights = settings.plan.nodes, settings.plan.weights
        else:
            u, weights = settings.u, settings.du_weights
        phi = -0.5 + 1j * u
        samples = transform(params, times, phi)
        return [_vanilla_slice_with_raw_weights(row, phi, weights, f, k, cp, d)
                for row, f, k, cp, d in zip(samples, forwards, strikes, types, discounts,
                                            strict=True)]
    budgets = [{"price_atol": np.full(len(k), 1e-9 * d * f)}
               for k, d, f in zip(strikes, discounts, forwards, strict=True)]
    _, prices, _ = quadrature.integrate_vanilla_chain(
        lambda phi: transform(params, times, phi), ttms=times, forwards=forwards,
        strikes_ttms=strikes, optiontypes_ttms=types, discfactors=discounts,
        is_spot_measure=True, settings=budgets, raw_transform=True,
    )
    return prices


def _request(
    params: OneFactorParams, method: SVMethod, settings: SVSettings | None,
    variable_type: VariableType, is_spot_measure: bool,
) -> _Resolved:
    """Reject unsupported pricing requests before computing a transform."""
    if variable_type != VariableType.LOG_RETURN or is_spot_measure is not True:
        raise ValueError(f"require LOG_RETURN and money-market measure, got "
                         f"{variable_type=}, {is_spot_measure=}")
    return resolve_transform(params, method=method, settings=settings)


def _quotes(f: float, d: float, k: np.ndarray, cp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate strikes and ordinary option codes, preserving order and duplicates."""
    if not np.isin(cp, ("C", "P")).all():
        raise ValueError(f"expected C or P, got {cp!r}")
    return quadrature._checked_quotes(f, d, k, cp, True)


def _mc_config(config, nb_path, nb_steps_per_year, seed, antithetic):
    """Translate explicit legacy arguments once and reject conflicting requests."""
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig

    if config is not None and not isinstance(config, LSVMonteCarloConfig):
        raise TypeError("expected LSVMonteCarloConfig")
    fields = dict(paths=nb_path, steps_per_year=nb_steps_per_year, seed=seed, antithetic=antithetic)
    explicit = {k: v for k, v in fields.items() if v is not None}
    if config is None:
        return LSVMonteCarloConfig(**explicit)
    for key, value in explicit.items():
        if getattr(config, key) != value:
            raise ValueError(f"conflicting MC config and explicit {key}")
    return replace(config, **explicit) if explicit else config


def _mc_simulation(
    params, ttm, observation_times, config, nb_path, nb_steps_per_year, seed, antithetic,
    groups_per_block, refinement, measure, is_spot_measure, *, terminal_only,
):
    """Resolve one grid and one simulation request independently of the transform settings."""
    from stochvolmodels.models.one_factor import OneFactorPathModel
    from stochvolmodels.utils.funcs import set_time_grid

    if is_spot_measure is not True or measure != "Q_MMA":
        raise ValueError("one-factor paths support only the money-market measure Q_MMA")
    cfg = _mc_config(config, nb_path, nb_steps_per_year, seed, antithetic)
    if ttm is not None and (isinstance(ttm, bool)
                            or not isinstance(ttm, (int, float, np.integer, np.floating))
                            or not np.isfinite(ttm) or ttm < 0):
        raise ValueError("ttm must be a finite nonnegative number of years")
    if observation_times is None:
        t = 1.0 if ttm is None else float(ttm)
        if t == 0.0:
            times = np.array([0.0])
        elif terminal_only:
            times = np.array([0.0, t])
        else:
            times = set_time_grid(t, int(cfg.steps_per_year))[2]
    else:
        times = np.asarray(observation_times)
        if ttm is not None and (times.ndim != 1 or not times.size or times[-1] != ttm):
            raise ValueError("ttm must equal the last observation time")
    return OneFactorPathModel(params)._simulation(
        observation_times=times, config=cfg, spot0=1.0, measure=measure,
        groups_per_block=groups_per_block, refinement=refinement, terminal_only=terminal_only,
    )


class OneFactorSVPricer(ModelPricer):
    """Price by transform and simulate one-factor money-market paths independently."""

    def simulate_terminal_values(
        self, params: OneFactorParams, ttm: float | None = None, nb_path: int | None = None, *,
        observation_times: np.ndarray | None = None, config: LSVMonteCarloConfig | None = None,
        nb_steps_per_year: int | None = None, seed: int | None = None,
        antithetic: bool | None = None, groups_per_block: int = 4096, refinement: int = 0,
        measure: str = "Q_MMA", is_spot_measure: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate terminal states on a specified time partition.

        For a pathwise comparison, match the observation grid, seed,
        block size, refinement and antithetic convention.

        Parameters
        ----------
        params : OneFactorParams
            Native model parameters.
        ttm, observation_times
            Maturity in years (default one) or an increasing grid from zero.
            When supplied together the final observation must match ttm.
            A maturity alone uses one observation interval.
        config, nb_path, nb_steps_per_year, seed, antithetic
            Sampling configuration or matching explicit fields.
        groups_per_block, refinement
            Independent groups per block and bisections per base step (0 to 8).
        measure, is_spot_measure
            Require Q_MMA and True.

        Returns
        -------
        tuple of np.ndarray
            Log return, terminal factor and integrated variance by path.
            The factor is variance for Heston, GARCH and 3/2 and volatility
            for the OU and LogSV models. Gaussian volatility retains its sign.
        """
        plan = _mc_simulation(
            params, ttm, observation_times, config, nb_path, nb_steps_per_year, seed,
            antithetic, groups_per_block, refinement, measure, is_spot_measure,
            terminal_only=True,
        )
        native = "variance" if isinstance(
            params, (HestonParams, GarchDiffusionParams, ThreeHalvesParams)
        ) else "sigma"
        values = np.empty((3, int(plan.config.paths)))
        offset = 0
        for block in plan.iter_blocks():
            stop = offset + len(block.assets)
            for i, key in enumerate(("log_zero_drift_return", native, "quadratic_variance")):
                values[i, offset:stop] = block.states[key][:, -1]
            offset = stop
        return values[0], values[1], values[2]

    def simulate_vol_paths(
        self, params: OneFactorParams, ttm: float | None = None, nb_path: int | None = None, *,
        observation_times: np.ndarray | None = None, config: LSVMonteCarloConfig | None = None,
        nb_steps_per_year: int | None = None, seed: int | None = None,
        antithetic: bool | None = None, groups_per_block: int = 4096, refinement: int = 0,
        measure: str = "Q_MMA", is_spot_measure: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return observation times and annualized sigma, shaped (paths, times).

        Parameters
        ----------
        params
            Native parameters for any of the seven one-factor models.
        ttm, observation_times
            Maturity in years (default one) or an increasing grid starting at zero.
            When both are supplied, the grid must end at the maturity. Without a grid,
            report the base steps, keeping the same observations across refinements.
        config, nb_path, nb_steps_per_year, seed, antithetic
            LSVMonteCarloConfig or explicit fields. Conflicting values raise an error.
        groups_per_block, refinement
            Logical block size in independent groups and number of step bisections.
        measure, is_spot_measure
            Only the Q_MMA convention with is_spot_measure=True is supported.

        Returns
        -------
        tuple of np.ndarray
            Times in years and annualised volatility shaped (paths, times).
            Gaussian volatility can be negative.
        """
        plan = _mc_simulation(
            params, ttm, observation_times, config, nb_path, nb_steps_per_year, seed,
            antithetic, groups_per_block, refinement, measure, is_spot_measure,
            terminal_only=False,
        )
        sigma = np.empty((int(plan.config.paths), len(plan.times)))
        offset = 0
        for block in plan.iter_blocks():
            stop = offset + len(block.assets)
            sigma[offset:stop] = block.states["sigma"]
            offset = stop
        return plan.times, sigma

    def model_mc_price_chain(
        self, option_chain: OptionChain, params: OneFactorParams,
        variable_type: VariableType = VariableType.LOG_RETURN, nb_path: int | None = None, *,
        config: LSVMonteCarloConfig | None = None, nb_steps_per_year: int | None = None,
        seed: int | None = None, antithetic: bool | None = None, groups_per_block: int = 4096,
        refinement: int = 0, estimator: str = "conditional", capped: bool = True,
        richardson: bool = False, measure: str = "Q_MMA", is_spot_measure: bool = True,
        diagnostics: dict | None = None,
    ) -> tuple[List[np.ndarray], List[np.ndarray]]:
        """Return discounted European prices and group standard errors in quote order.

        Parameters
        ----------
        option_chain, params
            Ordinary C/P contracts and native one-factor parameters.
        variable_type, measure, is_spot_measure
            Only log returns under the money-market measure are supported.
        estimator, capped
            Conditional pricing integrates the residual normal and uses the
            capped-payoff forward control by default. Direct pricing evaluates
            ordinary path payoffs and ignores capped.
        refinement, richardson
            Use the requested dyadic level or extrapolate adjacent coupled
            conditional prices to twice the finer price minus the coarser one.
            The latter requires a non-Heston model and a base level below eight.
        config, nb_path, nb_steps_per_year, seed, antithetic, groups_per_block
            Same as simulate_vol_paths. Pass the matching nb_path through
            compute_mc_chain_implied_vols when using a custom path count.
        diagnostics
            Optional output dictionary with grid, group and IV-bound diagnostics.
            Out-of-bounds premiums are reported unchanged with a warning.

        Returns
        -------
        tuple of lists
            Discounted premiums and Monte Carlo standard errors, grouped
            by expiry in input order. Each antithetic pair contributes
            one independent observation. Time-step bias is excluded.
        """
        from stochvolmodels.pricers._one_factor_mc import price_chain

        if variable_type is not VariableType.LOG_RETURN:
            raise ValueError("only log-return options are supported")
        if is_spot_measure is not True or measure != "Q_MMA":
            raise ValueError("one-factor pricing supports only Q_MMA")
        cfg = _mc_config(config, nb_path, nb_steps_per_year, seed, antithetic)
        return price_chain(option_chain, params, cfg, groups_per_block, refinement,
                           estimator, capped, richardson, diagnostics, _quotes)

    def fit_chain(
        self, option_chain: OptionChain, params0: OneFactorParams, *, spec: SVFitSpec,
        method: SVMethod = SVMethod.CHEBYSHEV, settings: SVSettings | None = None,
        variable_type: VariableType = VariableType.LOG_RETURN, is_spot_measure: bool = True,
    ) -> SVFitResult:
        """Fit a frozen set of quotes and reprice on the final grid.

        When a delta threshold is supplied, the absolute market forward
        delta must strictly exceed it. Each retained expiry has equal
        weight. Black vega determines the default allocation within it.

        Parameters
        ----------
        option_chain : OptionChain
            Market chain with decimal midpoint IVs or bid and ask IVs.
        params0 : OneFactorParams
            Feasible starting vector. Omitted coordinates stay fixed.
        spec : SVFitSpec
            Free coordinates, quote filters, loss, constraints and solver tolerances.
        method : SVMethod
            Transform supported by this family.
        settings : SVSettings, optional
            Integration plan and, for Chebyshev, spatial controls.
        variable_type, is_spot_measure
            Only LOG_RETURN and the money-market convention (True) are supported.

        Returns
        -------
        SVFitResult
            Parameters, selected quotes, weights, final prices and solver
            diagnostics. An affine fit reports a separate Chebyshev check.

        Raises
        ------
        ValueError
            Invalid inputs, infeasible starting parameters or empty expiry.
        CalibrationError
            Failed optimisation, numerical checks or requested expansion tolerance.
        """
        from stochvolmodels.pricers._sv_calibration import fit

        resolved = _request(params0, method, settings, variable_type, is_spot_measure)
        return fit(option_chain, params0, spec, resolved)

    def calibrate_model_params_to_chain(
        self, option_chain: OptionChain, params0: OneFactorParams, *, spec: SVFitSpec,
        method: SVMethod = SVMethod.CHEBYSHEV, settings: SVSettings | None = None,
        variable_type: VariableType = VariableType.LOG_RETURN, is_spot_measure: bool = True,
    ) -> OneFactorParams:
        """Run the checked calibration and extract its native parameter vector.

        Parameters
        ----------
        option_chain : OptionChain
            Market chain with decimal midpoint IVs or bid and ask IVs.
        params0 : OneFactorParams
            Feasible starting vector. Omitted coordinates stay fixed.
        spec : SVFitSpec
            Free coordinates, quote filters, loss, constraints and solver tolerances.
        method : SVMethod
            Transform supported by this family.
        settings : SVSettings, optional
            Integration plan and, for Chebyshev, spatial controls.
        variable_type, is_spot_measure
            Only LOG_RETURN and the money-market convention (True) are supported.

        Returns
        -------
        OneFactorParams
            Fitted model parameters. Use fit_chain for diagnostics and replay.
        """
        return self.fit_chain(
            option_chain, params0, spec=spec, method=method, settings=settings,
            variable_type=variable_type, is_spot_measure=is_spot_measure,
        ).params

    def price_chain(
        self, option_chain: OptionChain, params: OneFactorParams, *,
        method: SVMethod = SVMethod.CHEBYSHEV, settings: SVSettings | None = None,
        variable_type: VariableType = VariableType.LOG_RETURN, is_spot_measure: bool = True,
    ) -> List[np.ndarray]:
        """Price every quote without applying calibration filters.

        With adaptive integration the price target is 1e-9 times D F per
        quote. Stochastic Chebyshev pricing also compares the starting
        and enlarged grids. A fixed plan or explicit nodes replay once.

        Parameters
        ----------
        option_chain : OptionChain
            European C/P quotes with increasing maturities in years.
        params : OneFactorParams
            Native pricing parameters.
        method : SVMethod
            Transform supported by this family.
        settings : SVSettings, optional
            Integration plan and, for Chebyshev, spatial controls.
        variable_type, is_spot_measure
            Only LOG_RETURN and the money-market convention (True) are supported.

        Returns
        -------
        list of np.ndarray
            One vector of discounted premiums per expiry in input strike order.

        Raises
        ------
        FloatingPointError
            On integration failure, excessive state error or invalid prices.
        """
        resolved = _request(params, method, settings, variable_type, is_spot_measure)
        cfg = resolved.settings
        chain = option_chain
        t = np.asarray(chain.ttms, dtype=float)
        if (t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(t < 0)
                or np.any(np.diff(t) <= 0)):
            raise ValueError(f"expected increasing nonnegative maturities, got {t!r}")
        forwards = np.asarray(chain.forwards, dtype=float)
        discounts = np.asarray(chain.discfactors, dtype=float)
        quotes = [_quotes(f, d, k, cp) for _, f, d, k, cp in zip(
            t, forwards, discounts, chain.strikes_ttms, chain.optiontypes_ttms, strict=True,
        )]
        # OptionChain normally requires positive maturities. Also accept a zero
        # row on an expiring chain, without feeding it to the quadrature.
        offset = int(t[0] == 0)
        if isinstance(params, GaussianVolParams) and params.volvol == 0:
            if params.sigma0 == params.theta == 0:
                offset = len(t)
        output = [d * np.maximum(np.where(cp == "C", f - k, k - f), 0.)
                  for (k, cp), f, d in zip(quotes[:offset], forwards, discounts)]
        if offset == len(t):
            return List(output)
        t, forwards, discounts = t[offset:], forwards[offset:], discounts[offset:]
        strikes = [k for k, _ in quotes[offset:]]
        codes = [cp for _, cp in quotes[offset:]]

        def price(transform: _Resolved) -> list[np.ndarray]:
            """Price the remaining expiries and preserve the failing transform node on error."""
            try:
                return _prices(transform, params, t, forwards, discounts, strikes, codes)
            except FloatingPointError as exc:
                # A whole-batch transform can fail before any panel was sampled.
                # Preserve its actual expiry and node instead of the quadrature's
                # provisional worst quote, which defaults to the first expiry.
                if (isinstance(exc, quadrature.QuadratureError)
                        and isinstance(exc.__cause__, _TransformError)):
                    raise exc.__cause__ from None
                if isinstance(exc, _TransformError):
                    raise
                raise FloatingPointError(f"{transform.label}, grid={transform.settings.grid}, "
                                         f"expiries={t}: {exc}") from exc

        stochastic = params.volvol != 0 or (isinstance(params, LogSvParams) and params.beta != 0)
        if stochastic and method is SVMethod.CHEBYSHEV and not cfg.fixed:
            grid = _adaptive_grid(params, cfg.grid)
            prices = price(replace(resolved, settings=replace(cfg, grid=grid)))
            width = grid.width
            n = grid.degree
            refined = ChebyshevGrid(n + 2 * ((n + 3) // 4), 1.2 * width)
            fine = price(replace(resolved, settings=replace(cfg, grid=refined)))
            changes = [np.abs(a - b) / (d * f) for a, b, d, f in zip(
                prices, fine, discounts, forwards, strict=True,
            )]
            i = int(np.argmax([row.max() for row in changes]))
            j = int(np.argmax(changes[i]))
            gap = changes[i][j]
            if not np.isfinite(gap) or gap > cfg.spatial_tol:
                raise FloatingPointError(
                    f"{resolved.label} state grid price change {gap:.12g} exceeds "
                    f"{cfg.spatial_tol:g} at expiry={t[i]:g}, quote={j}, K={strikes[i][j]:g}, "
                    f"grid=({n}, {width:g}) -> {refined}"
                )
            prices = fine
        else:
            prices = price(resolved)
        for args in zip(t, forwards, discounts, strikes, codes, prices, strict=True):
            _validate_premiums(resolved.label, *args)
        return List(output + prices)

    def price_slice(
        self, params: OneFactorParams, ttm: float, forward: float, strikes: np.ndarray,
        optiontypes: np.ndarray, discfactor: float = 1., *,
        method: SVMethod = SVMethod.CHEBYSHEV, settings: SVSettings | None = None,
        variable_type: VariableType = VariableType.LOG_RETURN, is_spot_measure: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Price one expiry and invert the discounted premiums.

        Parameters
        ----------
        params : OneFactorParams
            Native pricing parameters.
        ttm : float
            Nonnegative time to maturity in years.
        forward, discfactor : float
            Positive forward level and discount factor to maturity.
        strikes, optiontypes : np.ndarray
            Aligned strike levels and call or put codes C or P.
        method : SVMethod
            Transform supported by this family.
        settings : SVSettings, optional
            Integration plan and, for Chebyshev, spatial controls.
        variable_type, is_spot_measure
            Only LOG_RETURN and the money-market convention (True) are supported.

        Returns
        -------
        tuple of np.ndarray
            Discounted prices and decimal Black implied volatilities.
            At zero maturity the prices are intrinsic and the IVs are NaN.
        """
        if ttm == 0:
            _request(params, method, settings, variable_type, is_spot_measure)
            k, cp = _quotes(forward, discfactor, strikes, optiontypes)
            value = discfactor * np.maximum(np.where(cp == "C", forward-k, k-forward), 0.)
            return value, np.full_like(value, np.nan)
        return super().price_slice(params, ttm, forward, strikes, optiontypes, discfactor,
                                   method=method, settings=settings, variable_type=variable_type,
                                   is_spot_measure=is_spot_measure)
