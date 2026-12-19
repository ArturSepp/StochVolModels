"""One-factor calibration with frozen quotes, quadrature and independent final checks."""

from collections import Counter
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from numba.typed import List
from scipy.optimize import least_squares

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.one_factor import OneFactorParams
from stochvolmodels.pricers import one_factor_sv as sv
from stochvolmodels.pricers._sv_parameters import Inadmissible, ParameterMap
from stochvolmodels.pricers.model_pricer import CalibrationError, validate_optimization_result
from stochvolmodels.utils import _fourier_quadrature as quadrature
from stochvolmodels.utils.mgf_pricer import _contract_raw, _raw_payoff_terms


@dataclass(frozen=True)
class Selection:
    """A market snapshot in original expiry and strike order."""

    chain: OptionChain
    expiries: np.ndarray
    indices: tuple[np.ndarray, ...]
    rejected: tuple[tuple[int, int, str], ...]
    weights: tuple[np.ndarray, ...]
    mids: np.ndarray

    def scale(self, loss: sv.SVLoss) -> np.ndarray:
        """Apply expiry and strike weights exactly once to decimal IV errors."""
        scale = 100 * np.sqrt(np.concatenate(self.weights))
        return scale / self.mids if loss is sv.SVLoss.RELATIVE_IV else scale


def _subset(chain, mids, times, indices):
    """Copy all aligned market fields, retaining optional quote sides."""
    def take(rows, dtype=float):
        if rows is None:
            return None
        return List(np.asarray(rows[i], dtype=dtype)[ix]
                    for i, ix in zip(times, indices, strict=True))

    def vector(values, dtype=float):
        return None if values is None else np.asarray(values, dtype=dtype)[times]

    return OptionChain(
        ttms=vector(chain.ttms), forwards=vector(chain.forwards),
        strikes_ttms=take(chain.strikes_ttms), optiontypes_ttms=take(chain.optiontypes_ttms, "U1"),
        discfactors=vector(chain.discfactors), ids=vector(chain.ids, None), ticker=chain.ticker,
        forwards0=vector(chain.forwards0), mid_ivs=take(mids),
        bid_ivs=take(chain.bid_ivs), ask_ivs=take(chain.ask_ivs),
        bid_prices=take(chain.bid_prices), ask_prices=take(chain.ask_prices),
    )


def select(chain: OptionChain, spec: sv.SVFitSpec) -> Selection:
    """Filter unusable inputs and apply the strict undiscounted market delta cut once."""
    mids = chain.get_mid_vols()
    if mids is None:
        raise ValueError("expected explicit mid IVs or both bid and ask IVs")
    rejected, indices = [], []
    times = np.flatnonzero(chain.ttms > 0)
    if not times.size or not np.isfinite(chain.ttms).all() or np.any(chain.ttms < 0):
        raise ValueError(f"expected positive expiries, got {chain.ttms}")
    for i, (t, mid) in enumerate(zip(chain.ttms, mids, strict=True)):
        if t == 0:
            rejected.extend((i, j, "expired") for j in range(len(mid)))
            continue
        sv._quotes(chain.forwards[i], chain.discfactors[i], chain.strikes_ttms[i],
                   chain.optiontypes_ttms[i])
        valid = np.isfinite(mid) & (mid > 0)
        rejected.extend((i, int(j), "invalid midpoint") for j in np.flatnonzero(~valid))
        if not valid.any():
            raise ValueError(f"no positive finite mids at expiry={t}")
        indices.append(np.flatnonzero(valid))
    selected = _subset(chain, mids, times, indices)
    if spec.min_abs_delta is not None:
        for n, delta in enumerate(selected.get_chain_deltas()):
            keep = np.isfinite(delta) & (np.abs(delta) > spec.min_abs_delta)
            i = int(times[n])
            rejected.extend((i, int(j), "delta") for j in indices[n][~keep])
            if not keep.any():
                raise ValueError(f"empty expiry={chain.ttms[i]} after |delta| > "
                                 f"{spec.min_abs_delta}")
            indices[n] = indices[n][keep]
        selected = _subset(chain, mids, times, indices)
    raw = (selected.get_chain_vegas(is_unit_ttm_vega=False) if spec.is_vega_weighted
           else [np.ones_like(k) for k in selected.strikes_ttms])
    weights = []
    for t, row in zip(selected.ttms, raw, strict=True):
        total = np.sum(row)
        if not np.isfinite(total) or total <= 0 or np.any(row < 0):
            raise ValueError(f"invalid market weights at expiry={t}: {row}")
        weights.append(row / (len(times) * total))
    return Selection(selected, times, tuple(indices), tuple(sorted(rejected)), tuple(weights),
                     np.concatenate(selected.mid_ivs))


def _adaptive(fn, p, c):
    """Control both embedded integration error and truncation at this vector."""
    budgets = [{"price_atol": np.full(len(k), 1e-9 * d * f)}
               for k, d, f in zip(c.strikes_ttms, c.discfactors, c.forwards, strict=True)]
    plan, prices, diag = quadrature.integrate_vanilla_chain(
        lambda phi: fn(p, c.ttms, phi), ttms=c.ttms, forwards=c.forwards,
        strikes_ttms=c.strikes_ttms, optiontypes_ttms=c.optiontypes_ttms,
        discfactors=c.discfactors, is_spot_measure=True, settings=budgets, raw_transform=True,
    )
    return replace(fn.settings, plan=plan), prices, diag


def _prepare(fn, p, c):
    """Bind the initial spatial domain and a single frequency plan before optimisation."""
    cfg = fn.settings
    if fn.method is sv.SVMethod.CHEBYSHEV:
        cfg = replace(cfg, grid=sv._adaptive_grid(p, cfg.grid))
        fn = replace(fn, settings=cfg)
    if not cfg.fixed:
        cfg, _, _ = _adaptive(fn, p, c)
    return replace(fn, settings=cfg)


def _checked(label, c, prices):
    """Test shape, open Black bounds, static arbitrage and inversion."""
    if len(prices) != len(c.ttms):
        raise FloatingPointError(f"{label} returned {len(prices)} slices for {len(c.ttms)}")
    for t, f, d, k, cp, row in zip(c.ttms, c.forwards, c.discfactors, c.strikes_ttms,
                                    c.optiontypes_ttms, prices, strict=True):
        if np.shape(row) != k.shape:
            raise FloatingPointError(f"{label} wrong price shape at {t=}: {np.shape(row)}")
        sv._validate_premiums(label, t, f, d, k, cp, row)
    ivols = tuple(c.compute_model_ivols_from_chain_data(List(prices)))
    if len(ivols) != len(prices) or any(
        row.shape != k.shape or not np.isfinite(row).all() or (row <= 0).any()
        for row, k in zip(ivols, c.strikes_ttms, strict=True)
    ):
        raise FloatingPointError(f"{label} invalid Black IVs")
    return tuple(prices), ivols


def _trial_grid(fn, p, width):
    """Change only the collocation width. The Fourier plan stays fixed."""
    if width is None:
        return fn
    value = width(p)
    if value is None:
        raise ValueError("search_width must return a positive finite width, got None")
    grid = replace(fn.settings.grid, width=float(value))
    return replace(fn, settings=replace(fn.settings, grid=grid))


class FrozenPrices:
    """Cache phases and weights, recomputing the full transform on each trial."""

    def __init__(self, fn, chain):
        self.fn = fn
        self.chain = chain
        cfg = fn.settings
        u, weights = ((cfg.plan.nodes, cfg.plan.weights) if cfg.plan is not None
                      else (cfg.u, cfg.du_weights))
        self.phi = -0.5 + 1j * u
        self.phi.setflags(write=False)
        self.terms = [(*_raw_payoff_terms(self.phi, weights, f, k), f, k, cp, d)
                      for f, k, cp, d in zip(chain.forwards, chain.strikes_ttms,
                                              chain.optiontypes_ttms, chain.discfactors,
                                              strict=True)]

    def __call__(self, p, width=None):
        transform = _trial_grid(self.fn, p, width)
        grid = transform.settings.grid
        if isinstance(p, sv.HestonParams) and grid is not None and (
            grid.width is not None and p.v0 >= grid.width
        ):
            raise Inadmissible(f"Heston v0={p.v0} exceeds grid domain [0, {grid.width})")
        values = transform(p, self.chain.ttms, self.phi)
        prices = [_contract_raw(row, *args) for row, args in zip(values, self.terms, strict=True)]
        return _checked(self.fn.label, self.chain, prices)


def _evaluate(fn, p, c):
    """Evaluate one fixed grid or return the actual adaptive integration plan."""
    if fn.settings.fixed:
        return fn.settings, *FrozenPrices(fn, c)(p), {}
    cfg, prices, diag = _adaptive(fn, p, c)
    checks = dict(resolution_error=diag.resolution_error, tail_estimate=diag.tail_estimate)
    return cfg, *_checked(fn.label, c, prices), checks


def _final(fn, p, c, search, grids=(), iv_tol_pp=0.005):
    """Compare all requested grids to the last, outside the residual function."""
    cfg = fn.settings
    automatic = not grids and fn.method is sv.SVMethod.CHEBYSHEV
    if automatic:
        grid = search.settings.grid
        n = grid.degree
        refined = sv.ChebyshevGrid(n + 2 * ((n + 3) // 4), 1.2 * grid.width)
        grids = (replace(cfg, grid=refined),)
    _, coarse, original, checks = _evaluate(search, p, c)
    if not grids and cfg.fixed:
        return cfg, coarse, original, original, checks
    rows = [original]
    for grid in grids or (cfg,):
        final, prices, ivols, errors = _evaluate(replace(fn, settings=grid), p, c)
        rows.append(ivols)
        checks.update(errors)
    if automatic:
        gap = max(float(np.max(np.abs(a-b))) / (d*f) for a, b, d, f in zip(
            coarse, prices, c.discfactors, c.forwards, strict=True,
        ))
        checks["price_change"] = gap
        if gap > cfg.spatial_tol:
            raise CalibrationError(f"state grid price change {gap} exceeds {cfg.spatial_tol}")
    for i, row in enumerate(rows[:-1]):
        gap = float(100 * np.max(np.abs(np.concatenate(row) - np.concatenate(ivols))))
        checks[f"grid_{i}_gap_pp"] = gap
        if gap > iv_tol_pp:
            raise CalibrationError(f"grid {i} IV change {gap} pp exceeds {iv_tol_pp}")
    return final, prices, ivols, original, checks


def _benchmark(p, c, ivols, tolerance):
    """Check one expansion solution against a validated Chebyshev valuation."""
    fn = sv.resolve_transform(p, method=sv.SVMethod.CHEBYSHEV)
    try:
        search = replace(fn, settings=sv.SVSettings(grid=sv._adaptive_grid(p, None)))
        cfg, _, ref, _, _ = _final(fn, p, c, search)
    except (FloatingPointError, CalibrationError, Inadmissible) as exc:
        if tolerance is not None:
            raise CalibrationError(f"Chebyshev benchmark unavailable: {exc}") from exc
        return dict(expansion_status="unavailable", benchmark_failure=str(exc))
    gaps = [100 * np.abs(a-b) for a, b in zip(ivols, ref, strict=True)]
    i = int(np.argmax([g.max() for g in gaps]))
    j = int(np.argmax(gaps[i]))
    worst = float(gaps[i][j])
    if tolerance is not None and worst > tolerance:
        raise CalibrationError(f"expansion gap {worst} pp exceeds {tolerance} pp "
                               f"at t={c.ttms[i]}, K={c.strikes_ttms[i][j]}")
    return dict(expansion_status="checked", expansion_gap_pp=worst,
                worst_expiry=float(c.ttms[i]), worst_strike=float(c.strikes_ttms[i][j]),
                benchmark_settings=cfg)


def fit(chain: OptionChain, p0: OneFactorParams, spec: sv.SVFitSpec,
        fn: sv._Resolved) -> sv.SVFitResult:
    """Run bounded least squares on one immutable market and quadrature snapshot."""
    start = perf_counter()
    if not isinstance(spec, sv.SVFitSpec):
        raise TypeError(f"expected SVFitSpec, got {spec!r}")
    if fn.method not in sv._EXPANSIONS and spec.expansion_gap_tol_pp is not None:
        raise ValueError(f"expansion_gap_tol_pp requires AFFINE_EXPANSION or PATH_EXPANSION, "
                         f"got {fn.method}")
    if fn.method is not sv.SVMethod.CHEBYSHEV and any(
        g.grid is not None or g.spatial_tol != 2e-6 for g in spec.validation_settings
    ):
        raise ValueError(f"state grid unavailable for {fn.method}")
    if spec.search_width is not None and (
        fn.method is not sv.SVMethod.CHEBYSHEV or not fn.settings.fixed
        or (fn.settings.grid is not None and fn.settings.grid.width is not None)
    ):
        raise ValueError("search_width requires fixed Chebyshev quadrature and implicit width")
    mapping = ParameterMap(p0, spec)
    data = select(chain, spec)
    c = data.chain
    scale = data.scale(spec.loss)
    failures = Counter()
    try:
        search = _prepare(fn, p0, c)
        price = FrozenPrices(search, c)
    except FloatingPointError as exc:
        raise CalibrationError(f"{fn.label} preflight failed: {exc}") from exc

    def residual(ivols):
        """Scale quote-level IV errors using the selected loss and fixed market weights."""
        result = scale * (np.concatenate(ivols) - data.mids)
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite IV residual")
        return result

    def objective(x):
        """Return trial residuals or a fixed-length penalty for an invalid trial."""
        try:
            return residual(price(mapping.decode(x), spec.search_width)[1])
        except (Inadmissible, FloatingPointError, OverflowError) as exc:
            failures[str(exc)] += 1
            return np.full(data.mids.size, 1000.)

    ready = perf_counter()
    result = least_squares(
        objective, mapping.x0, bounds=tuple(mapping.bounds), ftol=spec.ftol, xtol=spec.xtol,
        x_scale=spec.x_scale, gtol=spec.gtol, max_nfev=spec.max_nfev, diff_step=spec.diff_step,
    )
    solved = perf_counter()
    x = validate_optimization_result(result, list(mapping.encoded.values()))
    try:
        p = mapping.decode(x)
        checks = mapping.check(p)
        search = _trial_grid(search, p, spec.search_width)
        final, prices, ivols, original, errors = _final(
            fn, p, c, search, spec.validation_settings, spec.iv_tol_pp,
        )
        checks.update(errors)
        r0, r = residual(original), residual(ivols)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        raise CalibrationError(f"{fn.label} final check failed: {exc}") from exc
    benchmark = {}
    if fn.method in sv._EXPANSIONS:
        benchmark = _benchmark(p, c, ivols, spec.expansion_gap_tol_pp)
    return sv.SVFitResult(
        params=p, coordinates=mapping.coordinates(p), fixed_fields=mapping.fixed,
        active_bounds=mapping.active(p), selected_chain=c, expiry_indices=data.expiries,
        selected_indices=data.indices, rejected=data.rejected, weights=data.weights,
        weight_label="vega" if spec.is_vega_weighted else "uniform", loss=spec.loss,
        prices=prices, ivols=ivols, objective=float(r @ r), search_objective=float(r0 @ r0),
        method=fn.method, search_settings=search.settings, final_settings=final,
        numerical_checks=checks, status=int(result.status), message=str(result.message),
        nfev=int(result.nfev), invalid_trials=sum(failures.values()),
        invalid_reasons=dict(failures),
        timings=dict(preparation=ready-start, optimisation=solved-ready,
                     validation=perf_counter()-solved),
        **benchmark,
    )
