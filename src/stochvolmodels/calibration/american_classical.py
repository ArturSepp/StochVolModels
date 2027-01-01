"""Classical de-Americanisation at supplied or sequentially estimated residual carry.

The provisional benchmark uses reported American prices and raw signed exercise
premia on the same mesh. See Wiedemann, Jacquier and Gonon (2026), equations
(1)–(16) and Appendix C.2, Algorithm 1. Rates, yields and IVs are annual decimals.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
from scipy.optimize import brentq, root

from stochvolmodels.data.american import (
    AmericanMarket, MarketState, RateCurve, _option_code, _same_date,
)
from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.fitters.american_quotes import (
    AmericanQuote, european_views, parity_forward, quote_statuses,
)
from stochvolmodels.fitters.lsv_market import LSVOptionChainAdapter
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.american_local_vol import (
    AmericanLocalVolPricer, AmericanPrice, PricingError,
)


_BRACKET = (.01, 2.)
_PRICER = AmericanLocalVolPricer()
_GRID = Grid1D.uniform(-1., 1., 3)


@dataclass(frozen=True, slots=True)
class Inversion:
    """One bid, midpoint or ask. Sigma is the pure-stock IV, residual is A minus target."""

    status: str
    target: float = np.nan
    bracket: tuple[float, float] = _BRACKET
    sigma: float = np.nan
    residual: float = np.nan
    premium: float = np.nan
    european: float = np.nan
    shifted_price: float = np.nan
    ordinary_iv: float = np.nan


def _bounded_root(
    error: Callable[[float], float], spot: float, bounds: tuple[float, float],
) -> Inversion:
    """Isolate sign changes on a logarithmic scan, then qualify a safeguarded root.

    The scan detects resolved crossings only. A nonpositive or numerically
    negligible local derivative does not identify a usable volatility.
    """
    lo, hi = bounds
    if not 0 < lo < hi < np.inf:
        raise ValueError("use positive ordered finite volatility bounds")
    nodes = np.geomspace(lo, hi, 6)
    y = np.array([error(float(v)) for v in nodes])
    if not np.all(np.isfinite(y)):
        return Inversion("nonfinite_price", bracket=bounds)
    brackets = [(float(v), float(v)) for v in nodes[y == 0]]
    brackets.extend((float(nodes[i]), float(nodes[i + 1]))
                    for i in np.flatnonzero(y[:-1] * y[1:] < 0))
    if not brackets:
        return Inversion("no_bracket", bracket=bounds)
    if len(brackets) != 1:
        return Inversion("multiple_brackets", bracket=bounds)
    a, b = brackets[0]
    v = brentq(error, a, b, xtol=1e-11) if a != b else a
    residual = error(v)
    info = Inversion("ok", bracket=(a, b), residual=residual)
    if min(v - lo, hi - v) <= 1e-10:
        return replace(info, status="volatility_limit")
    h = min(1e-5, .5 * (v - lo), .5 * (hi - v))
    slope = (error(v + h) - error(v - h)) / (2 * h)
    if not np.isfinite(slope) or slope <= 1e-7 * spot:
        return replace(info, status="small_slope")
    if not abs(residual) <= 1e-7 * spot:
        return replace(info, status="price_residual")
    return replace(info, sigma=v)


def _flat(t: float, sigma: float) -> LocalVolSurface:
    """Constant annual volatility on the log pure-forward grid."""
    return LocalVolSurface([t], _GRID, [[sigma] * 3])


def invert_american(
    market: AmericanMarket, ttm: float, strike: float, optiontype: str, price: float, *,
    bounds: tuple[float, float] = _BRACKET,
) -> Inversion:
    """Invert one nominal American price at known carry on the 201 × 128 mesh.

    Parameters
    ----------
    market : AmericanMarket
        Synchronised spot, continuous curves and full declared dividend schedule.
    ttm, strike, optiontype, price : float, float, str, float
        Years, nominal strike, C/P and observed time-zero price per share.
    bounds : tuple of float
        Volatility search limits. A root on either limit is flagged.

    Returns
    -------
    Inversion
        A failure reason or the pure-stock IV, signed exercise premium, observed
        European PV, fitted shifted price and ordinary Black quote.
    """
    if not 0 < bounds[0] < bounds[1] < np.inf:
        raise ValueError("use positive ordered finite volatility bounds")
    info = Inversion("invalid_contract", price, bounds)
    ttm = market._contract_time(ttm)
    optiontype = _option_code(optiontype)
    if not (0 < ttm <= market.horizon and 0 < strike < np.inf and optiontype in ('C', 'P')):
        return info
    if not 0 < price < np.inf:
        return replace(info, status="invalid_price")
    intrinsic = max((market.spot - strike) * (1 if optiontype == 'C' else -1), 0.)
    if price < intrinsic:
        return replace(info, status="below_intrinsic")
    state = market.at(ttm)
    if strike <= state.floor:
        pv = state.discount * (state.forward - strike) if optiontype == 'C' else 0.
        return replace(info, status="undefined_strike", european=pv, shifted_price=pv)
    if price == intrinsic:
        return replace(info, status="intrinsic_plateau")
    cache: dict[float, AmericanPrice] = {}

    def error(v: float) -> float:
        """Use the reported control-variate price including immediate exercise."""
        if v not in cache:
            cache[v] = _PRICER.price(market, _flat(ttm, v), ttm, strike, optiontype)
        return cache[v].american - price

    try:
        solution = replace(_bounded_root(error, market.spot, bounds), target=price)
    except PricingError:
        return replace(info, status="pricing_error")
    if solution.status != "ok":
        return solution
    p = cache[solution.sigma]
    views = european_views(state, ttm, strike, optiontype, price - p.premium, solution.sigma)
    status = views.status
    if not abs(views.shifted_price - views.european) <= 1e-7 * market.spot:
        status = "shifted_price_error"
    return replace(solution, status=status, premium=p.premium, european=views.european,
                   shifted_price=views.shifted_price, ordinary_iv=views.ordinary_iv)


@dataclass(frozen=True, slots=True)
class CarryBootstrap:
    """Algorithm 1 configuration. Only the paper comparator falls back to all-zero carry."""

    paper_fallback: bool = False


@dataclass(frozen=True, slots=True)
class PairFit:
    """One selected or excluded strike, with original and final-curve American errors."""

    ttm: float
    strike: float
    quote_ids: tuple[str, ...]
    status: str
    rank: int | None = None
    rate: float = np.nan
    sigma: float = np.nan
    call_error: float = np.nan
    put_error: float = np.nan
    final_call_error: float = np.nan
    final_put_error: float = np.nan


@dataclass(frozen=True, slots=True)
class CarrySegment:
    """Yield over the preceding observation interval and integrated yield since zero."""

    ttm: float
    source: str
    rate: float
    cumulative: float
    converged: int = 0
    standard_error: float = np.nan
    decision: str = "supplied"


@dataclass(frozen=True, slots=True)
class CarryFit:
    """Complete curve including the tail, expiry decisions and individual pair attempts."""

    market: AmericanMarket | None
    segments: tuple[CarrySegment, ...]
    pairs: tuple[PairFit, ...]


def _consensus(rates: Sequence[float]) -> tuple[float, float]:
    """Algorithm 1 median and scaled median absolute deviation of candidate rates."""
    if not rates:
        return np.nan, np.nan
    median = float(np.median(rates))
    mad = np.median(np.abs(np.asarray(rates) - median))
    return median, float(1.4826 * mad / np.sqrt(len(rates)))


def _pair_errors(
    market: AmericanMarket, call: AmericanQuote, put: AmericanQuote, sigma: float,
) -> tuple[float, float]:
    """Use a common pure-stock volatility for the two American observations."""
    c, p = _PRICER.price_slice(
        market, _flat(call.ttm, sigma), call.ttm, [call.strike] * 2, ['C', 'P'],
        quote_ids=[call.quote_id, put.quote_id],
    )
    return c.american - call.mid, p.american - put.mid


def _fit_pair(
    trial: Callable[[float], AmericanMarket], start: float, item: PairFit,
    call: AmericanQuote, put: AmericanQuote,
) -> PairFit:
    """Solve both nominal errors simultaneously with Powell's hybrid method."""
    try:
        base = trial(0.)
        state = base.at(call.ttm)
    except (ValueError, FloatingPointError):
        return replace(item, status="invalid_trial")
    # Ordinary parity only initializes the iteration. The actual residuals use A.
    approx = call.strike + (call.mid - put.mid) / state.discount
    initial = (state.forward - approx) / (state.forward * (call.ttm - start))
    cache: dict[tuple[float, float], tuple[float, float]] = {}

    def errors(x: np.ndarray) -> tuple[float, float]:
        """Rebuild the entire cash floor on every new rate trial."""
        rate, vol = map(float, x)
        if not (-1. < rate < 1. and _BRACKET[0] < vol < _BRACKET[1]):
            raise ValueError("outside candidate bounds")
        if (rate, vol) not in cache:
            cache[rate, vol] = _pair_errors(trial(rate), call, put, vol)
        return cache[rate, vol]

    try:
        result = root(errors, [np.clip(initial, -.5, .5), .2],
                      method="hybr", options={"xtol": 1e-9, "maxfev": 50})
        ec, ep = errors(result.x)
    except (ValueError, FloatingPointError):
        return replace(item, status="invalid_trial")
    except PricingError:
        return replace(item, status="pricing_error")
    rate, sigma = map(float, result.x)
    status = "ok" if result.success and max(abs(ec), abs(ep)) <= 1e-7 * base.spot else "failed_root"
    if call.strike <= trial(rate).at(call.ttm).floor:
        status = "undefined_strike"
    return replace(item, status=status, rate=rate, sigma=sigma, call_error=ec, put_error=ep)


def _rank_pairs(
    t: float, rows: list[tuple[AmericanQuote, str]], spot: float,
) -> tuple[list[PairFit], dict[float, tuple[AmericanQuote, AmericanQuote]]]:
    """Keep exclusions as well as deterministic absolute-mid-gap ranks."""
    exclusions = []
    eligible = {}
    for k, group in groupby(sorted(rows, key=lambda x: x[0].strike), key=lambda x: x[0].strike):
        entries = list(group)
        item = PairFit(t, k, tuple(q.quote_id for q, _ in entries), "missing_side")
        errors = [status for _, status in entries if status != "ok"]
        legs = {q.optiontype: q for q, _ in entries}
        if errors:
            item = replace(item, status=errors[0])
        elif len(legs) == 2:
            if all(q.bid > q.intrinsic(spot) for q in legs.values()):
                eligible[k] = (legs["C"], legs["P"])
                continue
            item = replace(item, status="bid_at_or_below_intrinsic")
        exclusions.append(item)
    ordered = sorted(eligible, key=lambda k: (abs(eligible[k][0].mid - eligible[k][1].mid), k))
    ranked = [PairFit(t, k, tuple(q.quote_id for q in eligible[k]),
                      "selected" if i <= 8 else "rank_limit", i)
              for i, k in enumerate(ordered, start=1)]
    return ranked + exclusions, eligible


def _segments(
    market: AmericanMarket | None, times: list[float], accepted: list[float],
    decisions: dict[float, tuple[int, float, str]] | None,
) -> tuple[CarrySegment, ...]:
    """Label skipped observations and distinguish interval averages from integrals."""
    rows = []
    start = previous = 0.
    for t in times:
        if decisions is None:
            source = "supplied"
        elif not accepted:
            source = "unsupported" if market is None else "paper_zero"
        elif t in accepted:
            source = "inferred"
        else:
            source = "bridged" if t < accepted[-1] else "extrapolated"
        cumulative = np.nan if market is None else market.income.integral(t)
        rate = (cumulative - previous) / (t - start)
        info = decisions[t] if decisions is not None else (0, np.nan, "supplied")
        rows.append(CarrySegment(t, source, rate, cumulative, *info))
        start, previous = t, cumulative
    return tuple(rows)


def _contract_quotes(
    market: AmericanMarket, quotes: Sequence[AmericanQuote],
) -> tuple[AmericanQuote, ...]:
    """Resolve economic expiries before screening, grouping and pricing each leg."""
    dates = {}
    anchor = None
    for t in sorted({q.ttm for q in quotes if 0. < q.ttm < np.inf}):
        expiry = market._contract_time(t)
        # Compare with the first date in the group to avoid chaining small gaps.
        if anchor is None or not _same_date(anchor, expiry):
            anchor = expiry
        dates[t] = anchor
    return tuple(
        replace(q, ttm=dates[q.ttm]) if q.ttm in dates and q.ttm != dates[q.ttm] else q
        for q in quotes
    )


def bootstrap_carry(
    market: AmericanMarket, quotes: Sequence[AmericanQuote],
    config: CarryBootstrap = CarryBootstrap(),
) -> CarryFit:
    """Estimate residual income by Appendix C.2, Algorithm 1 of Wiedemann et al. (2026).

    Parameters
    ----------
    market : AmericanMarket
        Spot, funding and declared dividend horizon. Input income is ignored.
    quotes : sequence of AmericanQuote
        Screened observations. Use both calls and puts at each selected strike.
    config : CarryBootstrap
        Strict by default. An entirely unsupported strict fit has no market.

    Returns
    -------
    CarryFit
        Up to eight pairs per expiry. Hold identified intervals fixed, bridge
        skips to the next estimate and extend the last rate to the horizon.
        Final errors use each converged pair's own volatility on the fitted curve.
        An inadmissible zero-income fallback leaves the fit unsupported.
    """
    contracts = _contract_quotes(market, quotes)
    return _bootstrap_carry(market, contracts, quote_statuses(contracts, market.horizon), config)


def _bootstrap_carry(
    market: AmericanMarket, quotes: Sequence[AmericanQuote], checks: Sequence[str],
    config: CarryBootstrap,
) -> CarryFit:
    """Fit the same dated, screened contracts used for the conversion ledger."""
    groups: dict[float, list[tuple[AmericanQuote, str]]] = {}
    for q, status in zip(quotes, checks):
        if 0 < q.ttm <= market.horizon:
            groups.setdefault(q.ttm, []).append((q, status))
    times = sorted(groups)
    accepted: list[float] = []
    yields: list[float] = []
    pairs = []
    decisions = {}
    selected = {}

    def trial(rate: float) -> AmericanMarket:
        """Continue the current candidate through the unobserved dividend tail."""
        curve = RateCurve((*accepted, market.horizon), (*yields, rate))
        return replace(market, income=curve)

    for t in times:
        ranked, eligible = _rank_pairs(t, groups[t], market.spot)
        candidates = []
        for item in ranked:
            if item.status == "selected":
                legs = eligible[item.strike]
                item = _fit_pair(trial, accepted[-1] if accepted else 0., item, *legs)
                if item.status == "ok":
                    candidates.append(item.rate)
                    selected[t, item.strike] = legs
            pairs.append(item)
        estimate, se = _consensus(candidates)
        decision = "too_few_pairs" if len(candidates) < 2 else "dispersion" if se > .01 else "ok"
        decisions[t] = (len(candidates), se, decision)
        if decision == "ok":
            accepted.append(t)
            yields.append(estimate)

    final = None
    if accepted:
        curve = RateCurve((*accepted[:-1], market.horizon), tuple(yields))
        final = replace(market, income=curve)
    elif config.paper_fallback:
        try:
            final = trial(0.)
        except (ValueError, FloatingPointError):
            decisions = {t: (n, se, "invalid_fallback") for t, (n, se, _) in decisions.items()}
    if final is not None:
        for i, item in enumerate(pairs):
            if item.status == "ok":
                ec, ep = _pair_errors(final, *selected[item.ttm, item.strike], item.sigma)
                pairs[i] = replace(item, final_call_error=ec, final_put_error=ep)
    return CarryFit(final, _segments(final, times, accepted, decisions), tuple(pairs))


@dataclass(frozen=True, slots=True)
class Expiry(CarrySegment):
    """Final market coordinates and population standard deviation of pair forwards."""

    state: MarketState | None = None
    forward_dispersion: float = np.nan


@dataclass(frozen=True, slots=True)
class ConversionRow:
    """Original quote and both coordinates, including unsupported or rejected legs."""

    quote: AmericanQuote
    status: str
    expiry: Expiry | None
    bid: Inversion
    mid: Inversion
    ask: Inversion
    pair_forward: float = np.nan
    parity_residual: float = np.nan
    forward_deviation: float = np.nan

    @property
    def pure_strike(self) -> float:
        """Return K minus D, or NaN without fitted coordinates."""
        if self.expiry is None or self.expiry.state is None:
            return np.nan
        return self.quote.strike - self.expiry.state.floor


@dataclass(frozen=True, slots=True)
class Conversion:
    """Full inversion ledger and optional ordinary OTM market chain with row keys."""

    carry: CarryFit
    expiries: tuple[Expiry, ...]
    rows: tuple[ConversionRow, ...]
    chain: OptionChain | None
    chain_ids: tuple[tuple[str, ...], ...]
    chain_status: str


def _convert(
    market: AmericanMarket | None, q: AmericanQuote, check: str, expiry: Expiry | None,
) -> ConversionRow:
    """Invert each admissible price without manufacturing bands around points."""
    if check != "ok" or market is None:
        status = check if check != "ok" else "unsupported"
        failed = Inversion(status)
        return ConversionRow(q, status, expiry, failed, failed, failed)

    def solve(price: float) -> Inversion:
        """Invert in the coordinates of the final curve."""
        return invert_american(market, q.ttm, q.strike, q.optiontype, price)

    mid = solve(q.mid)
    if q.theoretical:
        absent = Inversion("not_applicable")
        return ConversionRow(q, "point" if mid.status == "ok" else mid.status,
                             expiry, absent, mid, absent)
    bid, ask = solve(q.bid), solve(q.ask)
    status = next((p.status for p in (mid, bid, ask) if p.status != "ok"), "ok")
    if status == "ok" and not (
        bid.sigma <= mid.sigma <= ask.sigma
        and bid.european <= mid.european <= ask.european
        and bid.ordinary_iv <= mid.ordinary_iv <= ask.ordinary_iv
    ):
        status = "crossed_output"
    return ConversionRow(q, status, expiry, bid, mid, ask)


def _parity(rows: list[ConversionRow], expiries: dict[float, Expiry]) -> None:
    """Attach signed PV residuals and forward dispersion to both original legs."""
    pairs: dict[tuple[float, float], dict[str, int]] = {}
    forwards: dict[float, list[float]] = {}
    for i, row in enumerate(rows):
        if row.mid.status in ("ok", "ordinary_iv_unavailable"):
            q = row.quote
            pairs.setdefault((q.ttm, q.strike), {})[q.optiontype] = i
    for (t, k), legs in pairs.items():
        if len(legs) != 2:
            continue
        state = expiries[t].state
        c, p = rows[legs['C']].mid, rows[legs['P']].mid
        f = parity_forward(k, state.discount, c.target, p.target, c.premium, p.premium)
        forwards.setdefault(t, []).append(f)
        gap = f - state.forward
        for i in legs.values():
            rows[i] = replace(rows[i], pair_forward=f, forward_deviation=gap,
                              parity_residual=gap * state.discount)
    for t, values in forwards.items():
        expiries[t] = replace(expiries[t], forward_dispersion=float(np.std(values)))
    for i, row in enumerate(rows):
        if row.expiry is not None:
            rows[i] = replace(row, expiry=expiries[row.quote.ttm])


def _ordinary_chain(
    rows: list[ConversionRow], expiries: dict[float, Expiry],
) -> tuple[OptionChain | None, tuple[tuple[str, ...], ...], str]:
    """Require two distinct OTM strikes per slice and a common log interval."""
    slices: dict[float, list[ConversionRow]] = {t: [] for t in expiries}
    for r in rows:
        if r.status == "ok":
            q = r.quote
            if (q.strike < r.expiry.state.forward) == (q.optiontype == 'P'):
                slices[q.ttm].append(r)
    if not slices or any(len(s) < 2 for s in slices.values()):
        return None, (), "insufficient_bands"
    ordered = [sorted(s, key=lambda r: r.quote.strike) for s in slices.values()]
    strikes = [np.array([r.quote.strike for r in s]) for s in ordered]
    f = np.array([e.state.forward for e in expiries.values()])
    if max(k[0] / x for k, x in zip(strikes, f)) >= min(k[-1] / x for k, x in zip(strikes, f)):
        return None, (), "no_overlap"
    chain = OptionChain(
        ttms=np.array(list(slices)), ids=np.array([str(t) for t in slices]),
        forwards=f, discfactors=np.array([e.state.discount for e in expiries.values()]),
        strikes_ttms=strikes,
        optiontypes_ttms=[np.array([r.quote.optiontype for r in s]) for s in ordered],
        bid_ivs=[np.array([r.bid.ordinary_iv for r in s]) for s in ordered],
        ask_ivs=[np.array([r.ask.ordinary_iv for r in s]) for s in ordered],
        bid_prices=[np.array([r.bid.european for r in s]) for s in ordered],
        ask_prices=[np.array([r.ask.european for r in s]) for s in ordered],
    )
    try:
        LSVOptionChainAdapter(chain).common_log_moneyness_grid()
    except ValueError as exc:
        return None, (), str(exc)
    return chain, tuple(tuple(r.quote.quote_id for r in s) for s in ordered), "ok"


def deamericanise(
    market: AmericanMarket, quotes: Sequence[AmericanQuote], *,
    bootstrap: CarryBootstrap | None = None,
) -> Conversion:
    """Convert all admissible American observations under a single final income curve.

    Parameters
    ----------
    market : AmericanMarket
        Synchronised spot, rates, dividend horizon and supplied income.
    quotes : sequence of AmericanQuote
        Use american_quotes to align bid/ask arrays or theoretical points.
    bootstrap : CarryBootstrap, optional
        Replace supplied income by the Algorithm 1 estimate when configured.

    Returns
    -------
    Conversion
        Rows retain the submitted quote and separately inverted midpoint. The
        effective expiry groups rounding neighbours at ex-dates, the horizon
        and other submitted maturities. The optional OptionChain
        contains ordinary market bands only. Parity is measured in currency and
        in forward units. Residual income need not represent observed borrow.
    """
    contracts = _contract_quotes(market, quotes)
    checks = quote_statuses(contracts, market.horizon)
    if bootstrap is None:
        times = sorted({q.ttm for q in contracts if 0 < q.ttm <= market.horizon})
        fit = CarryFit(market, _segments(market, times, [], None), ())
    else:
        fit = _bootstrap_carry(market, contracts, checks, bootstrap)
    expiries = {
        s.ttm: Expiry(s.ttm, s.source, s.rate, s.cumulative, s.converged, s.standard_error,
                      s.decision, fit.market.at(s.ttm) if fit.market is not None else None)
        for s in fit.segments
    }
    rows = [_convert(fit.market, q, check, expiries.get(q.ttm))
            for q, check in zip(contracts, checks, strict=True)]
    _parity(rows, expiries)
    ledger = tuple(row if row.quote is q else replace(row, quote=q)
                   for row, q in zip(rows, quotes, strict=True))
    return Conversion(fit, tuple(expiries.values()), ledger, *_ordinary_chain(rows, expiries))
