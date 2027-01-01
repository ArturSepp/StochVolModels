"""Screened American quotes, Black coordinates and exercise-adjusted parity.

Prices are nominal per share. Pure stock uses H = F - D and K - D while
ordinary Black uses F and K. See Wiedemann, Jacquier and Gonon (2026),
equations (1)–(16). No exercise engine or provider-specific filters enter here.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
import vanilla_option_pricers as vop

from stochvolmodels.data.american import MarketState, _option_code


@dataclass(frozen=True, slots=True)
class AmericanQuote:
    """One screened C/P observation, or an explicitly marked exact model point."""

    quote_id: str
    ttm: float
    strike: float
    optiontype: str
    bid: float
    ask: float
    theoretical: bool = False

    def __post_init__(self) -> None:
        """Keep plain payoff codes for pairing and chain arrays, including invalid legs."""
        object.__setattr__(self, "optiontype", _option_code(self.optiontype))

    @property
    def mid(self) -> float:
        """Return the nominal arithmetic midpoint, without any weighting."""
        return .5 * self.bid + .5 * self.ask

    def intrinsic(self, spot: float) -> float:
        """Immediate exercise value per share at the synchronised spot."""
        return max((spot - self.strike) * (1 if self.optiontype == 'C' else -1), 0.)


def american_quotes(
    ids: Sequence[str], ttms: ArrayLike, strikes: ArrayLike, sides: Sequence[str], *,
    bids: ArrayLike | None = None, asks: ArrayLike | None = None, prices: ArrayLike | None = None,
) -> tuple[AmericanQuote, ...]:
    """Align screened vectors without reordering or dropping invalid observations.

    Parameters
    ----------
    ids, ttms, strikes, sides : one-dimensional arrays
        Stable string keys, years, nominal strikes and C or P.
    bids, asks : array_like, optional
        Nominal market bands. A locked market is never an exact observation.
    prices : array_like, optional
        Exact theoretical prices, mutually exclusive with market bands.

    Returns
    -------
    tuple of AmericanQuote
        Records in input order. Conversion attaches rejection reasons by position.
    """
    exact = prices is not None
    if exact:
        if bids is not None or asks is not None:
            raise ValueError("use prices alone for theoretical values")
        bids = asks = prices
    elif bids is None or asks is None:
        raise ValueError("supply bids and asks together")
    vectors = [np.asarray(x, dtype=float) for x in (ttms, strikes, bids, asks)]
    if (np.ndim(ids) != 1 or np.shape(sides) != (len(ids),)
            or any(v.shape != (len(ids),) for v in vectors)):
        raise ValueError("aligned one-dimensional vectors required")
    t, k, b, a = vectors
    return tuple(
        AmericanQuote(key, float(t[i]), float(k[i]), sides[i], float(b[i]), float(a[i]), exact)
        for i, key in enumerate(ids)
    )


def quote_statuses(quotes: Sequence[AmericanQuote], horizon: float) -> tuple[str, ...]:
    """Check keys and contracts before pricing. Reject all copies of an ambiguous leg."""
    ids = Counter(q.quote_id for q in quotes)
    legs = Counter((q.ttm, q.strike, q.optiontype) for q in quotes)

    def check(q: AmericanQuote) -> str:
        """Return the first structural reason. Exercise checks are per price."""
        if not isinstance(q.quote_id, str) or not q.quote_id.strip():
            return "invalid_id"
        if ids[q.quote_id] != 1:
            return "duplicate_id"
        if not 0 < q.ttm <= horizon or not 0 < q.strike < np.inf or q.optiontype not in ('C', 'P'):
            return "invalid_contract"
        if legs[q.ttm, q.strike, q.optiontype] != 1:
            return "duplicate_leg"
        if not 0 < q.bid < np.inf or not 0 < q.ask < np.inf:
            return "invalid_price"
        if q.bid > q.ask:
            return "crossed"
        if q.theoretical and q.bid != q.ask:
            return "invalid_point"
        if not q.theoretical and q.bid == q.ask:
            return "locked"
        return "ok"

    return tuple(map(check, quotes))


@dataclass(frozen=True, slots=True)
class EuropeanViews:
    """Corrected observation, shifted Black cross-check and two annual decimal IVs."""

    status: str
    european: float
    shifted_price: float
    pure_iv: float
    ordinary_iv: float


def european_views(
    state: MarketState, ttm: float, strike: float, optiontype: str, european: float,
    sigma: float,
) -> EuropeanViews:
    """Re-invert the corrected PV at the original strike and verify its Black price.

    Parameters
    ----------
    state : MarketState
        Discount, original forward F, remaining cash D and pure forward H.
    ttm, strike, optiontype : float, float, str
        Positive years, original strike and C/P side.
    european, sigma : float
        Observed price less signed premium and the pure-stock inversion result.

    Returns
    -------
    EuropeanViews
        The shifted value uses equations (1)–(16) of Wiedemann et al. (2026).
        A strike at or below D has a deterministic payoff in this European view.
    """
    optiontype = _option_code(optiontype)
    if optiontype not in ('C', 'P') or not (0 < ttm < np.inf and 0 < strike < np.inf):
        raise ValueError("invalid European contract")
    f, d = state.forward, state.discount
    if strike <= state.floor:
        pv = d * (f - strike) if optiontype == 'C' else 0.
        return EuropeanViews("undefined_strike", european, pv, np.nan, np.nan)
    if not 0 < sigma < np.inf:
        return EuropeanViews("missing_iv", european, np.nan, np.nan, np.nan)
    shifted = vop.compute_bsm_vanilla_price(
        state.pure_forward, strike - state.floor, ttm, sigma, optiontype, d,
    )
    intrinsic = d * max((f - strike) * (1 if optiontype == 'C' else -1), 0.)
    bound = d * (f if optiontype == 'C' else strike)
    if intrinsic < european < bound:
        ordinary = vop.infer_bsm_implied_vol(
            forward=f, ttm=ttm, strike=strike, given_price=european,
            discfactor=d, optiontype=optiontype, tol=1e-12, vol_lower=1e-8, vol_upper=5.,
        )
        if 0 < ordinary < np.inf:
            check = vop.compute_bsm_vanilla_price(f, strike, ttm, ordinary, optiontype, d)
            if abs(check - european) <= 1e-7 * d * f:
                return EuropeanViews("ok", european, shifted, sigma, ordinary)
    return EuropeanViews("ordinary_iv_unavailable", european, shifted, sigma, np.nan)


def parity_forward(
    strike: float, discount: float, call: float, put: float,
    call_premium: float, put_premium: float,
) -> float:
    """Infer F from C minus P net of their signed exercise premia, all in PV units."""
    if not 0 < discount < np.inf:
        raise ValueError("positive finite discount required")
    return strike + (call - put - call_premium + put_premium) / discount
