"""Terminal Uniswap V2/V3 inventories, P&L and static protection at a fixed maturity.

Lipton, Lucic and Sepp (2025), Sections 3 and 4. Prices are quote tokens per
base token. With liquidity L and bounded price c, V3 inventory is
x = L (1/sqrt(c) - 1/sqrt(pb)), y = L (sqrt(c) - sqrt(pa)).
Protection pays the negative of IL P&L. Funded P&L can have either sign.
Omit both bounds for V2. Pricing, financing and pool fees are outside this module.
"""

import numpy as np
from numpy.typing import ArrayLike


def lp_units(
    p: ArrayLike,
    liquidity: float,
    pa: float | None = None,
    pb: float | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return base and quote token units (Lemma 3.1, V2 limit when unbounded).

    Parameters
    ----------
    p : array_like
        Terminal price or grid of prices in quote tokens per base token.
    liquidity : float
        Pool liquidity L.
    pa, pb : float, optional
        Lower and upper prices for V3. Omit both for full-range V2.

    Returns
    -------
    tuple of float or ndarray
        Base units x and quote units y at each price.
    """
    p = np.asarray(p, dtype=float)
    if np.any(p <= 0.0):
        raise ValueError("Prices must be positive.")
    if pa is None and pb is None:
        return liquidity / np.sqrt(p), liquidity * np.sqrt(p)
    if pa is None or pb is None or not 0.0 < pa < pb:
        raise ValueError("Provide either two ordered positive bounds or neither.")
    root = np.sqrt(np.clip(p, pa, pb))
    return liquidity * (1.0 / root - 1.0 / np.sqrt(pb)), liquidity * (root - np.sqrt(pa))


def initial_position(
    p0: float,
    notional: float = 1.0,
    pa: float | None = None,
    pb: float | None = None,
) -> tuple[float, float, float]:
    """Return initial base units, quote units and liquidity (Eqs. 39-40).

    Parameters
    ----------
    p0 : float
        Initial price, strictly inside the range for V3.
    notional : float, optional
        Initial value in quote tokens.
    pa, pb : float, optional
        Lower and upper prices for V3. Omit both for full-range V2.

    Returns
    -------
    tuple of float
        Initial base units, quote units and liquidity.
    """
    if p0 <= 0.0 or notional <= 0.0:
        raise ValueError("Initial price and notional must be positive.")
    if (pa is not None or pb is not None) and not (pa is not None and pb is not None
                                                and 0.0 < pa < p0 < pb):
        raise ValueError("The initial price must be strictly inside the V3 range.")
    x, y = lp_units(p0, 1.0, pa, pb)
    liquidity = notional / (p0 * x + y)
    return float(liquidity * x), float(liquidity * y), float(liquidity)


def il_payoff(
    p: ArrayLike,
    p0: float,
    pa: float | None = None,
    pb: float | None = None,
    notional: float = 1.0,
    borrowed: bool = True,
) -> float | np.ndarray:
    """Return funded/borrowed P&L from token holdings (Eqs. 23, 25, 41, 45).

    Parameters
    ----------
    p : array_like
        Terminal price or grid of prices in quote tokens per base token.
    p0 : float
        Initial price, strictly inside the range for V3.
    pa, pb : float, optional
        Lower and upper prices for V3. Omit both for full-range V2.
    notional : float, optional
        Initial value in quote tokens.
    borrowed : bool, optional
        Subtract the change in value of the initial base holding if true.

    Returns
    -------
    float or ndarray
        Terminal P&L in quote tokens before fees.
    """
    x0, y0, liquidity = initial_position(p0, notional, pa, pb)
    x, y = lp_units(p, liquidity, pa, pb)
    p = np.asarray(p, dtype=float)
    pnl = p * x + y - (p0 * x0 + y0)
    return pnl - x0 * (p - p0) if borrowed else pnl


def il_decomposition(
    p: ArrayLike,
    p0: float,
    pa: float,
    pb: float,
    notional: float = 1.0,
    borrowed: bool = True,
) -> float | np.ndarray:
    """Return V3 P&L using corrected Props. 3.5-3.6: L*(u0+2*u_half+u1).

    Parameters
    ----------
    p : array_like
        Terminal price or grid of prices in quote tokens per base token.
    p0 : float
        Initial price, strictly inside the range for V3.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    notional : float, optional
        Initial value in quote tokens.
    borrowed : bool, optional
        Subtract the change in value of the initial base holding if true.

    Returns
    -------
    float or ndarray
        Terminal P&L from linear, square-root and tail payoffs.
    """
    _, _, liquidity = initial_position(p0, notional, pa, pb)
    p = np.asarray(p, dtype=float)
    root = np.sqrt(p) * ((p >= pa) & (p <= pb))
    tails = (-np.maximum(pa - p, 0.0) / np.sqrt(pa)
             + np.maximum(p - pb, 0.0) / np.sqrt(pb)
             + 2.0 * np.sqrt(pa) * (p < pa) + 2.0 * np.sqrt(pb) * (p > pb))
    linear = (-p / np.sqrt(p0) - np.sqrt(p0) if borrowed else
              -p / np.sqrt(pb) + p0 / np.sqrt(pb) - 2.0 * np.sqrt(p0))
    return liquidity * (linear + 2.0 * root + tails)


def static_hedge(
    p0: float,
    pa: float,
    pb: float,
    put_strikes: ArrayLike,
    call_strikes: ArrayLike,
    notional: float = 1.0,
    borrowed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return option weights for IL protection (Prop. 4.1).

    Both strictly increasing grids include p0 as the final put and first call strike.
    Interior weights are slope differences. They linearly interpolate the protection
    payoff between strikes. Include strikes outside both bounds for exact tail slopes.
    Funded protection has signed weights. Borrowed protection has long-option weights.

    Parameters
    ----------
    p0 : float
        Initial price, strictly inside the range for V3.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    put_strikes, call_strikes : array_like
        Increasing put and call strike grids, each including the entry price.
    notional : float, optional
        Initial value in quote tokens.
    borrowed : bool, optional
        Subtract the change in value of the initial base holding if true.

    Returns
    -------
    tuple of ndarray
        Put and call quantities on the supplied grids.
    """
    puts, calls = np.asarray(put_strikes, dtype=float), np.asarray(call_strikes, dtype=float)
    if (puts.ndim != 1 or calls.ndim != 1 or len(puts) < 2 or len(calls) < 2
            or np.any(np.diff(puts) <= 0.0) or np.any(np.diff(calls) <= 0.0)
            or puts[-1] != p0 or calls[0] != p0 or puts[0] <= 0.0):
        raise ValueError("Use increasing positive grids ending/starting at p0.")
    put_slopes = np.diff(il_payoff(puts, p0, pa, pb, notional, borrowed)) / np.diff(puts)
    call_slopes = -np.diff(il_payoff(calls, p0, pa, pb, notional, borrowed)) / np.diff(calls)
    put_weights = np.r_[0.0, -np.diff(put_slopes), put_slopes[-1]]
    call_weights = np.r_[call_slopes[0], np.diff(call_slopes), 0.0]
    return put_weights, call_weights


def hedge_payoff(
    p: ArrayLike,
    put_strikes: ArrayLike,
    call_strikes: ArrayLike,
    put_weights: ArrayLike,
    call_weights: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return long puts, long calls and their total terminal payoff.

    Parameters
    ----------
    p : array_like
        Terminal price or grid of prices in quote tokens per base token.
    put_strikes, call_strikes : array_like
        Increasing put and call strike grids, each including the entry price.
    put_weights, call_weights : array_like
        Option quantities in grid order.

    Returns
    -------
    tuple of ndarray
        Put, call and total payoffs in quote tokens.
    """
    p = np.asarray(p, dtype=float)
    puts = np.sum(np.maximum(np.asarray(put_strikes)[:, None] - p, 0.0)
                  * np.asarray(put_weights)[:, None], axis=0)
    calls = np.sum(np.maximum(p - np.asarray(call_strikes)[:, None], 0.0)
                   * np.asarray(call_weights)[:, None], axis=0)
    return puts, calls, puts + calls
