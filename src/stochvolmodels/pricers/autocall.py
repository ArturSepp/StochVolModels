"""Quote and mark single-asset memory autocalls by forward lognormal quadrature."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr, roots_legendre

from stochvolmodels.products.autocall import AutocallTerms
from stochvolmodels.products.payoffs import _finite_float, _positive_float

__all__ = ("AutocallPrice", "price_autocall")


@dataclass(frozen=True, slots=True, eq=False)
class AutocallPrice:
    """PV per unit of face, with the same leading dimensions as the scenario inputs.

    The first-call weights are unconditional across the remaining dates, including
    a successful final observation. Terminal loss includes survival to maturity
    and is undiscounted. Annuity is the PV of one unit of annual coupon.
    """

    principal: np.ndarray
    annuity: np.ndarray
    first_call: np.ndarray
    terminal_loss: np.ndarray

    def pv(self, annual_coupon: ArrayLike) -> np.ndarray:
        """Mark at the contractual annual coupon in decimals, including memory."""
        coupon = np.asarray(annual_coupon, dtype=float)
        if not np.isfinite(coupon).all():
            raise ValueError("annual_coupon must be finite")
        return self.principal + self.annuity * coupon

    def issue_coupon(self, target: float = 1.0) -> np.ndarray:
        """Solve the annual coupon in decimals for a target PV per unit face."""
        target = _positive_float(target, "target")
        if np.any(self.annuity <= 0):
            raise ValueError("Cannot quote a coupon when its annuity is zero")
        return (target - self.principal) / self.annuity


@lru_cache(maxsize=8)
def _rule(order):
    """Return the Gauss-Legendre nodes and weights on [-1, 1]."""
    return roots_legendre(order)


def _grid(left, right, knots, sd, order):
    """Separate payoff kinks and resolve even a narrow transition between fixings."""
    if right <= left:
        return np.empty(0), np.empty(0)
    edges = [left, *sorted(k for k in knots if left < k < right), right]
    # Each panel spans at most four conditional standard deviations.
    sizes = np.ceil(np.diff(edges) / (4 * sd))
    if sizes.sum() * order > 100_000:
        raise ValueError("Grid too wide for the fixing gap. Split widely separated scenarios.")
    nodes, weights = _rule(order)
    bounds = np.concatenate([
        np.linspace(lo, hi, int(count), endpoint=False)
        for lo, hi, count in zip(edges[:-1], edges[1:], sizes, strict=True)
    ] + [np.array([right])])
    half = np.diff(bounds)[:, None] * 0.5
    return (bounds[:-1, None] + half * (nodes + 1)).ravel(), (half * weights).ravel()


def _propagate(mu, sd, grid, weights, alive):
    """Integrate the Gaussian transition against the previous surviving masses."""
    # Limit temporary matrix size when observation gaps differ substantially.
    size = mu.size if alive is None else len(alive)
    masses = np.empty((size, grid.size))
    block = max(1, 1_000_000 // max(mu.size, 1))
    for start in range(0, grid.size, block):
        sl = slice(start, start + block)
        z = (grid[None, sl] - mu[:, None]) / sd
        kernel = np.exp(-0.5 * z * z) * (weights[sl] / (sd * np.sqrt(2 * np.pi)))
        masses[:, sl] = kernel if alive is None else alive @ kernel
    return masses


def price_autocall(
    terms: AutocallTerms,
    spot_ratio: ArrayLike,
    discount_factors: ArrayLike,
    *,
    volatility: float,
    decrement: float = 0.0,
    overhedge: float = 0.0,
    order: int = 16,
) -> AutocallPrice:
    """Value a live autocall under constant lognormal volatility.

    Parameters
    ----------
    terms : AutocallTerms
        Remaining observation schedule with accumulated coupon years.
    spot_ratio : array_like
        Current underlying divided by its original fixing, scalar or scenarios.
    discount_factors : array_like
        Positive PV factors to the corresponding payment dates, in schedule
        order along the last axis. Leading axes broadcast against spot_ratio.
    volatility : float
        Annualised log-return volatility in decimals.
    decrement : float
        Annual continuous drag. Spot has drift minus this number under the
        pricing measure. For a spot with carry r-q set decrement to q-r.
        Discount factors are applied separately to cash flows.
    overhedge : float
        Absolute width in reference-ratio units. At zero, barriers are sharp.
        Otherwise call weights rise linearly from zero to one over the band
        immediately below each trigger. Terminal loss weights fall from one
        to zero over the band below the protection barrier.
    order : int
        Gauss-Legendre nodes per panel. Increase to check convergence.

    Returns
    -------
    AutocallPrice
        Coupon-independent PV coefficients and first-call weights. Use
        result.issue_coupon(target=0.985) for a 98.5% issue target and
        result.pv(annual_coupon) to mark an existing deal. Booking at par
        on issue day, where applicable, belongs to the account.

    Notes
    -----
    The log price moves by a normal increment of mean
    (-decrement - volatility**2 / 2) * dt and variance volatility**2 * dt.
    At each observation the mass above the call level is integrated by the
    normal CDF. Composite quadrature propagates only uncalled paths. Tails
    beyond ten unconditional standard deviations are omitted from the grid.
    """
    vol = _positive_float(volatility, "volatility")
    drag = _finite_float(decrement, "decrement")
    width = _finite_float(overhedge, "overhedge")
    if not isinstance(order, (int, np.integer)) or not 12 <= order <= 256:
        raise ValueError("order must be an integer from 12 to 256")
    call, put = terms.call_barriers, terms.put_barrier
    if not 0 <= width < min(put, call.min()) or call[-1] - width < put:
        raise ValueError("overhedge requires positive, non-overlapping terminal bands")
    t = terms.observation_times
    spot = np.asarray(spot_ratio, dtype=float)
    df = np.asarray(discount_factors, dtype=float)
    if df.ndim == 0 or df.shape[-1] != len(t):
        raise ValueError("Expected one discount factor per observation on the last axis")
    if not df.size or not np.isfinite(df).all() or np.any(df <= 0):
        raise ValueError("discount_factors must be finite and positive")
    if not spot.size or not np.isfinite(spot).all() or np.any(spot <= 0):
        raise ValueError("spot_ratio must be finite and positive")
    shape = np.broadcast_shapes(spot.shape, df.shape[:-1])
    x = np.log(spot.ravel())
    low, high = x.min(), x.max()
    drift = -drag - 0.5 * vol**2
    alive = None
    hits = np.empty((x.size, len(t)))
    for j, dt in enumerate(np.diff(t, prepend=0.0)):
        sd = vol * np.sqrt(dt)
        mu = x + drift * dt
        upper = np.log(call[j])
        tail = ndtr((mu - upper) / sd)
        hit = tail if alive is None else alive @ tail
        prior = 1.0 if alive is None else alive.sum(axis=1)
        last = j == len(t) - 1
        knots = [np.log(call[j] - width)] if width else []
        if last:
            knots.append(np.log(put))
            if width:
                knots.append(np.log(put - width))
        span = 10 * vol * np.sqrt(t[j])
        center = drift * t[j]
        x, w = _grid(low + center - span, min(high + center + span, upper), knots, sd, order)
        alive = _propagate(mu, sd, x, w, alive)
        ratios = np.exp(x)
        if width:
            ramp = np.maximum(0.0, 1.0 + (ratios - call[j]) / width)
            hit += alive @ ramp
            alive *= 1.0 - ramp
        if np.max(np.abs(prior - hit - alive.sum(axis=1))) > 1e-9:
            raise ArithmeticError("Autocall probability mass mismatch. Increase order.")
        hits[:, j] = hit
        if last:
            knocked_in = np.clip((put - ratios) / width, 0, 1) if width else ratios < put
            loss = alive @ ((1.0 - ratios) * knocked_in)

    hits = np.broadcast_to(hits.reshape(spot.shape + (len(t),)), shape + (len(t),))
    loss = np.broadcast_to(loss.reshape(spot.shape), shape)
    # Every survivor redeems on the last date. A final hit adds only coupons.
    principal = df[..., -1] * (1.0 - loss)
    principal += ((df[..., :-1] - df[..., -1:]) * hits[..., :-1]).sum(axis=-1)
    annuity = (df * hits * terms.coupon_years).sum(axis=-1)
    return AutocallPrice(principal, annuity, hits, loss)
