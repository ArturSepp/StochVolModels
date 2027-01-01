"""Pure-stock curves and events for provisional American pricing.

Years run from observation. One dividend horizon covers every expiry. There
are no further distributions in the model beyond that horizon. See Wiedemann,
Jacquier and Gonon (2026), equations (1)–(16), for the pure-stock coordinates.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

from stochvolmodels.utils.config import OptionType


def _option_code(side: str) -> str:
    """Unwrap SVM payoff codes before NumPy or Black pricing receives them."""
    return side.value if isinstance(side, OptionType) else side


def _same_date(a: float, b: float) -> bool:
    """Identify rounding of the same year fraction at calendar precision."""
    return abs(a - b) <= 16 * np.finfo(float).eps * max(1., abs(a), abs(b))


@dataclass(frozen=True, slots=True)
class RateCurve:
    """Piecewise constant continuously compounded instantaneous rates.

    Parameters
    ----------
    times : tuple of float
        Strictly increasing positive interval ends in years.
    rates : tuple of float
        Annual decimal rates, starting at time zero. No extrapolation.
    """

    times: tuple[float, ...]
    rates: tuple[float, ...]
    _prefix: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Detach input vectors and store cumulative integrals at left endpoints."""
        times, rates = tuple(map(float, self.times)), tuple(map(float, self.rates))
        if not times or len(times) != len(rates) or not np.isfinite(times + rates).all():
            raise ValueError("supply equally sized finite interval ends and rates")
        lengths = np.diff((0.,) + times)
        if np.any(lengths <= 0):
            raise ValueError("interval ends must be positive and strictly increasing")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "_prefix", (0.,) + tuple(np.cumsum(lengths * rates)[:-1]))

    def integral(self, t: float) -> float:
        """Integrate the annual rate over [0, t]."""
        if not 0 <= t <= self.times[-1]:
            raise ValueError("time outside curve coverage")
        i = bisect_left(self.times, t)
        start = self.times[i - 1] if i else 0.
        return float(self._prefix[i] + (t - start) * self.rates[i])


@dataclass(frozen=True, slots=True)
class Dividend:
    """At time in years apply S_after = (1 - fraction) * S_before - cash per share."""

    time: float
    cash: float = 0.
    fraction: float = 0.

    def __post_init__(self) -> None:
        """Check the ex-date and the proportional and nominal amounts."""
        if not np.isfinite((self.time, self.cash, self.fraction)).all() or (
            self.time <= 0 or self.cash < 0 or not 0 <= self.fraction < 1
        ):
            raise ValueError("require time > 0, cash >= 0 and 0 <= fraction < 1")


@dataclass(frozen=True, slots=True)
class MarketState:
    """Discount P, growth R, forward F, cash floor D and pure forward H."""

    discount: float
    growth: float
    forward: float
    floor: float
    pure_forward: float


@dataclass(frozen=True, slots=True)
class AmericanMarket:
    """Deterministic carry and an ordered ex-date schedule, in nominal currency.

    Parameters
    ----------
    spot : float
        Observed price per share.
    rates, income : RateCurve
        Risk-free rate and residual income yield. Positive income lowers the forward.
    horizon : float
        Last covered date in years, including cash flows after earlier expiries.
    dividends : tuple of Dividend
        One distribution per date. Expiry settlement uses the ex-dividend spot.
    """

    spot: float
    rates: RateCurve
    income: RateCurve
    horizon: float
    dividends: tuple[Dividend, ...] = ()
    _dates: tuple[float, ...] = field(init=False, repr=False)
    _factors: tuple[float, ...] = field(init=False, repr=False)
    _cash: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Rebuild all proportional factors and remaining cash on any curve change."""
        if not np.isfinite(self.spot) or not np.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("require a finite spot and positive finite horizon")
        self.rates.integral(self.horizon)
        self.income.integral(self.horizon)
        events = tuple(self.dividends)
        dates = tuple(d.time for d in events)
        factors = [1.]
        cash = []
        previous = 0.
        for event in events:
            t = event.time
            if not previous < t <= self.horizon or _same_date(previous, t):
                raise ValueError("ex-dates must be distinct, ordered and within the horizon")
            factors.append(factors[-1] * (1 - event.fraction))
            growth = factors[-1] * np.exp(self.rates.integral(t) - self.income.integral(t))
            if not 0 < growth < np.inf:
                raise ValueError("invalid growth at dividend")
            cash.append(event.cash / growth)
            previous = t
        remaining = tuple(np.cumsum(cash[::-1])[::-1]) + (0.,)
        if not self.spot > remaining[0]:
            raise ValueError("spot must exceed the present value of remaining cash")
        object.__setattr__(self, "dividends", events)
        object.__setattr__(self, "_dates", dates)
        object.__setattr__(self, "_factors", tuple(factors))
        object.__setattr__(self, "_cash", remaining)

    def _contract_time(self, ttm: float) -> float:
        """Anchor a rounded expiry to an ex-date or the horizon before validation."""
        if not np.isfinite(ttm) or ttm <= 0.:
            return ttm
        for date in self._dates:
            if _same_date(ttm, date):
                return date
        return self.horizon if _same_date(ttm, self.horizon) else ttm

    def at(self, t: float, *, left: bool = False) -> MarketState:
        """Return P, R, F, D and H at t in years, after events unless left is true.

        The cash suffix uses post-event growth at each payment. Multiplication by
        current growth gives D(t) on the requested side of an event. See Wiedemann
        et al. (2026), equations (1)–(16).
        """
        if not 0 <= t <= self.horizon:
            raise ValueError("time outside declared dividend horizon")
        i = (bisect_left if left else bisect_right)(self._dates, t)
        r = self.rates.integral(t)
        discount = np.exp(-r)
        growth = self._factors[i] * np.exp(r - self.income.integral(t))
        pure = growth * (self.spot - self._cash[0])
        floor = growth * self._cash[i]
        if not (0 < pure < np.inf and 0 < discount < np.inf and np.isfinite(pure + floor)):
            raise ValueError("require positive finite pure forward and discount")
        return MarketState(discount, growth, pure + floor, floor, pure)
