"""Single-asset, cash-settled autocalls with coupon memory and terminal protection."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from stochvolmodels.products.payoffs import _finite_float, _positive_float
from stochvolmodels.utils._arrays import readonly_float_array

__all__ = ("AutocallTerms",)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class AutocallTerms:
    """Remaining observations for a live note, expressed per unit of face.

    Parameters
    ----------
    observation_times : array_like
        Strictly increasing positive year fractions from valuation to each fixing.
        Exclude observations already settled or missed.
    coupon_years : array_like
        Cumulative coupon accrual from issue at each successful observation.
        Include missed coupons. For example, after two missed quarterly coupons
        the remaining accruals on a one-year note are [0.75, 1.0].
    call_barriers : float or array_like
        Trigger ratios to the original reference, constant or one per fixing.
        A successful observation redeems par plus all accrued coupons.
    put_barrier : float
        Terminal protection threshold as a fraction of the original reference.
        A final miss at or above this threshold redeems par. Below the threshold
        redemption equals the final reference ratio. Neither miss pays a coupon.
    """

    observation_times: ArrayLike
    coupon_years: ArrayLike
    call_barriers: ArrayLike = 1.0
    put_barrier: float = 0.60

    def __post_init__(self):
        times = readonly_float_array(self.observation_times, name="observation_times", ndim=1)
        accrual = readonly_float_array(self.coupon_years, name="coupon_years", ndim=1)
        calls = self.call_barriers
        if np.ndim(calls) == 0:
            calls = np.full(times.size, _positive_float(calls, "call_barriers"))
        levels = readonly_float_array(calls, name="call_barriers", ndim=1)
        if not times.size or times.shape != accrual.shape or times.shape != levels.shape:
            raise ValueError("Supply one coupon accrual and call barrier per observation")
        for values, name in ((times, "observation_times"), (accrual, "coupon_years")):
            if values[0] <= 0 or np.any(np.diff(values) <= 0):
                raise ValueError(f"{name} must be positive and strictly increasing")
        put = _positive_float(self.put_barrier, "put_barrier")
        if np.any(levels <= 0) or put > min(1.0, levels[-1]):
            raise ValueError("Require positive calls and put_barrier <= min(1, final call)")
        object.__setattr__(self, "observation_times", times)
        object.__setattr__(self, "coupon_years", accrual)
        object.__setattr__(self, "call_barriers", levels)
        object.__setattr__(self, "put_barrier", put)

    def redemption(self, ratios: ArrayLike, annual_coupon: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the zero-based payment index and undiscounted payment on each path.

        Supply one realised spot ratio per remaining fixing along the last axis.
        These contractual observations always use the exact barriers.
        """
        coupon = _finite_float(annual_coupon, "annual_coupon")
        x = np.asarray(ratios, dtype=float)
        if x.ndim == 0 or x.shape[-1] != len(self.observation_times):
            raise ValueError("Expected one spot ratio per observation on the last axis")
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Spot ratios must be finite and nonnegative")
        hit = x >= self.call_barriers
        called = np.any(hit, axis=-1)
        index = np.where(called, np.argmax(hit, axis=-1), x.shape[-1] - 1)
        final = np.where(x[..., -1] < self.put_barrier, x[..., -1], 1.0)
        return index, np.where(called, 1.0 + coupon * self.coupon_years[index], final)
