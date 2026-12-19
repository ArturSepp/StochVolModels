"""Outright forward pillars in native currency, including last-slope extension."""

import numpy as np


def extend_forward_curve(times, levels, horizon):
    """Append a required horizon using the last slope of log forward versus time.

    Times and horizon use the same unit. Levels may be one series or a
    (pillar, asset) matrix. Interior nodes are preserved exactly.
    """
    t = np.asarray(times, dtype=float)
    f = np.asarray(levels, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or f.ndim not in (1, 2)
        or f.shape[0] != len(t)
        or not np.all(np.isfinite(f) & (f > 0))
        or not np.isfinite(horizon)
        or horizon < 0
    ):
        raise ValueError("require ordered pillars from zero, positive forwards and finite horizon")
    if horizon <= t[-1]:
        return t.copy(), f.copy()
    slope = np.log(f[-1] / f[-2]) / (t[-1] - t[-2])
    end = f[-1] * np.exp(slope * (horizon - t[-1]))
    if not np.all(np.isfinite(end) & (end > 0)):
        raise ValueError("extended forward outside floating-point range")
    return np.r_[t, horizon], np.concatenate((f, np.expand_dims(end, 0)), axis=0)
