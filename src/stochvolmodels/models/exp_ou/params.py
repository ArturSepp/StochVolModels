"""Exponential Ornstein–Uhlenbeck volatility with a log-level target."""

from __future__ import annotations

from dataclasses import dataclass

from stochvolmodels.models.base import ModelParams


@dataclass
class ExpOUParams(ModelParams):
    """s = exp(Y), dY = kappa (m - Y) dt + volvol dZ. The mean m is in log units."""

    sigma0: float
    m: float
    kappa: float
    volvol: float
    rho: float
