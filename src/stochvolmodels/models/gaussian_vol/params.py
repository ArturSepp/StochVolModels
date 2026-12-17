"""Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign."""

from __future__ import annotations

from dataclasses import dataclass

from stochvolmodels.models.base import ModelParams


@dataclass
class GaussianVolParams(ModelParams):
    """Signed loading s = Y with dY = kappa (theta - Y) dt + volvol dZ."""

    sigma0: float
    theta: float
    kappa: float
    volvol: float
    rho: float
