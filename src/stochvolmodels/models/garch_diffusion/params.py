"""GARCH diffusion with mean-reverting variance and multiplicative noise."""

from __future__ import annotations

from dataclasses import dataclass

from stochvolmodels.models.base import ModelParams


@dataclass
class GarchDiffusionParams(ModelParams):
    """s = sqrt(V), dV = kappa (theta - V) dt + volvol V dZ."""

    v0: float
    theta: float
    kappa: float
    volvol: float
    rho: float
