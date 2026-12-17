"""Three-halves variance dynamics with a quadratic restoring drift."""

from __future__ import annotations

from dataclasses import dataclass

from stochvolmodels.models.base import ModelParams


@dataclass
class ThreeHalvesParams(ModelParams):
    """s = sqrt(V), dV = (a V - c V²) dt + volvol V^(3/2) dZ."""

    v0: float
    a: float
    c: float
    volvol: float
    rho: float
