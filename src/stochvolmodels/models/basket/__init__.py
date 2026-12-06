"""Correlated deterministic local-volatility equity basket dynamics."""

from stochvolmodels.models.basket.model import CorrelatedLocalVolModel

from .forward_curve import extend_forward_curve

__all__ = ("CorrelatedLocalVolModel", "extend_forward_curve")
