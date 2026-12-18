"""Signed volatility with linear spot loading and exact OU innovations."""

from stochvolmodels.models._simulation import Dynamics, ou_dynamics
from stochvolmodels.models.gaussian_vol.factor import deterministic_variance


def dynamics(p) -> Dynamics:
    """Bind the signed volatility coordinate to the common OU step."""
    return ou_dynamics(
        p, p.theta, False, "gaussian_vol_exact_ou_trapezoidal_qvar_v1", deterministic_variance,
    )
