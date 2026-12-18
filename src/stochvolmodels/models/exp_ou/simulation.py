"""Log volatility with exponential spot loading and exact OU innovations."""

from stochvolmodels.models._simulation import Dynamics, ou_dynamics
from stochvolmodels.models.exp_ou.factor import deterministic_variance


def dynamics(p) -> Dynamics:
    """Bind the log volatility coordinate to the common OU step."""
    return ou_dynamics(
        p, p.m, True, "exp_ou_exact_ou_trapezoidal_qvar_v1", deterministic_variance,
    )
