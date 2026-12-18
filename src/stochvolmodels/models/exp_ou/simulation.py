"""Simulate exponential OU volatility under the money-market measure.

Advance log volatility with the exact OU transition in years and recover
positive annualised volatility by exponentiation. The return uses the
initial loading for leverage and the trapezoidal variance area for the
residual. With zero noise the deterministic integral replaces that area.
Refine time to assess return bias even with an exact factor endpoint.
"""

from stochvolmodels.models._simulation import Dynamics, ou_dynamics
from stochvolmodels.models.exp_ou.factor import deterministic_variance
from .params import ExpOUParams


def dynamics(p: ExpOUParams) -> Dynamics:
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : ExpOUParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        OU transition in log levels with exponential spot loading.
    """
    return ou_dynamics(
        p, p.m, exponential=True,
        scheme="exp_ou_exact_ou_trapezoidal_qvar_v1",
        deterministic_variance=deterministic_variance,
    )
