"""Simulate signed Gaussian volatility under the money-market measure.

The driver stores the annualised loading s itself. Each step draws its
exact OU endpoint, retaining the sign in the return shock. It uses the
left loading for leverage and trapezoidal variance for the residual.
With zero noise the step uses the deterministic variance integral.
Refine time to assess return error separately from Monte Carlo sampling.
"""

from stochvolmodels.models._simulation import Dynamics, ou_dynamics
from stochvolmodels.models.gaussian_vol.factor import deterministic_variance
from .params import GaussianVolParams


def dynamics(p: GaussianVolParams) -> Dynamics:
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : GaussianVolParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        OU transition with signed spot loading and variance s².
    """
    return ou_dynamics(
        p, p.theta, exponential=False,
        scheme="gaussian_vol_exact_ou_trapezoidal_qvar_v1",
        deterministic_variance=deterministic_variance,
    )
