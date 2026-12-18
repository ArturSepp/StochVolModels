"""Simulate the GARCH diffusion in log variance under the money-market measure.

The driver advances log(V) with an implicit drift step to preserve positive
variance. The return uses sqrt(V) at the start for leverage and trapezoidal
variance for the residual. Zero noise uses the deterministic trajectory.
Use time refinement to distinguish drift and area bias from sampling error.
"""

from stochvolmodels.models._simulation import Dynamics, log_dynamics
from stochvolmodels.models.garch_diffusion.factor import deterministic_variance
from .params import GarchDiffusionParams


def dynamics(p: GarchDiffusionParams) -> Dynamics:
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : GarchDiffusionParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        Log-variance step with spot loading equal to the square root of variance.
    """
    return log_dynamics(
        p, "garch_log_bem_trapezoidal_qvar_v1", p.v0, p.kappa, 0.0, p.volvol, p.rho,
        0.5, deterministic_variance,
    )
