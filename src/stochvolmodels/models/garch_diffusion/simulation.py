"""Log-variance backward Euler for the GARCH diffusion."""

from stochvolmodels.models._simulation import Dynamics, log_dynamics
from stochvolmodels.models.garch_diffusion.factor import deterministic_variance


def dynamics(p) -> Dynamics:
    """Use the variance target in the log drift and square-root spot loading."""
    return log_dynamics(
        p, "garch_log_bem_trapezoidal_qvar_v1", p.v0, p.kappa, 0.0, p.volvol, p.rho,
        0.5, deterministic_variance,
    )
