"""Heston paths under the money-market measure using the QE-M transition.

Andersen (2008), Sections 3.2 and 4.3.2, matches the first two conditional
variance moments and corrects the log-return drift. Retain any zero atom.
The kernel uses equal endpoint weights for integrated variance, with an
exact integral at zero volvol. The conditional estimator sets the residual
normal to zero and integrates its variance separately. Refine the step
to check discretisation bias beyond the reported sampling error.
"""

import numpy as np

from stochvolmodels.models._simulation import Dynamics
from stochvolmodels.models.heston.kernels import _qe_m_step
from .params import HestonParams


def dynamics(p: HestonParams) -> Dynamics:
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : HestonParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        Joint log-return and variance transition using the shared Heston kernel.
    """
    def levels(variance):
        """Recover annualized volatility without flooring the atom at zero."""
        return variance, np.sqrt(variance)

    def prepare(start, h, count):
        """Bind time step and correction for deterministic variance paths."""
        decay = np.exp(-p.kappa*h)
        source = -p.theta*np.expm1(-p.kappa*h)

        def step(v, z, u, index):
            """Use zero orthogonal shock to extract the exact conditional mean."""
            end = v.copy()
            dx = np.zeros_like(v)
            area = np.zeros_like(v)
            _qe_m_step(dx, end, area, p.theta, p.kappa, p.rho, p.volvol, h, z,
                       np.zeros_like(v) if u is None else u)
            residual = area if p.volvol == 0 else (1-p.rho**2)*area
            if p.volvol != 0 and source == 0:
                residual = np.where(v*decay == 0, area, residual)
            return end, dx, residual, area

        return step

    return Dynamics("heston_qe_m_trapezoidal_qvar_v1", p.v0, levels, prepare)
