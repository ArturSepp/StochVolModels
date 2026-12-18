"""One-factor adapter to the existing Heston QE-M joint transition."""

import numpy as np

from stochvolmodels.models._simulation import Dynamics
from stochvolmodels.models.heston.kernels import _qe_m_step


def dynamics(p) -> Dynamics:
    """Delegate both return and variance evolution to Andersen's corrected kernel."""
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
