"""LogSV simulation with two distinct time discretisations.

For one-factor money-market paths, dynamics uses an implicit drift step in
log volatility with total noise hypot(beta, volvol). The return shock has
correlation beta divided by this total when positive. The variance area
uses trapezoidal endpoints or the deterministic integral at zero noise.
Refine time with common draws to distinguish bias from sampling error.

The legacy terminal simulator uses the explicit log-volatility scheme of
Sepp and Rakhmonov (2023), Eq. (3.59). Its chain generator draws standard
normals in W0 then W1 order for each time interval. The terminal kernel
scales these normals by the square root of the step in years.
"""

from typing import TYPE_CHECKING, Tuple, Optional
import numpy as np
from numba import njit
from numba.typed import List
from stochvolmodels.utils.funcs import set_time_grid

if TYPE_CHECKING:
    from stochvolmodels.models._simulation import Dynamics
    from .params import LogSvParams


@njit(cache=False, fastmath=False)
def simulate_logsv_x_vol_terminal(
    ttm: float,
    x0: np.ndarray,
    sigma0: np.ndarray,
    qvar0: np.ndarray,
    theta: float,
    kappa1: float,
    kappa2: float,
    beta: float,
    volvol: float,
    vol_backbone_eta: float = 1.0,
    is_spot_measure: bool = True,
    nb_path: int = 100000,
    nb_steps_per_year: int = 360,
    W0: Optional[np.ndarray] = None,
    W1: Optional[np.ndarray] = None,
    dt: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate terminal log return, volatility and integrated variance.

    Implements the discretization of Corollary 3.5, Eq. (3.59): the log-price
    X_t of Eq. (3.16), the log-volatility L_t of Eq. (3.55) and the quadratic
    variance I_t of Eq. (3.12), driven by two independent Brownian motions
    W^(0) and W^(1). Under the inverse measure the sign of the X drift flips, per
    the dynamics of Eq. (3.36).

    Parameters
    ----------
    ttm : float
        Horizon in years.
    x0, sigma0, qvar0 : np.ndarray
        Initial values, either length-one arrays or full path vectors,
        so that a chain can be simulated maturity by maturity from the previous
        terminal state.
    theta, kappa1, kappa2, beta, volvol : float
        Model parameters of Eq. (3.12).
    vol_backbone_eta : float, default 1.0
        Deterministic loading on price diffusion; theta is unchanged. 1.0 is the core model.
    is_spot_measure : bool, default True
        MMA measure when True, inverse measure when False.
    nb_path : int, default 100000
        Number of paths. Figs. 6 and 9 use 400,000.
    nb_steps_per_year : int, default 360
        Steps per year.
    W0, W1 : Optional[np.ndarray], default None
        Independent standard normals of shape (steps, nb_path). Supply
        both with dt or omit both. The kernel multiplies each by sqrt(dt).
    dt : Optional[float], default None
        Step size matching W0 and W1 when those are supplied.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Terminal log-return, volatility and quadratic variance, each of length
        nb_path.
    """
    if x0.shape[0] == 1:  # initial value
        x0 = np.full(nb_path, x0[0])
    else:
        assert x0.shape[0] == nb_path

    if qvar0.shape[0] == 1:  # broadcast the supplied initial or continuing state
        qvar0 = np.full(nb_path, qvar0[0])
    else:
        assert qvar0.shape[0] == nb_path

    if sigma0.shape[0] == 1:
        sigma0 = sigma0 * np.ones(nb_path)
    else:
        assert sigma0.shape[0] == nb_path
    if W0 is None and W1 is None:
        nb_steps1, dt, grid_t = set_time_grid(ttm=ttm, nb_steps_per_year=nb_steps_per_year)
        # print(f"nb_steps1={nb_steps1}, dt={dt}")
        sdt = np.sqrt(dt)
        W0_ = sdt * np.random.normal(0, 1, size=(nb_steps1, nb_path))
        W1_ = sdt * np.random.normal(0, 1, size=(nb_steps1, nb_path))
    else:
        sdt = np.sqrt(dt)
        W0_ = sdt * W0
        W1_ = sdt * W1

    if is_spot_measure:
        alpha, adj = -1.0, 0.0
    else:
        alpha, adj = 1.0, beta * vol_backbone_eta  # ? vol_backbone_eta

    vartheta2 = beta * beta + volvol * volvol
    vol_backbone_eta2 = vol_backbone_eta * vol_backbone_eta
    vol_var = np.log(sigma0)
    for t_, (w0, w1) in enumerate(zip(W0_, W1_)):
        sigma0_2dt = vol_backbone_eta2 * sigma0 * sigma0 * dt
        x0 = x0 + alpha * 0.5 * sigma0_2dt + vol_backbone_eta * sigma0 * w0
        vol_var = (
            vol_var
            + (
                (kappa1 * theta / sigma0 - kappa1)
                + kappa2 * (theta - sigma0)
                + adj * sigma0
                - 0.5 * vartheta2
            )
            * dt
            + beta * w0
            + volvol * w1
        )
        sigma0 = np.exp(vol_var)
        qvar0 = qvar0 + 0.5 * (sigma0_2dt + vol_backbone_eta2 * sigma0 * sigma0 * dt)

    return x0, sigma0, qvar0


def get_randoms_for_chain_valuation(
    ttms: np.ndarray, nb_path: int = 100000, nb_steps_per_year: int = 360, seed: int = 10
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Draw standard normals for repeatable chain revaluation with a local RandomState.

    Parameters
    ----------
    ttms : np.ndarray
        Increasing maturities in years. Each interval starts at the previous expiry.
    nb_path : int
        Number of simulated paths.
    nb_steps_per_year : int
        Base frequency used separately on each interval.
    seed : int
        Local seed. The global NumPy generator is unchanged.

    Returns
    -------
    tuple of three lists
        Return and residual standard normal matrices, each shaped (steps, paths),
        and the scalar time step in years for each interval. Pass corresponding
        entries directly to simulate_logsv_x_vol_terminal without pre-scaling.
    """
    rng = np.random.RandomState(seed)
    W0s = List()
    W1s = List()
    dts = List()
    ttm0 = 0.0
    for ttm in ttms:
        # qqq
        nb_steps_, dt, grid_t = set_time_grid(ttm=ttm - ttm0, nb_steps_per_year=nb_steps_per_year)
        W0s.append(rng.normal(0, 1, size=(nb_steps_, nb_path)))
        W1s.append(rng.normal(0, 1, size=(nb_steps_, nb_path)))
        dts.append(dt)
        ttm0 = ttm
    return W0s, W1s, dts


def dynamics(p: "LogSvParams") -> "Dynamics":
    """Bind the family transition for the shared Monte Carlo driver.

    Parameters
    ----------
    p : LogSvParams
        Validated money-market parameters with time measured in years.

    Returns
    -------
    Dynamics
        Implicit log-volatility step for Eq. (3.12) with no rough-kernel inputs.
    """
    from stochvolmodels.models._simulation import log_dynamics
    from stochvolmodels.models.logsv.factor import deterministic_variance

    if p.nodes is not None or p.weights is not None:
        raise ValueError("one-factor LogSV does not support rough-kernel nodes or weights")
    eta = np.hypot(p.beta, p.volvol)
    rho = p.beta/eta if eta else 0.0
    kind = "linear" if p.kappa2 == 0 else "quadratic"
    return log_dynamics(
        p, f"logsv_{kind}_log_bem_trapezoidal_qvar_v1", p.sigma0, p.kappa1, p.kappa2,
        eta, rho, 1.0, deterministic_variance,
    )
