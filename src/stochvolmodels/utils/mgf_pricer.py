"""
generic analytics for option pricing using Fourier transforms of payoffs
"""

import numpy as np
from numba import njit
from typing import Tuple
from stochvolmodels.utils.config import VariableType


_PHI_CUTOFF_MULTIPLIER = 5.6


def get_phi_grid_size(vol_scaler: float) -> int:
    """Number of uniform points needed to resolve the vanilla inversion kernel."""
    if not np.isfinite(vol_scaler) or vol_scaler <= 0:
        raise ValueError("vol_scaler must be finite and positive")
    cutoff = _PHI_CUTOFF_MULTIPLIER / vol_scaler
    return max(1000, int(np.ceil(cutoff / 0.10)) + 1)


@njit(cache=False, fastmath=True)
def get_phi_grid(is_spot_measure: bool = True,
                 max_phi: int = 1000,
                 vol_scaler: float = 0.28,
                 real_phi: float = None
                 ) -> np.ndarray:
    """
    for x = log-price variable
    vol_scaler = sigma_0*sqrt(ttm) will adjust the grid size: smaller val need longer period
    default vol scaler corresponds to pricing option with vol=100% and 1m ttm = 1/12
    """
    p = np.linspace(0, _PHI_CUTOFF_MULTIPLIER / vol_scaler, max_phi)
    if is_spot_measure:
        if real_phi is None:
            real_p = -0.5
        else:
            real_p = real_phi
    else:
        if real_phi is None:
            real_p = 0.5
        else:
            real_p = real_phi
    phi_grid = real_p + 1j * p
    return phi_grid


@njit(cache=False, fastmath=True)
def get_psi_grid() -> np.ndarray:
    """
    for I = QV variable
    need a lot of step for short-dated options
    todo: find a non-uniform grid for short dated options
    """
    p = np.linspace(0, 4000, 40000)
    real_p = -0.5
    psi_grid = real_p + 1j * p
    return psi_grid


@njit(cache=False, fastmath=True)
def get_theta_grid() -> np.ndarray:
    """
    for sigma
    """
    p = np.linspace(0, 600, 5000)
    real_p = 0.0
    theta_grid = real_p + 1j * p
    return theta_grid


@njit(cache=False, fastmath=True)
def get_transform_var_grid(variable_type: VariableType = VariableType.LOG_RETURN,
                           is_spot_measure: bool = True,
                           max_phi: int = 1000,
                           vol_scaler: float = 0.28,
                           real_phi: float = None
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    compute grid for Fourier inversions
    """
    if variable_type == VariableType.LOG_RETURN:
        phi_grid = get_phi_grid(is_spot_measure=is_spot_measure,
                                max_phi=max_phi,
                                vol_scaler=vol_scaler,
                                real_phi=real_phi)
        psi_grid = np.zeros_like(phi_grid, dtype=np.complex128)
        theta_grid = np.zeros_like(phi_grid, dtype=np.complex128)

    elif variable_type == VariableType.Q_VAR:
        psi_grid = get_psi_grid()
        if is_spot_measure:
            phi_grid = np.zeros_like(psi_grid, dtype=np.complex128)
        else:
            phi_grid = np.ones_like(psi_grid, dtype=np.complex128)
        theta_grid = np.zeros_like(phi_grid, dtype=np.complex128)

    elif variable_type == VariableType.SIGMA:
        theta_grid = get_theta_grid()
        phi_grid = np.zeros_like(theta_grid, dtype=np.complex128)
        psi_grid = np.zeros_like(theta_grid, dtype=np.complex128)

    else:
        raise NotImplementedError
    return phi_grid, psi_grid, theta_grid


@njit(cache=False, fastmath=False)
def compute_integration_weights(var_grid: np.ndarray,
                                is_simpson: bool = True
                                ) -> np.ndarray:
    """
    quadrature weights for the Fourier inversion integral.

    Weights are built on the imaginary part of the transform grid, which is the
    variable of integration in the valuation formulas. Both supported composite
    rules require a finite, strictly increasing, uniformly spaced grid. Simpson
    additionally requires an odd number of points.

    Parameters
    ----------
    var_grid : np.ndarray, complex
        Transform grid. Only its imaginary part is used.
    is_simpson : bool, default True
        Simpson's rule when True, trapezoidal otherwise.

    Returns
    -------
    np.ndarray
        Weights aligned with var_grid.

    Raises
    ------
    ValueError
        If the grid is too short, non-finite, non-uniform, not increasing, or
        has an even number of points for Simpson's rule.
    """
    p = np.imag(var_grid)
    min_size = 3 if is_simpson else 2
    if len(p) < min_size:
        raise ValueError("integration grid is too short for the selected rule")
    if not np.all(np.isfinite(p)):
        raise ValueError("integration grid must contain only finite values")
    steps = p[1:] - p[:-1]
    if np.any(steps <= 0.0):
        raise ValueError("integration grid must be strictly increasing")
    spacing_tolerance = 1.0e-12 * max(1.0, np.abs(steps[0]))
    if np.any(np.abs(steps - steps[0]) > spacing_tolerance):
        raise ValueError("integration grid must be uniformly spaced")

    if is_simpson:
        if len(p) % 2 == 0:
            raise ValueError("Simpson integration requires an odd number of grid points")
        dp = 2.0*np.ones(len(p))
        dp[0] = 1.0
        dp[-1] = 1.0
        for i in range(len(p)):
            if i % 2 == 1:
                dp[i] = 4.0
        dp = ((p[1] - p[0])/3.0) * dp
    else:  # trapezoidal rule
        dp = steps[0] * np.ones(len(p))
        dp[0] = 0.5 * steps[0]
        dp[-1] = 0.5 * steps[0]
    return dp


@njit(cache=False, fastmath=True)
def _compute_legacy_pricer_weights(
    var_grid: np.ndarray, is_simpson: bool = True
) -> np.ndarray:
    """Return the historical Fourier-pricer weights without changing baselines."""
    p = np.imag(var_grid)
    if is_simpson:
        dp = 2.0 * np.ones(len(p))
        dp[0] = 1.0
        dp[-1] = 1.0
        for i in range(len(p)):
            if i % 2 == 1:
                dp[i] = 4.0
        return ((p[1] - p[0]) / 3.0) * dp
    return np.append(0.5 * (p[1] - p[0]), p[1:] - p[:-1])


@njit(cache=False, fastmath=True)
def vanilla_slice_pricer_with_mgf_grid(log_mgf_grid: np.ndarray,
                                       phi_grid: np.ndarray,
                                       forward: float,
                                       strikes: np.ndarray,
                                       optiontypes: np.ndarray,
                                       discfactor: float = 1.0,
                                       is_spot_measure: bool = True,
                                       is_simpson: bool = True
                                       ) -> np.ndarray:
    """Price vanilla options with the historical Fourier-grid weights."""
    dp = _compute_legacy_pricer_weights(var_grid=phi_grid, is_simpson=is_simpson)
    return _vanilla_slice_with_weights(
        log_mgf_grid, phi_grid, dp, forward, strikes, optiontypes, discfactor, is_spot_measure,
        legacy_sum=True,
    )


@njit(cache=False, fastmath=True)
def _vanilla_slice_with_weights(
    log_mgf_grid: np.ndarray, phi_grid: np.ndarray, dp: np.ndarray,
    forward: float, strikes: np.ndarray, optiontypes: np.ndarray,
    discfactor: float, is_spot_measure: bool, legacy_sum: bool = False,
) -> np.ndarray:
    """Invert the vanilla payoff with integration weights aligned to the supplied contour."""
    p = np.imag(phi_grid)

    if np.all(np.equal(np.abs(np.real(phi_grid)), 0.5)):  # optimized for phi = +/-0.5 + i*p
        p_payoff = (dp / np.pi) / (p * p + 0.25) + 1j * 0.0  # add zero complex part for numba
    else:
        if is_spot_measure:
            p_payoff = - (dp / np.pi) / ((phi_grid+1.0)*phi_grid)
        else:
            p_payoff = - (dp / np.pi) / ((phi_grid-1.0) * phi_grid)

    log_strikes = np.log(forward/strikes)
    option_prices = np.zeros_like(log_strikes, dtype=np.float64)
    for idx, (x, strike, type_) in enumerate(zip(log_strikes, strikes, optiontypes)):
        terms = np.real(p_payoff*np.exp(-x * phi_grid + log_mgf_grid))
        capped_option_price = np.nansum(terms) if legacy_sum else np.sum(terms)
        if is_spot_measure:
            if type_ == 'C':
                option_prices[idx] = discfactor*(forward - strike * capped_option_price)
            elif type_ == 'P':
                option_prices[idx] = discfactor*(strike - strike * capped_option_price)
            else:
                raise ValueError("not implemented")
        else:  # for inverse measure we multiply by forward
            if type_ in ['IC', 'C']:
                option_prices[idx] = forward*discfactor*(1.0 - capped_option_price)
            elif type_ in ['IP', 'P']:
                option_prices[idx] = forward*discfactor*(np.exp(-x) - capped_option_price)
            else:
                raise ValueError("not implemented")

    return option_prices


def _vanilla_slice_with_raw_weights(
    transform: np.ndarray, phi_grid: np.ndarray, dp: np.ndarray,
    forward: float, strikes: np.ndarray, optiontypes: np.ndarray, discfactor: float,
) -> np.ndarray:
    """Invert the raw money-market transform by the IJTAF capped payoff, Eq. (5.4).

    Parameters
    ----------
    transform, phi_grid : np.ndarray
        Raw E[exp(-phi X)] and corresponding nodes on Re(phi) = -1/2.
        Underflow to an exact zero contributes a zero term.
    dp : np.ndarray
        Positive integration weights for du, before payoff scaling.
    forward, strikes, optiontypes, discfactor
        Forward, strikes, C/P codes and discount factor for a single expiry.

    Returns
    -------
    np.ndarray
        Discounted premiums in input order.
    """
    phi = np.asarray(phi_grid, dtype=complex)
    values = np.asarray(transform, dtype=complex)
    weights = np.asarray(dp, dtype=float)
    if (phi.ndim != 1 or not phi.size or values.shape != phi.shape or weights.shape != phi.shape
            or not np.isfinite(phi).all() or np.any(phi.real != -0.5)
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("require aligned raw values, half-contour nodes and positive du weights")
    k = np.asarray(strikes, dtype=float)
    codes = np.asarray(optiontypes)
    if (k.ndim != 1 or k.shape != codes.shape or not np.isin(codes, ("C", "P")).all()
            or np.any(k <= 0) or not np.isfinite(k).all()
            or not np.isfinite([forward, discfactor]).all() or min(forward, discfactor) <= 0):
        raise ValueError("require positive forward, discount and strikes with C/P codes")
    if not np.isfinite(values).all():
        index = np.flatnonzero(~np.isfinite(values))[0]
        raise FloatingPointError(f"nonfinite raw transform at u={phi[index].imag:g}")
    phase, payoff = _raw_payoff_terms(phi, weights, forward, k)
    return _contract_raw(values, phase, payoff, forward, k, codes, discfactor)


def _raw_payoff_terms(phi, weights, forward, k):
    """Prepare quote phases and capped-payoff weights once per fixed contour."""
    with np.errstate(invalid="raise", over="raise", divide="raise", under="ignore"):
        payoff = (weights / np.pi) / (phi.imag**2 + 0.25)
        phase = np.exp(-np.log(forward / k)[:, None] * phi)
    return phase, payoff


def _contract_raw(values, phase, payoff, forward, k, codes, discfactor):
    """Apply the same raw price contraction to fresh or cached payoff terms."""
    with np.errstate(invalid="raise", over="raise", divide="raise", under="ignore"):
        capped = k * np.sum((phase * values).real * payoff, axis=1)
        prices = discfactor * (np.where(codes == "C", forward, k) - capped)
    if not np.isfinite(prices).all():
        raise FloatingPointError("nonfinite raw capped integral")
    return prices


@njit(cache=False, fastmath=True)
def digital_slice_pricer_with_mgf_grid(log_mgf_grid: np.ndarray,
                                       phi_grid: np.ndarray,
                                       forward: float,
                                       strikes: np.ndarray,
                                       optiontypes: np.ndarray,
                                       discfactor: float = 1.0,
                                       is_simpson: bool = True
                                       ) -> np.ndarray:
    """
    generic function for pricing digital options on the spot given the mgf grid
    mgf in x is function defined on log-price transform phi grids
    transform variable is phi_grid = real_phi + i*p
    grid can be non-uniform
    """
    dp = _compute_legacy_pricer_weights(var_grid=phi_grid, is_simpson=is_simpson)

    # we can use positive or negative phi_real
    if np.all(np.real(phi_grid) < 0.0):  # use calls
        is_all_calls = True
        p_payoff = - (dp / np.pi) / (phi_grid)  # for calls
    else:
        is_all_calls = False
        p_payoff = (dp / np.pi) / (phi_grid) # for puts

    log_strikes = np.log(forward/strikes)
    option_prices = np.zeros_like(log_strikes)
    for idx, (x, strike, type_) in enumerate(zip(log_strikes, strikes, optiontypes)):
        # compute sum using trapesoidal rule
        digital_option_price = np.nansum(np.real(p_payoff*np.exp(-x * phi_grid + log_mgf_grid)))
        if type_ == 'C':
            if is_all_calls:
                price = digital_option_price
            else:
                price = 1.0 - digital_option_price
        elif type_ == 'P':
            if is_all_calls:
                price = 1.0 - digital_option_price
            else:
                price = digital_option_price
        else:
            raise ValueError("not implemented")

        option_prices[idx] = discfactor * price

    return option_prices


#@njit(cache=False, fastmath=True)
def slice_pricer_with_mgf_grid_with_gamma(log_mgf_grid: np.ndarray,
                                          phi_grid: np.ndarray,
                                          risk_premia_gamma: float,  # risk-premia gamma
                                          ttm: float,
                                          forward: float,
                                          normalizer: float,
                                          gamma_forward: float,
                                          strikes: np.ndarray,
                                          optiontypes: np.ndarray,
                                          discfactor: float = 1.0,
                                          is_spot_measure: bool = True,
                                          is_simpson: bool = True
                                          ) -> np.ndarray:
    """
    generic function for pricing options on the spot given the mgf grid
    mgf in x is function defined on log-price transform phi grids
    transform variable is phi_grid = real_phi + i*p
    grid can be non-uniform
    using risk-premia gamma
    """
    p = np.imag(phi_grid)
    dp = _compute_legacy_pricer_weights(var_grid=phi_grid, is_simpson=is_simpson)

    if np.all(np.abs(np.real(phi_grid)-(0.5+risk_premia_gamma)) < 1e-10):  # optimized for phi = +/-0.5 + i*p
        p_payoff = (dp / np.pi) / (p * p + 0.25) + 1j * 0.0  # add zero complex part for numba
    else:
        if is_spot_measure:
            p_payoff = - (dp / np.pi) / ((phi_grid+risk_premia_gamma+1.0)*(phi_grid+risk_premia_gamma))
        else:
            p_payoff = - (dp / np.pi) / ((phi_grid-1.0) * phi_grid)

    log_strikes = np.log(forward/strikes)
    option_prices = np.zeros_like(log_strikes)
    gamma_strikes = np.power(strikes, 1.0+risk_premia_gamma)
    for idx, (x, strike, gamma_strike, type_) in enumerate(zip(log_strikes, strikes, gamma_strikes, optiontypes)):
        # compute sum using trapesoidal rule
        capped_option_price = np.nansum(np.real(p_payoff*np.exp(-x * phi_grid + log_mgf_grid)))
        if is_spot_measure:
            if type_ == 'C':
                option_prices[idx] = (gamma_forward - normalizer*gamma_strike * capped_option_price)
            elif type_ == 'P':
                option_prices[idx] = (strike - normalizer*gamma_strike * capped_option_price)
            else:
                raise ValueError("not implemented")
        else:
            raise ValueError("not implemented")

    return option_prices


@njit(cache=False, fastmath=True)
def slice_qvar_pricer_with_a_grid(log_mgf_grid: np.ndarray,
                                  psi_grid: np.ndarray,
                                  ttm: float,
                                  strikes: np.ndarray,
                                  optiontypes: np.ndarray,
                                  forward: float,
                                  discfactor: float = 1.0,
                                  is_simpson: bool = True,
                                  is_spot_measure: bool = True
                                  ) -> np.ndarray:
    """
    generic pricer of options on quadratic var using mgf
    mmg in x as function of a and phi grids
    ode_solution is computed per grid of phi
    """
    option_prices = np.zeros_like(strikes, dtype=np.float64)
    log_strikes = np.log(forward / strikes)
    dp = _compute_legacy_pricer_weights(var_grid=psi_grid, is_simpson=is_simpson)
    p_payoff = (dp / np.pi) / (psi_grid * psi_grid)
    for idx, (log_strike, strike, type_) in enumerate(zip(log_strikes, strikes, optiontypes)):
        option_price = np.nansum(np.real(p_payoff * np.exp((strike * ttm) * psi_grid + log_mgf_grid)))
        option_price = np.maximum(discfactor * option_price / ttm, 1e-10)

        if is_spot_measure:
            if type_ == 'C':
                option_prices[idx] = option_price
            else:
                raise ValueError("not implemented")
        else:
            if type_ == 'C':
                option_prices[idx] = option_price
            else:
                raise ValueError("not implemented")

    return option_prices


@njit(cache=False, fastmath=True)
def pdf_with_mgf_grid(log_mgf_grid: np.ndarray,
                      transform_var_grid: np.ndarray,
                      space_grid: np.ndarray,
                      shift: float = 0.0,
                      scale: float = 1.0,
                      is_simpson: bool = True
                      ) -> np.ndarray:
    """
    generic function for pricing options on the spot given the mgf grid
    mgf in x is function defined on log-price transform phi grids
    transform variable is phi_grid = real_phi + i*p
    grid can be non-uniform
    """
    dp = _compute_legacy_pricer_weights(
        var_grid=transform_var_grid, is_simpson=is_simpson
    ) / np.pi
    pdf = np.zeros_like(space_grid)
    z = (space_grid - shift) / scale
    for idx, x in enumerate(z):
        pdf[idx] = np.nansum(np.real(dp * np.exp(x * transform_var_grid + log_mgf_grid)))
    dx = space_grid[1] - space_grid[0]
    pdf = dx * pdf
    return pdf
