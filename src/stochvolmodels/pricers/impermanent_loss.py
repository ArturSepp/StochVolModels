"""Undiscounted V3 liquidity P&L under BSM and the LogSV transform.

Lipton, Lucic and Sepp (2025), Section 5. Protection pays the negative of
P&L. The BSM kernels cover funded and borrowed positions. The LogSV transform
prices borrowed positions at a fixed maturity. Prices are quote per base,
time is in years and volatility is annualised in decimal units. Supply the
forward and apply discounting separately. Pool fees and financing are excluded.
"""

import numpy as np
from numba import njit
import vanilla_option_pricers as vop
from vanilla_option_pricers import ncdf, npdf
from vanilla_option_pricers.black_scholes import is_intrinsic

from stochvolmodels.models.logsv.affine_expansion import (
    ExpansionOrder,
    compute_logsv_a_mgf_grid,
    get_expansion_n,
)
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.utils.mgf_pricer import (
    compute_integration_weights,
    digital_slice_pricer_with_mgf_grid,
    get_transform_var_grid,
    vanilla_slice_pricer_with_mgf_grid,
)


@njit
def compute_bsm_il_value(p0: float,
                         p1: float,
                         pa: float,
                         pb: float,
                         ttm: float,
                         vol: float,
                         usd_notional: float = 1.0,
                         is_borrowed: bool = True
                         ) -> float:
    """Return expected IL P&L under BSM with zero rates/carry (Prop. 5.2).

    Parameters
    ----------
    p0 : float
        Initial price, strictly inside the range for V3.
    p1 : float
        Forward price for the payment date.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    ttm : float
        Years to payment.
    vol : float
        Annualised decimal volatility.
    usd_notional : float, optional
        Initial LP value in quote tokens.
    is_borrowed : bool, optional
        Use borrowed P&L if true and funded P&L otherwise.

    Returns
    -------
    float
        Expected P&L in quote tokens. Negate it for protection.
    """
    square_root = compute_bsm_square_root_payoff(p0=p1, pa=pa, pb=pb, ttm=ttm, vol=vol)

    bsm_put = vop.compute_bsm_vanilla_price(
        forward=p1, strike=pa, ttm=ttm, vol=vol, optiontype='P'
    )
    bsm_call = vop.compute_bsm_vanilla_price(
        forward=p1, strike=pb, ttm=ttm, vol=vol, optiontype='C'
    )

    digital_put = vop.compute_bsm_digital_price(
        forward=p1, strike=pa, ttm=ttm, vol=vol, optiontype='P'
    )
    digital_call = vop.compute_bsm_digital_price(
        forward=p1, strike=pb, ttm=ttm, vol=vol, optiontype='C'
    )

    sp0 = np.sqrt(p0)
    spa = np.sqrt(pa)
    spb = np.sqrt(pb)

    if is_borrowed:
        linear = -sp0*(p1/p0+1.0)
    else:
        linear = -p1/spb + p0/spb-2.0*sp0

    payoff = 2.0*square_root + linear + \
             - (1.0 / spa) * bsm_put + (1.0 / spb) * bsm_call \
             + 2.0 * spa * digital_put + 2.0 * spb * digital_call

    notional0 = 1.0 / (2.0*sp0-p0/spb-spa)
    payoff = (notional0 * usd_notional) * payoff
    return payoff


@njit
def compute_bsm_il_delta(p0: float,
                         p1: float,
                         pa: float,
                         pb: float,
                         ttm: float,
                         vol: float,
                         notional: float,
                         is_borrowed: bool = True
                         ) -> float:
    """Return the forward derivative of IL P&L (Corollary 5.3).

    Parameters
    ----------
    p0 : float
        Initial price, strictly inside the range for V3.
    p1 : float
        Forward price for the payment date.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    ttm : float
        Years to payment.
    vol : float
        Annualised decimal volatility.
    notional : float
        Initial LP value in quote tokens.
    is_borrowed : bool, optional
        Use borrowed P&L if true and funded P&L otherwise.

    Returns
    -------
    float
        Forward delta in base units. Protection delta has the opposite sign.
    """
    square_root = compute_bsm_square_root_payoff_delta(p0=p1, pa=pa, pb=pb, ttm=ttm, vol=vol)

    bsm_put = vop.compute_bsm_vanilla_delta(
        forward=p1, strike=pa, ttm=ttm, vol=vol, optiontype='P'
    )
    bsm_call = vop.compute_bsm_vanilla_delta(
        forward=p1, strike=pb, ttm=ttm, vol=vol, optiontype='C'
    )

    digital_put = vop.compute_bsm_digital_delta(
        forward=p1, strike=pa, ttm=ttm, vol=vol, optiontype='P'
    )
    digital_call = vop.compute_bsm_digital_delta(
        forward=p1, strike=pb, ttm=ttm, vol=vol, optiontype='C'
    )

    spa = np.sqrt(pa)
    spb = np.sqrt(pb)
    sp0 = np.sqrt(p0)

    if is_borrowed:
        linear_a = -1.0 / sp0
    else:
        linear_a = -1.0 / spb

    payoff = 2.0*square_root + linear_a + \
             -(1.0 / spa) * bsm_put + (1.0 / spb) * bsm_call \
             + 2.0 * spa * digital_put + 2.0 * spb * digital_call

    notional0 = 1.0 / (2.0 * sp0 - p0 / spb - spa)
    payoff = (notional*notional0) * payoff

    return payoff


@njit
def compute_bsm_square_root_payoff(p0: float,
                                   pa: float,
                                   pb: float,
                                   ttm: float,
                                   vol: float
                                   ) -> float:
    """Price the in-range square-root term of Proposition 5.2.

    Parameters
    ----------
    p0 : float
        Forward price.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    ttm : float
        Years to payment.
    vol : float
        Annualised decimal volatility.

    Returns
    -------
    float
        Expected square root of terminal price inside the open range.
    """
    if is_intrinsic(ttm=ttm, vol=vol):
        if pa < p0 < pb:
            price = np.sqrt(p0)
        else:
            price = 0.0
    else:
        x_a = np.log(pa / p0)
        x_b = np.log(pb / p0)

        s_ttm = vol * np.sqrt(ttm)
        d1 = x_b / s_ttm
        d2 = x_a / s_ttm
        price = np.sqrt(p0) * np.exp(-s_ttm*s_ttm/8.0) * (ncdf(d1) - ncdf(d2))
    return price


@njit
def compute_bsm_square_root_payoff_delta(p0: float,
                                         pa: float,
                                         pb: float,
                                         ttm: float,
                                         vol: float
                                         ) -> float:
    """Differentiate the square-root term of Corollary 5.3.

    Parameters
    ----------
    p0 : float
        Forward price.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    ttm : float
        Years to payment.
    vol : float
        Annualised decimal volatility.

    Returns
    -------
    float
        Forward derivative of the in-range square-root value.
    """
    if is_intrinsic(ttm=ttm, vol=vol):
        if pa < p0 < pb:
            delta = 0.5/np.sqrt(p0)
        else:
            delta = 0.0
    else:
        x_a = np.log(pa / p0)
        x_b = np.log(pb / p0)
        s_ttm = vol * np.sqrt(ttm)
        d1 = x_b / s_ttm
        d2 = x_a / s_ttm
        term1 = (0.5/np.sqrt(p0)) * (ncdf(d1) - ncdf(d2))
        term2 = (1.0/(s_ttm*np.sqrt(p0))) * (npdf(d1) - npdf(d2))
        delta = np.exp(-s_ttm*s_ttm/8.0) * (term1 - term2)
    return delta

compute_bsm_il_value_vector = np.vectorize(compute_bsm_il_value)
compute_bsm_il_delta_vector = np.vectorize(compute_bsm_il_delta)


def logsv_il_pricer(params: LogSvParams,
                    ttm: float,
                    p1: float,  # can price on range of forwards
                    p0: float,
                    pa: float,
                    pb: float,
                    is_stiff_solver: bool = False,
                    expansion_order: ExpansionOrder = ExpansionOrder.SECOND,
                    vol_scaler: float = None,
                    notional: float = 1000000
                    ) -> float:
    """Price borrowed IL P&L under LogSV by transform integration.

    Parameters
    ----------
    params : LogSvParams
        LogSV parameters.
    ttm : float
        Years to payment.
    p1 : float
        Forward price for the payment date.
    p0 : float
        Initial price, strictly inside the range for V3.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    is_stiff_solver : bool, optional
        Select the stiff expansion solver.
    expansion_order : ExpansionOrder, optional
        Order of the log transform expansion.
    vol_scaler : float, optional
        Grid scale. The default uses initial volatility and maturity.
    notional : float, optional
        Initial value in quote tokens.

    Returns
    -------
    float
        Undiscounted expected borrowed P&L in quote tokens.
    """
    # starting values
    if vol_scaler is None:  # Fix the scale in calibration to keep the grid independent of v0.
        vol_scaler = params.sigma0 * np.sqrt(np.minimum(np.min(ttm), 0.5 / 12.0))

    # for vanilla call and put
    # Composite Simpson integration requires an odd number of transform-grid points.
    phi_grid, psi_grid, theta_grid = get_transform_var_grid(
        vol_scaler=vol_scaler,
        real_phi=-0.4,
        max_phi=1001,
    )
    a_t0 = np.zeros((phi_grid.shape[0], get_expansion_n(expansion_order)), dtype=np.complex128)

    a_t0, log_mgf_grid = compute_logsv_a_mgf_grid(ttm=ttm,
                                                  phi_grid=phi_grid,
                                                  psi_grid=psi_grid,
                                                  theta_grid=theta_grid,
                                                  a_t0=a_t0,
                                                  expansion_order=expansion_order,
                                                  is_stiff_solver=is_stiff_solver,
                                                  **params.to_dict())

    vanilla_option_prices = vanilla_slice_pricer_with_mgf_grid(log_mgf_grid=log_mgf_grid,
                                                               phi_grid=phi_grid,
                                                               forward=p1,
                                                               strikes=np.array([pa, pb]),
                                                               optiontypes=np.array(['P', 'C']),
                                                               discfactor=1.0)
    bsm_put, bsm_call = vanilla_option_prices[0], vanilla_option_prices[1]

    digital_options = digital_slice_pricer_with_mgf_grid(log_mgf_grid=log_mgf_grid,
                                                         phi_grid=phi_grid,
                                                         forward=p1,
                                                         strikes=np.array([pa, pb]),
                                                         optiontypes=np.array(['P', 'C']),
                                                         discfactor=1.0)
    digital_put, digital_call = digital_options[0], digital_options[1]

    square_root = square_root_payoff_pricer_with_mgf_grid(log_mgf_grid=log_mgf_grid,
                                                          phi_grid=phi_grid,
                                                          forward=p1,
                                                          pa=pa,
                                                          pb=pb,
                                                          discfactor=1.0)

    sp0 = np.sqrt(p0)
    spa = np.sqrt(pa)
    spb = np.sqrt(pb)

    linear = sp0*(p1/p0+1.0)

    payoff = -2.0*square_root + linear + \
             (1.0 / spa) * bsm_put - (1.0 / spb) * bsm_call \
             -2.0 * spa * digital_put -2.0 * spb * digital_call

    notional0 = 1.0 / (2.0*sp0-p0/spb-spa)
    payoff = - (notional0*notional)*payoff
    return payoff


logsv_il_pricer_vector = np.vectorize(logsv_il_pricer, doc='Vectorized `logsv_il_pricer`')


@njit(cache=False, fastmath=True)
def square_root_payoff_pricer_with_mgf_grid(log_mgf_grid: np.ndarray,
                                            phi_grid: np.ndarray,
                                            forward: float,
                                            pa: float,
                                            pb: float,
                                            discfactor: float = 1.0,
                                            is_simpson: bool = True
                                            ) -> np.ndarray:
    """Integrate the in-range square-root payoff on a log-return transform grid.

    Parameters
    ----------
    log_mgf_grid : ndarray
        Log moment generating function on the contour.
    phi_grid : ndarray
        Complex transform contour.
    forward : float
        Forward price.
    pa, pb : float
        Positive lower and upper prices of the liquidity range.
    discfactor : float, optional
        Payment discount factor.
    is_simpson : bool, optional
        Use Simpson weights on an odd grid.

    Returns
    -------
    float
        Discounted value of the in-range square-root payoff.
    """
    dp = compute_integration_weights(var_grid=phi_grid, is_simpson=is_simpson)

    x = np.log(forward)
    xa = np.log(pa)
    xb = np.log(pb)
    p_payoff = (np.exp( (phi_grid+0.5)*xb - phi_grid*x) - np.exp((phi_grid+0.5)*xa - phi_grid*x))
    p_payoff = (dp / np.pi) * p_payoff / (phi_grid+0.5)
    option_price = discfactor * np.nansum(np.real(p_payoff*np.exp(log_mgf_grid)))
    return option_price
