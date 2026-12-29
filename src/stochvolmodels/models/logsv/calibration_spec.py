"""Encode LogSV parameters, box bounds and martingale or moment inequalities.

LogSvParameterCodec and build_logsv_constraints specify the feasible set for
Eq. (6.3), sum_n w_n (sigma_n^model - sigma_n^market)^2, in Sepp and Rakhmonov
(2023). The caller supplies the variance-swap fit. This module runs no optimizer.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.utils.funcs import to_flat_np_array


class LogsvModelCalibrationType(Enum):
    """
    Select the LogSV parameters to fit.

    PARAMS4 is the setup of Sec. 6.2, where kappa1 and kappa2 are estimated
    beforehand from volatility autocorrelation and held fixed. The article
    reports kappa1 = 2.21 and kappa2 = 2.18 for Bitcoin.
    """
    PARAMS4 = 1  # v0, theta, beta, volvol; kappa1, kappa2 are set externally
    PARAMS5 = 2  # v0, theta, kappa1, beta, volvol
    PARAMS6 = 3  # v0, theta, kappa1, kappa2, beta, volvol
    PARAMS_WITH_VARSWAP_FIT = 4  # beta, volvol; kappa1, kappa2 are set externally; term structure of varswap is fit


class ConstraintsType(Enum):
    """
    Select the inequalities imposed during calibration.

    MMA_MARTINGALE imposes kappa2 >= beta, which by Theorem 3.7(1) makes Z_t a
    martingale under the MMA measure and by Theorem 3.6 makes Q and the inverse
    measure equivalent. INVERSE_MARTINGALE imposes the stronger kappa2 >= 2 beta
    of Theorem 3.7(2), needed for R_t to be a martingale under the inverse
    measure. Sec. 6.2 calibrates Bitcoin under this constraint. The MOMENT4
    variants add kappa >= 1.5 vartheta^2, the n = 4 diagonal stability condition
    c(4) - 4 kappa < 0 of the moment generator in Eq. (3.48), which keeps the
    fourth moment of the volatility finite.
    """
    UNCONSTRAINT = 1
    MMA_MARTINGALE = 2  # kappa_2 >= beta
    INVERSE_MARTINGALE = 3  # kappa_2 >= 2.0*beta
    MMA_MARTINGALE_MOMENT4 = 4  # kappa_2 >= beta &
    INVERSE_MARTINGALE_MOMENT4 = 5  # kappa_2 >= 2.0*beta


# Keep the historical pickle paths and the qualified annotations of the public facade.
LogsvModelCalibrationType.__module__ = "stochvolmodels.pricers.logsv_pricer"
ConstraintsType.__module__ = "stochvolmodels.pricers.logsv_pricer"


@dataclass(frozen=True)
class LogSvParameterCodec:
    """Translate between optimizer vectors and LogSV parameter objects.

    Args:
        params0: Starting parameters, including all fixed coordinates.
        params_min: Lower bounds on free coordinates.
        params_max: Upper bounds on free coordinates.
        calibration_type: Coordinates fitted by the optimizer.
        varswap_strikes: Annualized volatility quotes indexed by maturity, if used.
        fit_backbone: Bootstrap the diffusion loadings for the variance-swap mode.
    """

    params0: LogSvParams
    params_min: LogSvParams
    params_max: LogSvParams
    calibration_type: LogsvModelCalibrationType
    varswap_strikes: pd.Series | None
    fit_backbone: Callable[..., pd.Series]

    def parse(self, pars: np.ndarray) -> LogSvParams:
        """Decode the free coordinates in optimizer order.

        Args:
            pars: Trial values of the free parameters.

        Returns:
            Model parameters with fixed coordinates and any fitted loadings.

        Raises:
            NotImplementedError: The selected parameterization has no decoder.
        """
        if self.calibration_type == LogsvModelCalibrationType.PARAMS4:
            return LogSvParams(
                sigma0=pars[0],
                theta=pars[1],
                kappa1=self.params0.kappa1,
                kappa2=self.params0.kappa2,
                beta=pars[2],
                volvol=pars[3],
                H=self.params0.H,
                nodes=self.params0.nodes,
                weights=self.params0.weights,
            )
        if self.calibration_type == LogsvModelCalibrationType.PARAMS5:
            return LogSvParams(
                sigma0=pars[0],
                theta=pars[1],
                kappa1=pars[2],
                kappa2=None,
                beta=pars[3],
                volvol=pars[4],
                H=self.params0.H,
                nodes=self.params0.nodes,
                weights=self.params0.weights,
            )
        if self.calibration_type == LogsvModelCalibrationType.PARAMS_WITH_VARSWAP_FIT:
            fit_params = LogSvParams(
                sigma0=self.params0.sigma0,
                theta=self.params0.theta,
                kappa1=self.params0.kappa1,
                kappa2=self.params0.kappa2,
                beta=pars[0],
                volvol=pars[1],
                H=self.params0.H,
                nodes=self.params0.nodes,
                weights=self.params0.weights,
            )
            vol_backbone = self.fit_backbone(
                log_sv_params=fit_params,
                varswap_strikes=self.varswap_strikes,
            )
            fit_params.set_vol_backbone(vol_backbone=vol_backbone)
            return fit_params
        raise NotImplementedError(f"{self.calibration_type}")

    def initial_and_bounds(self) -> tuple[np.ndarray, tuple[tuple[float, float], ...]]:
        """Build the optimizer inputs for the selected mode.

        Returns:
            Starting vector and a matching pair of bounds for each component.

        Raises:
            NotImplementedError: The selected parameterization has no bounds.
        """
        if self.calibration_type == LogsvModelCalibrationType.PARAMS4:
            p0 = np.array(
                [
                    self.params0.sigma0,
                    self.params0.theta,
                    self.params0.beta,
                    self.params0.volvol,
                ]
            )
            bounds = (
                (self.params_min.sigma0, self.params_max.sigma0),
                (self.params_min.theta, self.params_max.theta),
                (self.params_min.beta, self.params_max.beta),
                (self.params_min.volvol, self.params_max.volvol),
            )
            return p0, bounds
        if self.calibration_type == LogsvModelCalibrationType.PARAMS5:
            p0 = np.array(
                [
                    self.params0.sigma0,
                    self.params0.theta,
                    self.params0.kappa1,
                    self.params0.beta,
                    self.params0.volvol,
                ]
            )
            bounds = (
                (self.params_min.sigma0, self.params_max.sigma0),
                (self.params_min.theta, self.params_max.theta),
                (self.params_min.kappa1, self.params_max.kappa1),
                (self.params_min.beta, self.params_max.beta),
                (self.params_min.volvol, self.params_max.volvol),
            )
            return p0, bounds
        if self.calibration_type == LogsvModelCalibrationType.PARAMS_WITH_VARSWAP_FIT:
            p0 = np.array([self.params0.beta, self.params0.volvol])
            bounds = (
                (self.params_min.beta, self.params_max.beta),
                (self.params_min.volvol, self.params_max.volvol),
            )
            return p0, bounds
        raise NotImplementedError(f"{self.calibration_type}")


def _compute_logsv_calibration_weights(
    option_chain: OptionChain,
    market_vols: np.ndarray,
    is_vega_weighted: bool,
    is_unit_ttm_vega: bool,
) -> np.ndarray:
    """Build the flattened objective weights of Eq. (6.3).

    Args:
        option_chain: Market quotes grouped by expiry.
        market_vols: Flattened market implied volatilities.
        is_vega_weighted: Use normalized vegas instead of unit weights.
        is_unit_ttm_vega: Use unit time when computing vegas.

    Returns:
        One weight per quote in expiry and strike order.
    """
    if not is_vega_weighted:
        return np.ones_like(market_vols)

    vegas_ttms = option_chain.get_chain_vegas(is_unit_ttm_vega=is_unit_ttm_vega)
    normalized_vegas = [vegas_ttm / sum(vegas_ttm) for vegas_ttm in vegas_ttms]
    return to_flat_np_array(normalized_vegas)


def build_logsv_constraints(
    codec: LogSvParameterCodec,
    constraints_type: ConstraintsType,
) -> dict | tuple[dict, dict] | None:
    """Build SLSQP inequalities for the selected LogSV constraints.

    Args:
        codec: Decode each trial vector before evaluating the inequalities.
        constraints_type: Selected martingale and fourth-moment conditions.

    Returns:
        A single inequality, a pair of inequalities or None for box bounds alone.

    Raises:
        NotImplementedError: The constraint type is unknown.
    """

    def martingale_measure(pars: np.ndarray) -> float:
        """Return the money-market martingale margin, kappa2 minus beta."""
        params = codec.parse(pars)
        return params.kappa2 - params.beta

    def inverse_measure(pars: np.ndarray) -> float:
        """Return the inverse-measure martingale margin, kappa2 minus twice beta."""
        params = codec.parse(pars)
        return params.kappa2 - 2.0 * params.beta

    def vol_4thmoment_finite(pars: np.ndarray) -> float:
        """Return the fourth-moment stability margin for the trial parameters."""
        params = codec.parse(pars)
        kappa = params.kappa1 + params.kappa2 * params.theta
        return kappa - 1.5 * params.vartheta2

    if constraints_type == ConstraintsType.UNCONSTRAINT:
        return None
    if constraints_type == ConstraintsType.MMA_MARTINGALE:
        return {"type": "ineq", "fun": martingale_measure}
    if constraints_type == ConstraintsType.INVERSE_MARTINGALE:
        return {"type": "ineq", "fun": inverse_measure}
    if constraints_type == ConstraintsType.MMA_MARTINGALE_MOMENT4:
        return (
            {"type": "ineq", "fun": martingale_measure},
            {"type": "ineq", "fun": vol_4thmoment_finite},
        )
    if constraints_type == ConstraintsType.INVERSE_MARTINGALE_MOMENT4:
        return (
            {"type": "ineq", "fun": inverse_measure},
            {"type": "ineq", "fun": vol_4thmoment_finite},
        )
    raise NotImplementedError(f"{constraints_type}")
