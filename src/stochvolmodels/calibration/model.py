"""Fit LogSV parameters to option chains with SLSQP.

LogSvCalibrationObjective evaluates Eq. (6.3) of Sepp and Rakhmonov (2023),
sum_n w_n (sigma_n^model - sigma_n^market)^2, on finite, nonzero-weight quotes.
calibrate_logsv returns a CalibrationResult. Pricing kernels and controlled
Fourier validation remain in the pricers layer.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
import warnings

import numpy as np

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.logsv.calibration_spec import (
    ConstraintsType,
    LogSvParameterCodec,
    LogsvModelCalibrationType,
    _compute_logsv_calibration_weights,
    build_logsv_constraints,
)
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pricers import logsv_pricer as logsv
from stochvolmodels.pricers._fourier_calibration import (
    FourierCalibration, validate_calibration_options,
)
from stochvolmodels.pricers.logsv_pricer import CalibrationEngine
from stochvolmodels.pricers.model_pricer import CalibrationError, validate_optimization_result
from stochvolmodels.utils import _fourier_quadrature as quadrature
from stochvolmodels.utils import mgf_pricer as mgfp
from stochvolmodels.utils.funcs import to_flat_np_array


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted LogSV parameters and diagnostics already available from the fit.

    Classical fits count the final validation in the objective evaluations.
    Controlled Fourier fits report the last optimizer's loss and evaluation
    count, excluding independent grid validation. Missing diagnostics are None.

    Attributes:
        params: Fitted model parameters.
        objective: Weighted loss of Eq. (6.3).
        success: Solver convergence flag.
        message: Solver termination message.
        evaluations: Number of objective calls.
        invalid_evaluations: Number of rejected calls when available.
        weights: Flat quote weights in chain order.
    """

    params: LogSvParams
    objective: float | None
    success: bool | None
    message: str | None
    evaluations: int | None
    invalid_evaluations: int | None
    weights: np.ndarray


@dataclass
class LogSvCalibrationObjective:
    """Evaluate Eq. (6.3) with a fixed transform grid or fixed random inputs.

    Args:
        pricer: LogSV pricing facade.
        option_chain: Chain with the calibration quotes.
        codec: Map a trial vector to model parameters.
        market_vols: Flattened market implied volatilities.
        weights: One weight per quote.
        calibration_engine: Analytic or fixed-random Monte Carlo valuation.
        vol_scaler: Fixed analytic grid scale.
        random_inputs: Brownian draws and time steps for Monte Carlo.
        max_phi: Number of transform nodes.
        historical_backbone_order: Use quoted order for the loading schedule.
    """

    pricer: logsv.LogSVPricer
    option_chain: OptionChain
    codec: LogSvParameterCodec
    market_vols: np.ndarray
    weights: np.ndarray
    calibration_engine: CalibrationEngine
    vol_scaler: float
    random_inputs: tuple | None
    max_phi: int | None = None
    historical_backbone_order: bool = False
    evaluations: int = field(default=0, init=False)
    invalid_evaluations: int = field(default=0, init=False)
    first_error: str = field(default="", init=False)
    last_error: str = field(default="", init=False)

    def __call__(self, pars: np.ndarray, args: np.ndarray | None) -> float:
        """Record each evaluation, including rejected trials.

        Args:
            pars: Trial vector of free coordinates.
            args: Unused optimizer argument.

        Returns:
            Weighted squared error or a finite penalty for a numerical failure.

        Raises:
            CalibrationError: The chain has no active market quotes.
            ValueError: Model and market have different quote counts.
            NotImplementedError: The pricing engine or parameter mode is unsupported.
        """
        self.evaluations += 1
        try:
            return self._evaluate(pars)
        except FloatingPointError as error:
            self.invalid_evaluations += 1
            self.last_error = str(error)
            if not self.first_error:
                self.first_error = self.last_error
            # A finite penalty permits SLSQP to retreat to a valid trial. It is
            # never accepted as a final fit without independent revaluation.
            return 1.0e12

    def _evaluate(self, pars: np.ndarray) -> float:
        """Value all active quotes and reject any nonfinite model residual."""
        params = self.codec.parse(pars)

        if self.calibration_engine == CalibrationEngine.ANALYTIC:
            model_vols = self.pricer.compute_model_ivols_for_chain(
                option_chain=self.option_chain,
                params=params,
                vol_scaler=self.vol_scaler,
                max_phi=self.max_phi,
                historical_backbone_order=self.historical_backbone_order,
            )
        elif self.calibration_engine == CalibrationEngine.MC:
            W0s, W1s, dts = self.random_inputs
            option_prices_ttm, _ = logsv.logsv_mc_chain_pricer_fixed_randoms(
                ttms=self.option_chain.ttms,
                forwards=self.option_chain.forwards,
                discfactors=self.option_chain.discfactors,
                strikes_ttms=self.option_chain.strikes_ttms,
                optiontypes_ttms=self.option_chain.optiontypes_ttms,
                W0s=W0s,
                W1s=W1s,
                dts=dts,
                v0=params.sigma0,
                theta=params.theta,
                kappa1=params.kappa1,
                kappa2=params.kappa2,
                beta=params.beta,
                volvol=params.volvol,
                vol_backbone_etas=params.get_vol_backbone_etas(ttms=self.option_chain.ttms),
            )
            model_vols = self.option_chain.compute_model_ivols_from_chain_data(
                model_prices=option_prices_ttm
            )
        elif self.calibration_engine == CalibrationEngine.ROUGH_MC:
            raise NotImplementedError('Use RoughLogSVPricer; wider rough calibration remains gated')
        else:
            raise NotImplementedError(f"{self.calibration_engine}")

        flat_vols = to_flat_np_array(model_vols)
        if flat_vols.shape != self.market_vols.shape:
            raise ValueError("LogSV model and market volatility vectors have different shapes")
        # Preserve omission of missing market quotes and zero-weight observations,
        # but never omit a failed model valuation at a usable market quote.
        active = np.isfinite(self.market_vols) & np.isfinite(self.weights) & (self.weights != 0)
        if not np.any(active):
            raise CalibrationError("LogSV calibration has no finite nonzero-weight market quotes")
        if not np.all(np.isfinite(flat_vols[active])):
            raise FloatingPointError("LogSV model returned nonfinite IVs at usable market quotes")
        with np.errstate(over="ignore", invalid="ignore"):
            loss = np.sum(self.weights[active] * np.square(flat_vols[active] - self.market_vols[active]))
        if not np.isfinite(loss):
            raise FloatingPointError("LogSV calibration objective is nonfinite")
        return float(loss)


def calibrate_logsv(
    pricer: logsv.LogSVPricer,
    option_chain: OptionChain,
    params0: LogSvParams,
    warning_stacklevel: int = 2,
    /,
    *,
    params_min: LogSvParams = LogSvParams(
        sigma0=0.1, theta=0.1, kappa1=0.25, kappa2=0.25, beta=-3.0, volvol=0.2,
    ),
    params_max: LogSvParams = LogSvParams(
        sigma0=1.5, theta=1.5, kappa1=10.0, kappa2=10.0, beta=3.0, volvol=3.0,
    ),
    is_vega_weighted: bool = True,
    is_unit_ttm_vega: bool = False,
    model_calibration_type: LogsvModelCalibrationType = LogsvModelCalibrationType.PARAMS5,
    constraints_type: ConstraintsType = ConstraintsType.UNCONSTRAINT,
    calibration_engine: CalibrationEngine = CalibrationEngine.ANALYTIC,
    nb_path: int = 100000,
    nb_steps: int = 360,
    seed: int = 10,
    vol_scaler: float | None = None,
    max_phi: int | None = None,
    historical_backbone_order: bool = False,
    fourier: Mapping[str, object] | Literal["legacy"] | None = None,
    use_analytic_gradient: bool | None = None,
    **kwargs,
) -> CalibrationResult:
    """Minimize the weighted implied volatility loss in Eq. (6.3).

    Args:
        pricer: LogSV facade used to reprice the chain.
        option_chain: Market strikes, expiries, forwards and implied volatilities.
        params0: Initial parameters and coordinates to hold fixed.
        warning_stacklevel: Caller depth for numerical rejection warnings.
        params_min: Lower bounds on free parameters.
        params_max: Upper bounds on free parameters.
        is_vega_weighted: Normalize each expiry's vegas or use unit weights.
        is_unit_ttm_vega: Use unit time for vega calculations.
        model_calibration_type: Select free coordinates and the variance-swap fit.
        constraints_type: Martingale and moment inequalities.
        calibration_engine: Analytic or fixed-random Monte Carlo valuation.
        nb_path: Number of simulated paths.
        nb_steps: Monte Carlo time steps per year.
        seed: Local seed for the reused random draws.
        vol_scaler: Fixed transform scale, by default from the first ATM quote.
        max_phi: Fixed transform node count for classical inversion.
        historical_backbone_order: Carry coefficients in quoted expiry order.
        fourier: A controlled grid mapping, "legacy" or None.
        use_analytic_gradient: Select analytic derivatives on supported controlled grids.
        **kwargs: Additional legacy keywords checked for incompatible pricing options.

    Returns:
        Fitted parameters, objective, solver diagnostics and flattened quote weights.

    Raises:
        TypeError: A one-factor pricing method was requested.
        ValueError: Grid, gradient or pricing controls conflict.
        NotImplementedError: The requested engine or parameterization is unsupported.
        CalibrationError: The solver fails or the fitted parameters fail validation.
    """
    if "method" in kwargs:
        raise TypeError(f"Use OneFactorSVPricer for method={kwargs['method']!r}")
    controlled = quadrature.uses_controlled_fourier(fourier)
    gradient_modes = (LogsvModelCalibrationType.PARAMS4, LogsvModelCalibrationType.PARAMS5)
    gradient_supported = (controlled and calibration_engine == CalibrationEngine.ANALYTIC
                          and model_calibration_type in gradient_modes)
    if use_analytic_gradient is None:
        use_analytic_gradient = gradient_supported
    elif use_analytic_gradient and not gradient_supported:
        raise ValueError("use_analytic_gradient requires controlled analytic PARAMS4 or PARAMS5 calibration")
    if controlled:
        validate_calibration_options(kwargs)
        if calibration_engine != CalibrationEngine.ANALYTIC:
            raise ValueError("controlled LogSV calibration requires the analytic engine")
        if historical_backbone_order or vol_scaler is not None or max_phi is not None:
            raise ValueError("controlled calibration conflicts with historical_backbone_order, "
                             "vol_scaler or max_phi")
    if calibration_engine == CalibrationEngine.ROUGH_MC:
        raise NotImplementedError('Use RoughLogSVPricer; wider rough calibration remains gated')
    if vol_scaler is None and not controlled:
        vol_scaler = pricer.set_vol_scaler(option_chain=option_chain)
        if max_phi is None:
            max_phi = mgfp.get_phi_grid_size(vol_scaler)
    _, market_vols_ttms = option_chain.get_chain_data_as_xy()
    market_vols = to_flat_np_array(market_vols_ttms)
    weights = _compute_logsv_calibration_weights(
        option_chain=option_chain,
        market_vols=market_vols,
        is_vega_weighted=is_vega_weighted,
        is_unit_ttm_vega=is_unit_ttm_vega,
    )
    varswap_strikes = (
        option_chain.get_slice_varswap_strikes(floor_with_atm_vols=True)
        if model_calibration_type == LogsvModelCalibrationType.PARAMS_WITH_VARSWAP_FIT
        else None
    )
    codec = LogSvParameterCodec(
        params0=params0,
        params_min=params_min,
        params_max=params_max,
        calibration_type=model_calibration_type,
        varswap_strikes=varswap_strikes,
        fit_backbone=logsv.fit_model_vol_backbone_to_varswaps,
    )
    p0, bounds = codec.initial_and_bounds()

    random_inputs = None
    if calibration_engine == CalibrationEngine.MC:
        random_inputs = logsv.get_randoms_for_chain_valuation(
            ttms=option_chain.ttms,
            nb_path=nb_path,
            nb_steps_per_year=nb_steps,
            seed=seed,
        )

    constraints = build_logsv_constraints(codec, constraints_type)
    options = {"disp": True, "ftol": 1e-8}
    optimizer_kwargs = {
        "args": None,
        "method": "SLSQP",
        "bounds": bounds,
        "options": options,
    }
    if constraints is not None:
        optimizer_kwargs["constraints"] = constraints

    if controlled:
        def transforms(vector, ttms, phi):
            """Sample trial log-return transforms across the calibration maturities."""
            params = codec.parse(vector)
            zero = np.zeros_like(phi)
            return logsv._chain_transforms(params, ttms, phi, zero, zero)

        last_fit = None

        def optimize(fun, start):
            """Run SLSQP with the selected bounds and martingale constraints."""
            nonlocal last_fit
            last_fit = logsv.minimize(fun, start, **optimizer_kwargs)
            return last_fit

        def jacobian(vector, ttms, phi):
            """Differentiate the trial transforms in the active fit parameters."""
            return logsv.calibration_transform_jacobian(
                codec.parse(vector), ttms, phi,
                fit_kappa1=model_calibration_type == LogsvModelCalibrationType.PARAMS5,
            )

        if use_analytic_gradient:
            optimizer_kwargs["jac"] = True
        calibration = FourierCalibration(option_chain, market_vols, weights, fourier, transforms)
        levels = [0, 1]
        if model_calibration_type == LogsvModelCalibrationType.PARAMS_WITH_VARSWAP_FIT:
            levels = []
        fitted = calibration.fit(p0, bounds, constraints, levels, optimize, penalize_trials=True,
                                 transform_jacobian=jacobian if use_analytic_gradient else None)
        # The grid validator returns a vector. Only the last solver run exposes diagnostics.
        return CalibrationResult(
            params=codec.parse(fitted), objective=getattr(last_fit, "fun", None),
            success=getattr(last_fit, "success", None), message=getattr(last_fit, "message", None),
            evaluations=getattr(last_fit, "nfev", None), invalid_evaluations=None, weights=weights,
        )

    objective = LogSvCalibrationObjective(
        pricer=pricer, option_chain=option_chain, codec=codec, market_vols=market_vols,
        weights=weights, calibration_engine=calibration_engine, vol_scaler=vol_scaler,
        random_inputs=random_inputs, max_phi=max_phi,
        historical_backbone_order=historical_backbone_order,
    )
    try:
        result = logsv.minimize(objective, p0, **optimizer_kwargs)
        fitted_vector = validate_optimization_result(result, bounds)
        rejected_before = objective.invalid_evaluations
        loss = objective(fitted_vector, None)
        if objective.invalid_evaluations != rejected_before:
            raise CalibrationError(
                "LogSV final calibration failed numerical validation: " + objective.last_error
            )
        return CalibrationResult(
            params=codec.parse(fitted_vector), objective=loss,
            success=getattr(result, "success", None), message=getattr(result, "message", None),
            evaluations=objective.evaluations, invalid_evaluations=objective.invalid_evaluations,
            weights=weights,
        )
    finally:
        if objective.invalid_evaluations:
            warnings.warn(
                f"LogSV calibration rejected {objective.invalid_evaluations} of "
                f"{objective.evaluations} objective evaluations (including final validation). "
                f"First reason: {objective.first_error}; last reason: {objective.last_error}",
                RuntimeWarning,
                stacklevel=warning_stacklevel,
            )
