"""Contracts for the provisional LogSV calibration layer and its pricing facade."""

from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import stochvolmodels as svm
from stochvolmodels.calibration import CalibrationResult, calibrate_logsv, model
from stochvolmodels.models.logsv import calibration_spec as spec
from stochvolmodels.pricers import logsv_pricer as lp


def test_logsv_calibration_imports_and_delegate(monkeypatch):
    """The root and facade share both enums and pass every control to the workflow."""
    assert len(svm.__all__) == 36
    assert svm.ConstraintsType is lp.ConstraintsType is spec.ConstraintsType
    assert svm.LogsvModelCalibrationType is lp.LogsvModelCalibrationType is (
        spec.LogsvModelCalibrationType
    )
    pricer = lp.LogSVPricer()
    chain = svm.OptionChain.get_uniform_chain()
    start = lp.LogSvParams()
    fitted = lp.LogSvParams(sigma0=.25)
    controls = dict(
        params_min=lp.LogSvParams(sigma0=.1), params_max=lp.LogSvParams(sigma0=1.5),
        is_vega_weighted=False, is_unit_ttm_vega=True,
        model_calibration_type=spec.LogsvModelCalibrationType.PARAMS4,
        constraints_type=spec.ConstraintsType.MMA_MARTINGALE,
        calibration_engine=lp.CalibrationEngine.MC, nb_path=123, nb_steps=45, seed=7,
        vol_scaler=.16, max_phi=1200, historical_backbone_order=True,
        fourier="legacy", use_analytic_gradient=False, custom_control=object(),
    )
    calls = []

    def calibrate(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(params=fitted)

    monkeypatch.setattr(model, "calibrate_logsv", calibrate)
    assert pricer.calibrate_model_params_to_chain(chain, start, **controls) is fitted
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[:3] == (pricer, chain, start)
    assert kwargs == controls


def test_logsv_calibration_result_and_warning_location(monkeypatch):
    """Count the original final validation once and attribute the warning to the caller."""
    chain = svm.OptionChain.get_uniform_chain(
        ttms=np.array([.25]), ids=np.array(["3m"]), forwards=np.ones(1),
        strikes=np.array([.9, 1., 1.1]), flat_vol=.2,
    )
    pricer = lp.LogSVPricer()
    start = lp.LogSvParams(sigma0=.2)
    calls = []

    def valuation(**kwargs):
        sigma = kwargs["params"].sigma0
        calls.append(sigma)
        if sigma > .3:
            raise FloatingPointError("trial failed")
        return [np.full(3, .21)]

    def minimize(fun, x0, **kwargs):
        trial = x0.copy()
        trial[0] = .4
        assert fun(trial, None) == 1e12
        fun(x0, None)
        return SimpleNamespace(x=x0, success=True, message="converged")

    monkeypatch.setattr(pricer, "compute_model_ivols_for_chain", valuation)
    monkeypatch.setattr(lp, "minimize", minimize)
    controls = dict(
        is_vega_weighted=False, model_calibration_type=spec.LogsvModelCalibrationType.PARAMS4,
    )
    with pytest.warns(RuntimeWarning) as direct:
        result = calibrate_logsv(pricer, chain, start, **controls)
    assert isinstance(result, CalibrationResult)
    assert [f.name for f in fields(result)] == [
        "params", "objective", "success", "message", "evaluations", "invalid_evaluations", "weights",
    ]
    assert result.params == start
    assert result.objective == pytest.approx(3e-4)
    assert result.success and result.message == "converged"
    assert (result.evaluations, result.invalid_evaluations) == (3, 1)
    np.testing.assert_array_equal(result.weights, np.ones(3))
    with pytest.raises(FrozenInstanceError):
        result.objective = 0.
    with pytest.warns(RuntimeWarning) as facade:
        assert pricer.calibrate_model_params_to_chain(chain, start, **controls) == result.params
    assert calls == [.4, .2, .2] * 2
    for recorded in (direct, facade):
        assert len(recorded) == 1
        assert Path(recorded[0].filename).resolve() == Path(__file__).resolve()
        assert str(recorded[0].message) == (
            "LogSV calibration rejected 1 of 3 objective evaluations (including final validation). "
            "First reason: trial failed; last reason: trial failed"
        )
