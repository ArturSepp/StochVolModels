# stochvolmodels.calibration

The provisional `calibrate_logsv` function fits a LogSV model to market implied
volatilities. Pass the pricer, chain and starting parameters as the first three
arguments. The [pricing facade](../pricers/logsv_pricer.py) returns fitted parameters
alone. Use the calibration function to inspect the solver diagnostics.

```python
from stochvolmodels.calibration import calibrate_logsv

result = calibrate_logsv(pricer, chain, params0)
print(result.params, result.objective, result.evaluations)
```

The loss is the sum of weighted squared implied volatility errors over finite
quotes with nonzero weight. Classical fits include the final validation call in
the counts. Controlled Fourier fits expose the last solver run and leave the
rejection count unset. The [LogSV specification](../models/logsv/calibration_spec.py)
defines the free parameters, bounds and inequalities.

[Parent package guide](../README.md) · [Software citation](../../../CITATION.cff)

## American conversion

Use the provisional [example](../../../examples/calibration/run_american_deamericanisation.py) with
`deamericanise(market, quotes, bootstrap=None)` for known income. A `CarryBootstrap()`
configuration estimates continuous residual yield from matched calls and puts. It
holds the last identified yield through the dividend horizon. Inspect skipped expiries,
pair errors under the final curve and the separate midpoint before using any bands.
The strict estimator withholds an unsupported curve. An optional ordinary Black chain
requires overlapping OTM support and valid market bands at each expiry.

## Modules

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Export the provisional calibration function and result. | [`calibration.model`](model.py) | [test_logsv_calibration_layer.py](../tests/test_logsv_calibration_layer.py) | — |
| [`american_classical.py`](american_classical.py) | Invert American quotes and bootstrap interval yields from call and put prices. | [`data.american`](../data/american.py), [`data.option_chain`](../data/option_chain.py), [`fitters.american_quotes`](../fitters/american_quotes.py), [`fitters.lsv_market`](../fitters/lsv_market.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.american_local_vol`](../pricers/american_local_vol.py) | [run_american_deamericanisation.py](../../../examples/calibration/run_american_deamericanisation.py) | — |
| [`model.py`](model.py) | Fit LogSV parameters and report objective and solver diagnostics. | [`data.option_chain`](../data/option_chain.py), [`models.logsv.calibration_spec`](../models/logsv/calibration_spec.py), [`models.logsv.params`](../models/logsv/params.py), [`pricers._fourier_calibration`](../pricers/_fourier_calibration.py), [`pricers.logsv_pricer`](../pricers/logsv_pricer.py), [`pricers.model_pricer`](../pricers/model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.funcs`](../utils/funcs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [test_logsv_calibration_layer.py](../tests/test_logsv_calibration_layer.py) | — |
