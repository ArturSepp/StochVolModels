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

## Modules

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Export the provisional calibration function and result. | [`calibration.model`](model.py) | [test_logsv_calibration_layer.py](../tests/test_logsv_calibration_layer.py) | — |
| [`model.py`](model.py) | Fit LogSV parameters and report objective and solver diagnostics. | [`data.option_chain`](../data/option_chain.py), [`models.logsv.calibration_spec`](../models/logsv/calibration_spec.py), [`models.logsv.params`](../models/logsv/params.py), [`pricers._fourier_calibration`](../pricers/_fourier_calibration.py), [`pricers.logsv_pricer`](../pricers/logsv_pricer.py), [`pricers.model_pricer`](../pricers/model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.funcs`](../utils/funcs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [test_logsv_calibration_layer.py](../tests/test_logsv_calibration_layer.py) | — |
