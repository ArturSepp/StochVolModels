# stochvolmodels.models.heston

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Specify square-root variance dynamics, supply path and transform capabilities, and propagate variance with common Brownian increments.

[Parent package guide](../README.md).

## Check a square-root variance model

`HestonParams` takes variance inputs. For 20% initial volatility use `v0=0.04`.
The level `theta` is long-run variance. `rho` controls the dependence of the
return and variance shocks. The Feller inequality `2*kappa*theta >= volvol**2`
is a separate restriction in the paper's fit. The vanilla pricing domain also
covers parameters where variance can reach zero.

Use [HestonPricer](../../pricers/heston_pricer.py) for the established transform
or the [one-factor adapter](../../pricers/one_factor_sv.py) to compare
`SVMethod.EXACT_TRANSFORM` with Chebyshev on one chain. For Monte Carlo,
check the forward and prices under time refinement with the same seed.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Specify square-root variance dynamics, supply path and transform capabilities, and propagate variance with common Brownian increments. | Lazy [`data.model_paths`](../../data/model_paths.py), [`models.base`](../base.py), [`models.heston.model`](model.py), [`models.heston.params`](params.py) | [heston_model.py](../../../../examples/docs/heston_model.py) | — |
| [`kernels.py`](kernels.py) | Heston affine transform and variance propagation with supplied Brownian increments. | — | [run_heston_pricer.py](../../../../examples/pricers/run_heston_pricer.py) | — |
| [`simulation.py`](simulation.py) | Adapt the martingale-corrected QE step to direct and conditional return increments. | [`models._simulation`](../_simulation.py), [`models.heston.kernels`](kernels.py), [`models.heston.params`](params.py) | [test_one_factor_mc_driver.py](../../tests/test_one_factor_mc_driver.py) | — |
| [`model.py`](model.py) | Expose Heston path simulation and the log-return transform through model protocols. | [`data.model_paths`](../../data/model_paths.py), [`models.heston.params`](params.py)<br>Lazy [`models.heston.kernels`](kernels.py), [`utils.funcs`](../../utils/funcs.py) | [heston_model.py](../../../../examples/docs/heston_model.py) | — |
| [`params.py`](params.py) | Specify mean-reverting variance, vol-of-vol and spot/variance correlation. | [`models.base`](../base.py) | [heston_model.py](../../../../examples/docs/heston_model.py) | — |
| [`factor.py`](factor.py) | Square-root variance with attainable zero and a linear upper boundary. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.heston.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
