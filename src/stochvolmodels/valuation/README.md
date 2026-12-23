# stochvolmodels.valuation

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../CITATION.cff).

Use the valuation package when you already have simulated paths, discounted
cash flows or a terminal density. [Products](../products/README.md) define the
cash flows. [Pricers](../pricers/README.md) connect models to instruments.

[Parent package guide](../README.md)

## Choose an estimator

- For a payoff on `ModelPaths`, call `value_paths` with the discount factor.
  When the sampling and target measures differ, the estimator uses raw likelihood
  ratios. Use `value_paths_self_normalized` to divide by the sum of the weights.
- For already discounted Monte Carlo cash flows, use `reduce_discounted_mc`.
  Give both members of an antithetic pair the same group ID. For independent
  observations or precomputed pair means, `mc_estimators.mean_and_standard_error`
  reports the mean and its sampling error.
- For a terminal `DensityState1D`, pass the state, forward and discount factor
  to `DensityPricer`. Its `price_slice` result includes calls, puts, probability
  mass, the forward moment and put-call parity residuals.

## Module reference

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Re-export the path, Monte Carlo and density interfaces. | [`valuation.density_valuation`](density_valuation.py), [`valuation.mc_estimators`](mc_estimators.py), [`valuation.path_valuation`](path_valuation.py) | [test_public_api_contracts.py](../tests/test_public_api_contracts.py) | — |
| [`path_valuation.py`](path_valuation.py) | Apply measure and discount conventions to simulated payoffs. | [`data.model_paths`](../data/model_paths.py), [`products`](../products/__init__.py), [`products.payoffs`](../products/payoffs.py), [`valuation.mc_estimators`](mc_estimators.py) | [test_path_valuation.py](../tests/test_path_valuation.py) | — |
| [`mc_estimators.py`](mc_estimators.py) | Estimate sampling errors and merge or compare independent groups. | — | [test_discounted_mc_reduction.py](../tests/test_discounted_mc_reduction.py) | — |
| [`density_valuation.py`](density_valuation.py) | Price European options by quadrature and check put-call parity. | [`utils._arrays`](../utils/_arrays.py), [`utils.config`](../utils/config.py)<br>Lazy [`data.density`](../data/density.py) | [run_density_pricer.py](../../../examples/pricers/run_density_pricer.py) | — |
