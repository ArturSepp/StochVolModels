# stochvolmodels.products

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../CITATION.cff).

Define cash flows from simulated observations, including European options and integrated variance. Valuation supplies the pricing measure and discount convention.

[Parent package guide](../README.md).

## Separate a contract from its valuation

A payoff maps path observations to cash flows. `EuropeanOptionPayoff` reads
a terminal asset value. `IntegratedVarianceOptionPayoff` also needs the variance
state and an explicit quotation convention. [Valuation](../valuation/README.md)
applies the measure and discounting. Avoid discounting a payoff twice.

For a barrier reverse convertible, distinguish a previous touch from future
monitoring. For an accumulator, distinguish past fixings from scheduled
purchases. When adding a product, test paths exactly on the barrier or strike
and verify the cash flow dates before comparing stochastic prices.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Define cash flows from simulated observations, including European options and integrated variance. | [`data.model_paths`](../data/model_paths.py) | [test_path_valuation.py](../tests/test_path_valuation.py) | — |
| [`autocall.py`](autocall.py) | Define memory accruals, trigger ratios and sharp autocall payments. | [`products.payoffs`](payoffs.py), [`utils._arrays`](../utils/_arrays.py) | [test_autocall.py](../tests/test_autocall.py) | — |
| [`payoffs.py`](payoffs.py) | Concrete pathwise payoffs for European and variance options. | [`data.model_paths`](../data/model_paths.py), [`utils.config`](../utils/config.py) | [test_heston_model.py](../tests/test_heston_model.py) | — |
| [`barrier_reverse_convertible.py`](barrier_reverse_convertible.py) | Cash-settled worst-of barrier reverse convertibles with one maturity payment. | [`data.model_paths`](../data/model_paths.py), [`products.payoffs`](payoffs.py), [`utils._arrays`](../utils/_arrays.py) | [brc_local_vol.py](../../../examples/brc_local_vol.py) | — |
| [`accumulator.py`](accumulator.py) | Define single-equity accumulator and decumulator schedules, closing knock-outs and signed settlement cash. | [`utils._arrays`](../utils/_arrays.py) | [accumulator_local_vol.py](../../../examples/accumulator_local_vol.py) | — |
| [`impermanent_loss.py`](impermanent_loss.py) | Compute Uniswap V2/V3 inventories, terminal P&L and static protection weights. | — | [test_impermanent_loss_payoff.py](../tests/test_impermanent_loss_payoff.py) | — |
