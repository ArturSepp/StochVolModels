# stochvolmodels.pricers.tdist

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Value European contracts under the Student-t terminal law and invert premiums to implied volatility.

[Parent package guide](../README.md).

## From a terminal law to quotes

`compute_vanilla_price_tdist` accepts spot, strikes, expiry in years, volatility,
degrees of freedom and a rate. It discounts the option value and can solve
for the risk-neutral drift consistent with the floor. Match dividend and
forward assumptions before comparing with a forward-based quote.

Use `infer_implied_vol_tdist` to invert one premium and check a price–volatility
round trip. [TdistPricer](../tdist_pricer.py) handles option chains. Changes
to the distribution itself belong in [models.tdist](../../models/tdist/README.md).

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Value European contracts under the Student-t terminal law and invert premiums to implied volatility. | — | [test_public_api_contracts.py](../../tests/test_public_api_contracts.py) | — |
| [`analytics.py`](analytics.py) | European option prices and implied-volatility inversion for the Student-t law. | [`models.tdist.distribution`](../../models/tdist/distribution.py) | [test_public_api_contracts.py](../../tests/test_public_api_contracts.py) | — |
