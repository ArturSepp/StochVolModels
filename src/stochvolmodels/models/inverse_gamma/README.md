# stochvolmodels.models.inverse_gamma

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Represent a European terminal law at one specified maturity through an inverse-gamma normal mixture.

[Parent package guide](../README.md).

## Price one maturity

`InverseGammaNormalParams` specifies a latent inverse-gamma draw `V`.
Conditional on it, the arithmetic shock has mean `q*V` and variance `c*V`.
The positive-part floor puts probability at zero. The implementation solves
for the location needed to reproduce the forward after applying the floor.

Pass an `OptionSlice` of the same maturity to
`InverseGammaNormalTerminalModel.price_european`. Verify discounted call–put
parity, including a non-unit discount factor. Use the [chain adapter](../../pricers/inverse_gamma_pricer.py)
when pricing through the common pricer interface.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Represent a European terminal law at one specified maturity through an inverse-gamma normal mixture. | [`models.inverse_gamma.terminal`](terminal.py) | [run_inverse_gamma_pricer.py](../../../../examples/pricers/run_inverse_gamma_pricer.py) | — |
| [`terminal.py`](terminal.py) | One-maturity inverse-gamma/normal terminal-law analytics. | [`data.option_chain`](../../data/option_chain.py) | [run_inverse_gamma_pricer.py](../../../../examples/pricers/run_inverse_gamma_pricer.py) | — |
