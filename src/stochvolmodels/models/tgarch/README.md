# stochvolmodels.models.tgarch

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Specify threshold-GARCH parameters and simulate volatility and log returns for the pathwise model.

[Parent package guide](../README.md).

## Simulate a discrete volatility recursion

`TgarchParams` describes a threshold response to shocks. The step size is
part of the discrete model. Record the observation frequency and the chosen
`TgarchMeasure` when comparing scenarios. `derive_tgarch_limit_params`
provides a separate continuous-limit calculation.

`TgarchModel.simulate_paths` retains the initial and terminal observations.
Use the terminal value for a European payoff. Intermediate barrier crossings
cannot be reconstructed from those two observations. Check the effect of
opposite shock signs at the same magnitude when changing the recursion.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Specify threshold-GARCH parameters and simulate volatility and log returns for the pathwise model. | Lazy [`data.model_paths`](../../data/model_paths.py), [`models.tgarch.model`](model.py), [`models.tgarch.params`](params.py), [`models.tgarch.simulation`](simulation.py) | [test_tgarch_paths.py](../../tests/test_tgarch_paths.py) | — |
| [`model.py`](model.py) | Adapt threshold-GARCH path simulation to the common model protocol. | [`data.model_paths`](../../data/model_paths.py), [`models.tgarch.params`](params.py), [`models.tgarch.simulation`](simulation.py) | [test_tgarch_paths.py](../../tests/test_tgarch_paths.py) | — |
| [`params.py`](params.py) | Specify threshold-GARCH volatility feedback and persistence. | — | [test_tgarch_paths.py](../../tests/test_tgarch_paths.py) | — |
| [`simulation.py`](simulation.py) | Propagate threshold-GARCH returns and volatility from supplied innovations. | [`models.tgarch.params`](params.py) | [test_tgarch_paths.py](../../tests/test_tgarch_paths.py) | — |
