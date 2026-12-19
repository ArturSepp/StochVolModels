# stochvolmodels.models.basket

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-28](https://github.com/ArturSepp/StochVolModels/commit/9e974b9831bbfb3dd15570926b466dc00d3552f9)*

Correlated local-volatility equity paths with native forwards and settlement-currency quanto drift.

[Parent package guide](../README.md) · [StochVolModels](https://github.com/ArturSepp/StochVolModels) · [Software citation](../../../../CITATION.cff).

## Price a basket in the settlement currency

`CorrelatedLocalVolModel` combines an equity local-volatility surface and native
forward for each name. Align the order of names with the correlation matrix and
use a common observation grid. Foreign underlyings also need the equity and FX
dependence used by the quanto drift.

Inspect a single-name marginal before using a worst-of payoff. With no FX loading,
the quanto drift correction vanishes. Compare the marginal with its local-volatility
price and check the [contract monitoring convention](../../products/README.md).

## Module reference

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Correlated deterministic local-volatility equity basket dynamics. | [`models.basket.forward_curve`](forward_curve.py), [`models.basket.model`](model.py) | [brc_local_vol.py](../../../../examples/brc_local_vol.py) | — |
| [`forward_curve.py`](forward_curve.py) | Extend native forwards at the last log slope while preserving the quoted pillars. | — | [test_structured_product_extensions.py](../../tests/test_structured_product_extensions.py) | — |
| [`model.py`](model.py) | Equity local-volatility marginals bound to native forwards and a settlement measure. | [`data.model_paths`](../../data/model_paths.py), [`models.lsv.local_vol`](../lsv/local_vol.py), [`models.lsv.simulation`](../lsv/simulation.py), [`pde_solvers`](../../pde_solvers/__init__.py), [`utils._arrays`](../../utils/_arrays.py), [`utils.config`](../../utils/config.py)<br>Lazy [`models.basket.simulation`](simulation.py) | [brc_local_vol.py](../../../../examples/brc_local_vol.py) | — |
| [`simulation.py`](simulation.py) | Coupled log-Euler path blocks on a synchronized equity observation grid. | [`data.model_paths`](../../data/model_paths.py), [`models.lsv.simulation`](../lsv/simulation.py) | [brc_local_vol.py](../../../../examples/brc_local_vol.py) | — |
