# stochvolmodels.models.three_halves

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Three-halves variance dynamics with a quadratic restoring drift. Use `ThreeHalvesParams` with the provisional [one-factor registry](../one_factor.py).

[Parent package guide](../README.md).

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Expose `ThreeHalvesParams` from the family package. | [`models.three_halves.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`factor.py`](factor.py) | Three-halves variance dynamics with a quadratic restoring drift. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.three_halves.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`params.py`](params.py) | Define `ThreeHalvesParams` for the one-factor transform. | [`models.base`](../base.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`simulation.py`](simulation.py) | Use the positive implicit root for reciprocal volatility and preserve the signed spot covariance. | [`models._simulation`](../_simulation.py), [`models.three_halves.factor`](factor.py) | [test_one_factor_mc_states.py](../../tests/test_one_factor_mc_states.py) | — |
