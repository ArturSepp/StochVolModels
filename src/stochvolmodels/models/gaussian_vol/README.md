# stochvolmodels.models.gaussian_vol

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign. Use `GaussianVolParams` with the provisional [one-factor registry](../one_factor.py).

[Parent package guide](../README.md).

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Expose `GaussianVolParams` from the family package. | [`models.gaussian_vol.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`factor.py`](factor.py) | Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.gaussian_vol.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`params.py`](params.py) | Define `GaussianVolParams` for the one-factor transform. | [`models.base`](../base.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`simulation.py`](simulation.py) | Evolve signed OU volatility and preserve the sign of leverage when volatility crosses zero. | [`models._simulation`](../_simulation.py), [`models.gaussian_vol.factor`](factor.py) | [test_one_factor_mc_ou.py](../../tests/test_one_factor_mc_ou.py) | — |
