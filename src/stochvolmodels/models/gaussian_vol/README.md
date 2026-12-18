# stochvolmodels.models.gaussian_vol

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-17](https://github.com/ArturSepp/StochVolModels/commit/38e35a16351f26b5763b9fa54889519fcbd1d1a7)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign. Use `GaussianVolParams` with the provisional [one-factor registry](../one_factor.py).

[Parent package guide](../README.md).

## Retain the sign of volatility

`GaussianVolParams` specifies an Ornstein–Uhlenbeck loading with initial
`sigma0`, target `theta`, speed `kappa` and additive noise `volvol`. A negative
loading still gives positive instantaneous variance. Replacing it by its
absolute value changes the return covariance when `rho` is nonzero.

At equal positive and negative loadings the variance rates agree and the
signed covariance reverses. Use this check when modifying [factor.py](factor.py).
The [OU transition](simulation.py) is exact for the loading. The return still
depends on an approximation to its variance integral.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Expose `GaussianVolParams` from the family package. | [`models.gaussian_vol.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`factor.py`](factor.py) | Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.gaussian_vol.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`params.py`](params.py) | Define `GaussianVolParams` for the one-factor transform. | [`models.base`](../base.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`simulation.py`](simulation.py) | Evolve signed OU volatility and preserve the sign of leverage when volatility crosses zero. | [`models._simulation`](../_simulation.py), [`models.gaussian_vol.factor`](factor.py), [`models.gaussian_vol.params`](params.py) | [test_one_factor_mc_ou.py](../../tests/test_one_factor_mc_ou.py) | — |
