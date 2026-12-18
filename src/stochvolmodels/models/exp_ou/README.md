# stochvolmodels.models.exp_ou

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-17](https://github.com/ArturSepp/StochVolModels/commit/38e35a16351f26b5763b9fa54889519fcbd1d1a7)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Exponential Ornstein–Uhlenbeck volatility with a log-level target. Use `ExpOUParams` with the provisional [one-factor registry](../one_factor.py).

[Parent package guide](../README.md).

## Work in log volatility

`ExpOUParams` takes the initial volatility `sigma0` in levels. The OU process
reverts to `m` in log units. To centre log volatility at the logarithm of 20%,
use `sigma0=0.20` and `m=np.log(0.20)`. The stationary median volatility is
`exp(m)`. Dispersion raises its mean above the median when `volvol` is positive.

The pricing domain requires nonpositive `rho` for positive diffusion noise.
The [factor](factor.py) uses the log displacement from the initial level. The
[simulation](simulation.py) takes exact OU steps for that state. Refine the
time grid separately for the integrated variance and asset return.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Expose `ExpOUParams` from the family package. | [`models.exp_ou.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`factor.py`](factor.py) | Exponential Ornstein–Uhlenbeck volatility with a log-level target. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.exp_ou.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`params.py`](params.py) | Define `ExpOUParams` for the one-factor transform. | [`models.base`](../base.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`simulation.py`](simulation.py) | Evolve log volatility using its exact Gaussian transition and exponential spot loading. | [`models._simulation`](../_simulation.py), [`models.exp_ou.factor`](factor.py), [`models.exp_ou.params`](params.py) | [test_one_factor_mc_ou.py](../../tests/test_one_factor_mc_ou.py) | — |
