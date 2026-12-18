# stochvolmodels.models.garch_diffusion

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-17](https://github.com/ArturSepp/StochVolModels/commit/38e35a16351f26b5763b9fa54889519fcbd1d1a7)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

GARCH diffusion with mean-reverting variance and multiplicative noise. Use `GarchDiffusionParams` with the provisional [one-factor registry](../one_factor.py).

[Parent package guide](../README.md).

## Distinguish variance from volatility

`GarchDiffusionParams` uses `v0` and `theta` in variance units. A 20% volatility
target corresponds to `theta=0.04`. Variance reverts linearly and its diffusion
loading is proportional to variance. This gives a different tail law from
[Heston](../heston/README.md), where the loading scales with the square root.

The pricing domain requires `rho <= 0` when `volvol > 0`. A finite stationary
second moment of variance additionally needs `volvol**2 < 2*kappa`. Check it
with `stationary_moments` from [one_factor](../one_factor.py). The simulation
uses an implicit step in log variance to preserve positivity.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Expose `GarchDiffusionParams` from the family package. | [`models.garch_diffusion.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`factor.py`](factor.py) | GARCH diffusion with mean-reverting variance and multiplicative noise. Define the generator, grid width, deterministic limit and stationary variance moments. | [`models._factor`](../_factor.py), [`models.garch_diffusion.params`](params.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`params.py`](params.py) | Define `GarchDiffusionParams` for the one-factor transform. | [`models.base`](../base.py) | [test_one_factor_sv_factors.py](../../tests/test_one_factor_sv_factors.py) | — |
| [`simulation.py`](simulation.py) | Advance log variance by backward Euler with multiplicative variance noise. | [`models._simulation`](../_simulation.py), [`models.garch_diffusion.factor`](factor.py), [`models.garch_diffusion.params`](params.py) | [test_one_factor_mc_states.py](../../tests/test_one_factor_mc_states.py) | — |
