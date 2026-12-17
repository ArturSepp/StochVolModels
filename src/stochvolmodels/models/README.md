# stochvolmodels.models

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Declare model capabilities and parameter ownership. A family may supply paths, a transform or a single-maturity terminal law.

[Parent package guide](../README.md).

- [exp_ou](exp_ou/README.md) — Exponential Ornstein–Uhlenbeck volatility with a log-level target.
- [garch_diffusion](garch_diffusion/README.md) — GARCH diffusion with mean-reverting variance and multiplicative noise.
- [gaussian_vol](gaussian_vol/README.md) — Signed Ornstein–Uhlenbeck volatility with a leverage term that changes sign.
- [three_halves](three_halves/README.md) — Three-halves variance dynamics with a quadratic restoring drift.
- [gmm](gmm/README.md) — Represent an expiry's log returns as a finite Gaussian mixture with component weights, means and volatilities.
- [hawkes_jd](hawkes_jd/README.md) — Specify two interacting jump intensities and solve the associated affine transform for clustered positive and negative jumps.
- [heston](heston/README.md) — Specify square-root variance dynamics, supply path and transform capabilities, and propagate variance with common Brownian increments.
- [inverse_gamma](inverse_gamma/README.md) — Represent a European terminal law at one specified maturity through an inverse-gamma normal mixture.
- [logsv](logsv/README.md) — Own the quadratic-drift log-normal volatility parameters, simulation, affine expansion, moments and PDE coefficients.
- [basket](basket/README.md) — Simulate correlated equity local volatility with native forwards and quanto drift.
- [lsv](lsv/README.md) — Combine deterministic leverage with LogSV volatility.
- [regime_logsv](regime_logsv/README.md) — Specify a two-state equilibrium LogSV model, its change of measure and the associated risk-neutral dynamics.
- [rough_logsv](rough_logsv/README.md) — Experimental rough LogSV kernels, Markovian lifts, splitting schemes, variance reduction and named reference controls.
- [tdist](tdist/README.md) — Specify the terminal asset distribution with Student-t innovations, a floor and a martingale drift.
- [tgarch](tgarch/README.md) — Specify threshold-GARCH parameters and simulate volatility and log returns for the pathwise model.

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Declare model capabilities and parameter ownership. | [`data.model_paths`](../data/model_paths.py)<br>Typing [`data.option_chain`](../data/option_chain.py) | [heston_model.py](../../../examples/docs/heston_model.py) | — |
| [`base.py`](base.py) | Common parameter container shared by stochastic-volatility models. | — | [run_add_model.py](../../../examples/pricers/run_add_model.py) | — |
| [`_factor.py`](_factor.py) | Define the factor coordinate, boundary rule, coefficient arrays, deterministic variance integral and stationary moment pair. | — | [test_one_factor_sv_factors.py](../tests/test_one_factor_sv_factors.py) | — |
| [`one_factor.py`](one_factor.py) | Look up each factor specification by parameter type and preserve the original parameter imports. | [`models._factor`](_factor.py), [`models.exp_ou.factor`](exp_ou/factor.py), [`models.exp_ou.params`](exp_ou/params.py), [`models.garch_diffusion.factor`](garch_diffusion/factor.py), [`models.garch_diffusion.params`](garch_diffusion/params.py), [`models.gaussian_vol.factor`](gaussian_vol/factor.py), [`models.gaussian_vol.params`](gaussian_vol/params.py), [`models.heston.factor`](heston/factor.py), [`models.heston.params`](heston/params.py), [`models.logsv.factor`](logsv/factor.py), [`models.logsv.params`](logsv/params.py), [`models.three_halves.factor`](three_halves/factor.py), [`models.three_halves.params`](three_halves/params.py) | [test_one_factor_sv_factors.py](../tests/test_one_factor_sv_factors.py) | — |
