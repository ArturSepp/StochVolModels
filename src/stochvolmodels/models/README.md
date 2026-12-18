# stochvolmodels.models

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Declare model capabilities and parameter ownership. A family may supply paths, a transform or a single-maturity terminal law.

[Parent package guide](../README.md).

## Choose a capability

| Need | Interface | Example |
|---|---|---|
| Asset and state observations at several dates | `PathModel.simulate_paths` | [LogSV](logsv/README.md) |
| Logarithm of a return transform | `TransformModel.log_mgf_grid` | [Heston](heston/README.md) |
| European prices for one expiry | `TerminalDistributionModel.price_european` | [Inverse-gamma mixture](inverse_gamma/README.md) |
| Quoted implied volatility by strike | `TerminalSmileModel.implied_vols` | [Smile calibration](../fitters/logsv_smile.py) |

The protocols describe capabilities. Check the concrete model for accepted arguments,
measures and state keys. A one-expiry terminal law alone cannot specify a barrier path.
The [paper guide](../../../papers/robust_volatility_models_2026/README.md) maps seven
one-factor specifications to their classes and pricing methods.

### Add a one-factor family

1. Define the native parameter dataclass in the family’s `params.py` and re-export it
   from `__init__.py`. Import `ModelParams` from [stochvolmodels.models.base](base.py)
   for the shared copy method.
2. Follow [signed Gaussian](gaussian_vol/factor.py) for the coordinate, validation,
   boundaries, deterministic limit and stationary moments. Return the drift, variance
   rate, covariance with the log return and asset variance in that order.
3. Implement the joint step alongside the family. Bind its lazy factory and factor
   specification together in `_FAMILIES` in [one_factor.py](one_factor.py). Update
   `OneFactorParams`. Subclasses use the first registered parent in resolution order.
4. Specify supported transforms in [the pricer](../pricers/one_factor_sv.py) and the
   free calibration coordinates in [the parameter map](../pricers/_sv_parameters.py).
   Keep pricing admissibility distinct from stationary moment restrictions.
5. Extend [factor tests](../tests/test_one_factor_sv_factors.py) and
   [pricing tests](../tests/test_one_factor_mc_prices.py). Check the deterministic
   limit, an independent reference and convergence under time refinement.

### Simulate paths

For Heston QE-M, signed Gaussian volatility, ExpOU, linear or quadratic LogSV,
GARCH diffusion and the 3/2 model, use
`OneFactorPathModel(params)` from [one_factor.py](one_factor.py) with
[LSVMonteCarloConfig](lsv/simulation.py). Pass an observation grid in years
starting at zero to `simulate_paths` or `iter_path_blocks`. The paths use the
money-market measure and preserve the sign of Gaussian volatility. Use
`paths.provenance["independent_group_ids"]` for antithetic standard errors.

To compare time resolutions, increase `refinement` by one to halve every step.
Keep the grid, seed, path count, antithetic setting and `groups_per_block` fixed.
The factor transition is exact for both OU models. Asset returns still require
a time discretization check. The block streams differ from the legacy Heston
random generator even for the same seed.

LogSV and GARCH use backward Euler in log volatility and log variance,
respectively. The 3/2 model takes the positive implicit root for reciprocal
volatility. These steps keep the correlated spot loading at the start of
each interval and average endpoint variances for the independent shock.
Refine the time grid to check bias in the state and payoff of interest.
Use the original `LogSvModel` for replay of explicit log Euler paths.

[OneFactorSVPricer](../pricers/one_factor_sv.py) provides two shortcuts.
`simulate_terminal_values` returns log return, terminal state and integrated
variance. The state is variance for Heston, GARCH and 3/2, and volatility
otherwise. `simulate_vol_paths` returns times and annualized volatility with
one row per path. Supply the same `observation_times`, configuration, block
size and refinement to both methods when comparing draws.

### Model families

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

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Declare model capabilities and parameter ownership. | [`data.model_paths`](../data/model_paths.py)<br>Typing [`data.option_chain`](../data/option_chain.py) | [heston_model.py](../../../examples/docs/heston_model.py) | — |
| [`base.py`](base.py) | Common parameter container shared by stochastic-volatility models. | — | [run_add_model.py](../../../examples/pricers/run_add_model.py) | — |
| [`_factor.py`](_factor.py) | Define the factor coordinate, boundary rule, coefficient arrays, deterministic variance integral and stationary moment pair. | — | [test_one_factor_sv_factors.py](../tests/test_one_factor_sv_factors.py) | — |
| [`_simulation.py`](_simulation.py) | Stream coupled one-factor paths and expiry snapshots with common factor and residual draws. | [`data.model_paths`](../data/model_paths.py), [`models.logsv`](logsv/__init__.py), [`models.lsv.simulation`](lsv/simulation.py), [`utils.funcs`](../utils/funcs.py)<br>Typing [`models.exp_ou.params`](exp_ou/params.py), [`models.garch_diffusion.params`](garch_diffusion/params.py), [`models.gaussian_vol.params`](gaussian_vol/params.py), [`models.logsv.params`](logsv/params.py) | [test_one_factor_mc_prices.py](../tests/test_one_factor_mc_prices.py) | — |
| [`one_factor.py`](one_factor.py) | Resolve six model families for seven specifications, pairing factor coefficients with their path transitions. | [`models._factor`](_factor.py), [`models.exp_ou.factor`](exp_ou/factor.py), [`models.exp_ou.params`](exp_ou/params.py), [`models.garch_diffusion.factor`](garch_diffusion/factor.py), [`models.garch_diffusion.params`](garch_diffusion/params.py), [`models.gaussian_vol.factor`](gaussian_vol/factor.py), [`models.gaussian_vol.params`](gaussian_vol/params.py), [`models.heston.factor`](heston/factor.py), [`models.heston.params`](heston/params.py), [`models.logsv.factor`](logsv/factor.py), [`models.logsv.params`](logsv/params.py), [`models.three_halves.factor`](three_halves/factor.py), [`models.three_halves.params`](three_halves/params.py)<br>Lazy [`models._simulation`](_simulation.py), [`models.exp_ou.simulation`](exp_ou/simulation.py), [`models.garch_diffusion.simulation`](garch_diffusion/simulation.py), [`models.gaussian_vol.simulation`](gaussian_vol/simulation.py), [`models.heston.simulation`](heston/simulation.py), [`models.logsv.simulation`](logsv/simulation.py), [`models.three_halves.simulation`](three_halves/simulation.py)<br>Typing [`data.model_paths`](../data/model_paths.py), [`models.lsv.simulation`](lsv/simulation.py) | [test_one_factor_mc_states.py](../tests/test_one_factor_mc_states.py) | — |
