---
myst:
  html_meta:
    description: >-
      Compare stochastic volatility models and pricing methods in stochvolmodels. Find Python
      entry points for Fourier pricing, Monte Carlo, PDE solvers and calibration, with examples.
---

# Models and methods

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-22](https://github.com/ArturSepp/StochVolModels/commit/229f3febf699a8362a320637e99f41ed10d857d1)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Choose a model and follow the method you need. For example, the log-normal stochastic
volatility (LogSV) row links to three ways to price the same European option. The map
includes stable, advanced, provisional and experimental interfaces. Check the
[stability tiers](option_chains_and_conventions.md#stability-tiers) before choosing an import.

## Pricing and calibration

A dash means there is no corresponding entry point or reference listed. Method names
belong to the pricer in the same row unless the link names a separate interface. PDE
stands for partial differential equation. The first pricing column also covers direct
integration of a supplied density and quadrature for autocalls.

**Since** compares entry points with the [2.20.0 source](https://github.com/ArturSepp/StochVolModels/tree/v2.20.0).
“2.20.0 or earlier” means the entry already exists there. “2.21.0” identifies entries
added in this release. Examples link to the current checkout and can use newer options.

| Model | Transform or analytic pricing | Monte Carlo | PDE | Calibration | Stability tier | Since | Article | Runnable example | Paper |
|---|---|---|---|---|---|---|---|---|---|
| Karasinski–Sepp LogSV (quadratic drift) | [`LogSVPricer`](logsv_model.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](logsv_model.md#implementation-in-stochvolmodels) | [`LogSvPdePricer`](software_design.md#logsv-vanilla-pde-valuation) | [`calibrate_model_params_to_chain`](calibration.md#implementation-in-stochvolmodels) | Stable, provisional PDE | 2.20.0 or earlier | [LogSV](logsv_model.md) | [Vanillas](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/logsv_model.py) | [IJTAF 2023](logsv_model.md#references) |
| Heston | [`HestonPricer`](heston_model.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](heston_model.md#calibration-and-simulation) | — | [`calibrate_model_params_to_chain`](heston_model.md#calibration-and-simulation) | Stable | 2.20.0 or earlier | [Heston](heston_model.md) | [Smile](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/heston_model.py) | [Heston 1993](heston_model.md#references) |
| One-factor SV (linear LogSV, Gaussian volatility, ExpOU, GARCH diffusion and 3/2) | [`OneFactorSVPricer`](software_design.md#one-factor-transform-pricing) | [`model_mc_price_chain`](one_factor_sv.md#compare-the-three-month-at-the-money-call) | — | [`fit_chain`](software_design.md#one-factor-calibration) | Provisional | 2.21.0 | [One-factor SV](one_factor_sv.md) | [Seven models](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/one_factor_sv.py) | [2026 manuscript](app_robust_volatility_models.md#references) |
| Approximate LogSV smile | [`calc_logsv_ivols`](logsv_smile_fitter.md#implementation-in-stochvolmodels) | — | — | [`fit_logsv_ivols`](logsv_smile_fitter.md#implementation-in-stochvolmodels) | Provisional | 2.20.0 or earlier | [Smile fitter](logsv_smile_fitter.md) | [One slice](https://github.com/ArturSepp/StochVolModels/blob/main/examples/fitters/run_logsv_smile_fitter.py) | — |
| Hawkes jump-diffusion | [`HawkesJDPricer`](hawkes_jump_diffusion.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](hawkes_jump_diffusion.md#simulation-and-calibration) | — | [`calibrate_model_params_to_chain`](hawkes_jump_diffusion.md#simulation-and-calibration) | Advanced | 2.20.0 or earlier | [Clustered jumps](hawkes_jump_diffusion.md) | [Jump risk](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/hawkes_jump_diffusion.py) | [2025 preprint](hawkes_jump_diffusion.md#references) |
| Regime-switching LogSV | [`RegimeSwitchLogSVPricer`](api.md#provisional-and-experimental-surfaces) | [`model_mc_price_chain`](api.md#provisional-and-experimental-surfaces) | — | — | Provisional | 2.20.0 or earlier | [Regimes](software_design.md#models-without-an-article) | [Conditional calls](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| Rough LogSV (PDE at H = 1/2) | — | [`RoughLogSVPricer.model_mc_price_chain`](rough_logsv.md#pricing-interface) | [`price_chain_result`](rough_logsv.md#pricing-interface) | — | Experimental | 2.20.0 or earlier | [Rough LogSV](rough_logsv.md) | [Constant volatility](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_rough_logsv_pricer.py) | [2026 preprint](rough_logsv.md#references) |
| TGARCH | — | [`TgarchModel.simulate_paths`](software_design.md#models-without-an-article) | — | — | Provisional | 2.20.0 or earlier | [Recursion](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/models/tgarch/README.md) | [Path tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_tgarch_paths.py) | — |
| Gaussian-mixture terminal law | [`GmmPricer`](terminal_distribution_models.md#implementation-in-stochvolmodels) | — | — | [`calibrate_model_params_to_chain`](terminal_distribution_models.md#calibration) | Stable | 2.20.0 or earlier | [Mixture](terminal_distribution_models.md#mixture-of-normal-log-returns) | [Smiles](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/terminal_distribution_models.py) | [Mixture literature](terminal_distribution_models.md#references) |
| Student-t terminal law | [`TdistPricer`](terminal_distribution_models.md#implementation-in-stochvolmodels) | — | — | [`calibrate_model_params_to_chain`](terminal_distribution_models.md#calibration) | Stable | 2.20.0 or earlier | [Simple returns](terminal_distribution_models.md#student-t-simple-return) | [Smiles](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/terminal_distribution_models.py) | [Student-t literature](terminal_distribution_models.md#references) |
| Inverse-gamma normal terminal law | [`InverseGammaNormalPricer`](api.md#provisional-and-experimental-surfaces) | — | — | — | Provisional | 2.20.0 or earlier | [Terminal law](software_design.md#models-without-an-article) | [One expiry](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_inverse_gamma_pricer.py) | — |
| Factor HJM rates | [`logsv_chain_de_pricer`](api.md#stochastic-volatility-for-factor-hjm-rates) | [`calc_mc_vols`](api.md#stochastic-volatility-for-factor-hjm-rates) | — | — | Experimental | 2.20.0 or earlier | [Factor HJM](factor_hjm_stochastic_volatility.md) | [Rates](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/factor_hjm_stochastic_volatility.py) | [RDR 2025](factor_hjm_stochastic_volatility.md#references) |
| Black–Scholes–Merton | [`compute_bsm_vanilla_price`](api.md#black-scholes-merton-analytics) | — | — | — | Stable | 2.20.0 or earlier | [Vanilla prices](european_option_pricing.md#implementation-in-stochvolmodels) | [Black price](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/european_option_pricing.py) | — |
| Bachelier | [`compute_normal_price`](api.md#absolute-normal-bachelier-analytics) | — | — | — | Stable | 2.20.0 or earlier | [Normal prices](european_option_pricing.md#implementation-in-stochvolmodels) | [Normal price](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/european_option_pricing.py) | — |
| Deterministic local volatility | — | — | [`LocalVolPdePricer`](software_design.md#deterministic-local-volatility) | [`DupireRecoverer`](software_design.md#continuous-dupire-inversion) | Provisional | 2.20.0 or earlier | [Local volatility](local_volatility_and_lsv.md) | [Dupire](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/local_volatility_and_lsv.py) | — |
| American calls and puts | — | — | [`AmericanLocalVolPricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/american_local_vol.py), [`AmericanLSVPricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/american_lsv.py) | [`deamericanise`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/calibration/american_classical.py) | Provisional | Unreleased | [American calls and puts](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#american-calls-and-puts) | [Cash dividend call](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_american_local_vol_pricer.py), [LSV put](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_american_lsv_pricer.py) | — |
| Local stochastic volatility (LSV) | — | [`LSVMonteCarloPricer`](software_design.md#lsv-monte-carlo) | [`LogSvPdePricer`](software_design.md#jump-aware-lsv-pde-pricing) | [`LSVMarketPipeline`](software_design.md#lsv-market-calibration) | Provisional | 2.20.0 or earlier | [Leverage](local_volatility_and_lsv.md) | [Fit and reprice](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/local_volatility_and_lsv.py) | — |
| Finite-difference PDE solvers | — | — | [`PDE1DSolver`](api.md#finite-difference-pde-solvers) · [`PDE2DADISolver`](api.md#finite-difference-pde-solvers) | — | Provisional | 2.20.0 or earlier | [Solvers](pde_solvers.md) | [Grid refinement](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/pde_solvers.py) | — |
| Compound-Poisson exponential jumps | — | — | [`ExponentialJumpProcess`](api.md#compound-poisson-exponential-jumps) | — | Provisional | 2.21.0 | [Two-name survival](pde_solvers.md#two-name-survival-with-continuous-barriers) | [First default](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pde_solvers/run_two_name_survival.py) | — |
| Density and path valuation | [`DensityPricer`](api.md#density-states-and-valuation) | [`value_paths`](software_design.md#analytic-and-monte-carlo-paths) | — | — | Provisional | 2.20.0 or earlier | [Payoffs](api.md#provisional-and-experimental-surfaces) | [Density](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_density_pricer.py) · [Path tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_path_valuation.py) | — |
| Correlated local volatility basket | — | [`CorrelatedLocalVolModel`](software_design.md#single-payment-otc-valuation) | — | [`fit_sparse_local_vol`](software_design.md#single-payment-otc-valuation) · [`fit_sparse_local_vol_surface`](api.md#structured-product-quote-targets-and-model-sensitivities) | Provisional | 2.21.0 | [Basket](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/models/basket/README.md) | [Marginals](https://github.com/ArturSepp/StochVolModels/blob/main/examples/brc_local_vol.py) | — |
| Barrier reverse convertibles | — | [`quote_brc_coupon`](software_design.md#single-payment-otc-valuation) · [`value_brc`](api.md#barrier-reverse-convertibles) | — | — | Provisional | 2.21.0 | [Barrier notes](software_design.md#single-payment-otc-valuation) | [Coupon and mark](https://github.com/ArturSepp/StochVolModels/blob/main/examples/brc_local_vol.py) | — |
| Accumulators and decumulators | — | — | [`quote_accumulator_strike`](api.md#accumulators-and-decumulators) · [`value_accumulator`](api.md#accumulators-and-decumulators) | — | Provisional | 2.21.0 | [Fixings](software_design.md#scheduled-accumulators-and-decumulators) | [Strike and mark](https://github.com/ArturSepp/StochVolModels/blob/main/examples/accumulator_local_vol.py) | — |
| Memory autocalls | [`price_autocall`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#autocall-quadrature) | — | — | — | Provisional | 2.21.0 | [Quadrature](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#autocall-quadrature) | [Pricing tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_autocall.py) | — |
| Impermanent loss | [`compute_bsm_il_value` · `logsv_il_pricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/impermanent_loss.py) | — | — | — | Provisional | Unreleased | [Hedging](app_impermanent_loss_hedging.md) | [LogSV](https://github.com/ArturSepp/StochVolModels/blob/main/papers/unified_approach_for_hedging_il_df_2025/replication/run_logsv_for_il_payoff.py) | [Lipton, Lucic and Sepp (2025)](https://github.com/ArturSepp/StochVolModels/blob/main/papers/unified_approach_for_hedging_il_df_2025/README.md) |
| Historical volatility estimation and forecasting | — | — | — | [`fit_volatility_forecaster`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/estimation/forecasting/README.md#forecast-without-looking-ahead) | Provisional | 2.20.0 or earlier | [OHLC estimators](api.md#ohlc-volatility-estimation) · [Forecasts](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/estimation/forecasting/README.md) | [Price bars](https://github.com/ArturSepp/StochVolModels/blob/main/examples/estimation/run_ohlc.py) · [Walk forward](https://github.com/ArturSepp/StochVolModels/blob/main/examples/estimation/run_volatility_forecast.py) | — |

## Choosing an entry point

- **Price a chain or fit a smile.** Start with the stable `LogSVPricer` and `LogSvParams`
  or `HestonPricer` and `HestonParams`. The [LogSV dynamics](logsv_model.md#methodology)
  and [Heston dynamics](heston_model.md#methodology) give the equations and parameter
  conventions. The [three-parameter approximation](logsv_smile_fitter.md) fits a single
  slice. Use [full calibration](calibration.md) for a term structure and
  [fit diagnostics](surface_diagnostics.md) to inspect residuals.
- **Compare simulations.** The provisional [one-factor interface](one_factor_sv.md)
  also supports Heston and quadratic LogSV, for seven models in all. Use
  [`OneFactorPathModel`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/models/README.md#simulate-paths)
  to stream antithetic pairs and refine the time grid with common draws.
  `OneFactorSVPricer` exposes `simulate_terminal_values` and `simulate_vol_paths`.
  Its [`model_mc_price_chain`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#one-factor-monte-carlo)
  returns discounted European prices and standard errors based on antithetic pairs by default.
- **Choose a solver.** The provisional one- and two-dimensional solvers evolve values
  backward or densities forward. For European LogSV calls and puts under the money-market
  measure, use [`LogSvPdePricer`](software_design.md#logsv-vanilla-pde-valuation).
  From 2.21.0, pass an [exponential jump process](api.md#compound-poisson-exponential-jumps)
  as `jump=` to solve a partial integro-differential equation. The
  [two-name example](pde_solvers.md#two-name-survival-with-continuous-barriers)
  prices first-default protection with shared and name-specific arrivals.
- **Check the scope.** A terminal law supplies a distribution at one maturity.
  TGARCH simulates a discrete recursion. [Rough LogSV](rough_logsv.md#pricing-interface)
  uses Monte Carlo for $0 < H < 1/2$ and the classical PDE at $H = 1/2$. Market calibration
  remains unavailable. The factor Heath–Jarrow–Morton (HJM) adapters quote normal
  implied volatilities. For historical data, `estimate_ohlc_var` uses open, high, low
  and close prices (OHLC). `walk_forward_volatility_forecast` fits on completed targets.

## Running the examples

Follow the [checkout instructions](examples.md#running-the-examples) to run a script.
For a linked test file, run `python -m pytest -q` followed by its repository-relative path.
The [paper ledger](reproducing_the_papers.md#the-papers) distinguishes publications
from working papers. A literature link gives background on a model.

The [package guide](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/README.md)
maps `src/stochvolmodels/`, including data, estimation, fitters, models, PDE solvers,
pricers, products, `valuation/`, utilities and the shipped regression tests.
[Repository examples](https://github.com/ArturSepp/StochVolModels/tree/main/examples)
include the getting-started scripts, documentation examples and component runners.
[Paper replications](reproducing_the_papers.md) live in `papers/`. Documentation sources
and figures live in `docs/`.
