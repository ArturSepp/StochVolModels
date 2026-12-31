# stochvolmodels.fitters

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../CITATION.cff).

Estimate parameters from market quotes, infer local volatility or leverage, and measure residuals and surface consistency. diagnose_fit returns a DiagnosticReport in the caller's price units.

[Parent package guide](../README.md).

- [adapters](adapters/README.md) — Convert native quotes or optional OptionChainAnalytics observations into aligned calibration and diagnostic inputs.

## Choose the calibration problem

- For screened American calls and puts, align bid and ask vectors with `american_quotes`.
  Supply `prices` separately for theoretical points. The provisional [conversion](../calibration/README.md)
  distinguishes pure-stock volatility at strike K − D from ordinary Black volatility at K.
  D is remaining dividend cash valued at expiry. See [Wiedemann et al., equations 1–16](https://arxiv.org/html/2612.37692v1#S2).

- For a fast approximation to one expiry, start with [LogSV smile analytics](logsv_smile.py).
  For a joint fit to several expiries, use [OneFactorSVPricer.fit_chain](../pricers/one_factor_sv.py).
- For a local volatility surface, check the strike and calendar properties of the
  input prices with [surface checks](surface_checks.py) before taking derivatives
  with `DupireRecoverer`. Inspect the repair policy and density near the wings.
- For local stochastic volatility, `LSVMarketPipeline` combines quote selection,
  calibration and acceptance checks. Inspect the fitted prices and residuals as
  well as the optimiser status.

Keep quote selection separate from model parameters. Use [adapters](adapters/README.md)
to align observations and `diagnose_fit` to trace a large residual to its expiry
and strike. Compare models on identical retained quotes and weights.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Estimate parameters from market quotes, infer local volatility or leverage, and measure residuals and surface consistency. | [`fitters.diagnostics`](diagnostics.py), [`fitters.logsv_smile`](logsv_smile.py), [`fitters.sparse_local_vol`](sparse_local_vol.py), [`fitters.sparse_surface`](sparse_surface.py), [`fitters.surface_checks`](surface_checks.py) | [compare_smile_fitters.py](../../../examples/fitters/compare_smile_fitters.py) | — |
| [`american_quotes.py`](american_quotes.py) | Align American observations, convert European prices and attribute parity errors. | [`data.american`](../data/american.py) | [run_american_deamericanisation.py](../../../examples/calibration/run_american_deamericanisation.py) | — |
| [`diagnostics.py`](diagnostics.py) | Compare aligned model prices or IVs to market quotes and aggregate residuals by expiry. | [`data.option_chain`](../data/option_chain.py) | [replay_surface_diagnostics.py](../../../examples/fitters/replay_surface_diagnostics.py) | — |
| [`dupire.py`](dupire.py) | Dupire inversion of discounted European calls on an absolute-strike grid. | [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pde_solvers.operators_1d`](../pde_solvers/operators_1d.py), [`pde_solvers.poisson`](../pde_solvers/poisson.py), [`utils._arrays`](../utils/_arrays.py) | [test_dupire.py](../tests/test_dupire.py) | — |
| [`logsv_backbone.py`](logsv_backbone.py) | Calibrate LogSV diffusion loadings to variance-swap volatility quotes. | [`models.logsv.moments`](../models/logsv/moments.py), [`models.logsv.params`](../models/logsv/params.py) | [run_vol_moments_ode.py](../../../examples/models/run_vol_moments_ode.py) | — |
| [`logsv_smile.py`](logsv_smile.py) | Approximate zero-mean-reversion LogSV smile fitting and density analytics. | — | [test_logsv_characterization.py](../tests/test_logsv_characterization.py) | — |
| [`lsv_fixed_point.py`](lsv_fixed_point.py) | Fixed-point calibration of a LogSV leverage surface to deterministic local volatility. | [`data.option_chain`](../data/option_chain.py), [`fitters.lsv_projection`](lsv_projection.py), [`models.logsv.params`](../models/logsv/params.py), [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py) | [test_lsv_fixed_point.py](../tests/test_lsv_fixed_point.py) | — |
| [`lsv_market.py`](lsv_market.py) | Prepare ragged European Black-IV quotes for normalized LSV calibration and Dupire. | [`data.option_chain`](../data/option_chain.py), [`fitters.dupire`](dupire.py), [`fitters.lsv_parametric`](lsv_parametric.py), [`models.lsv`](../models/lsv/__init__.py), [`utils._arrays`](../utils/_arrays.py) | [test_lsv_market.py](../tests/test_lsv_market.py) | — |
| [`lsv_market_pipeline.py`](lsv_market_pipeline.py) | Calibrate LSV leverage to a European OptionChain and assess the fitted vanilla prices. | [`data.option_chain`](../data/option_chain.py), [`fitters.dupire`](dupire.py), [`fitters.lsv_market`](lsv_market.py), [`fitters.lsv_parametric`](lsv_parametric.py), [`fitters.lsv_projection`](lsv_projection.py), [`models.logsv.params`](../models/logsv/params.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.logsv_pde_pricer`](../pricers/logsv_pde_pricer.py), [`pricers.lsv_mc_pricer`](../pricers/lsv_mc_pricer.py) | [test_lsv_market_pipeline.py](../tests/test_lsv_market_pipeline.py) | — |
| [`lsv_parametric.py`](lsv_parametric.py) | Sequential bounded calibration of LSV leverage to European Black implied volatilities. | [`fitters.lsv_projection`](lsv_projection.py), [`models.logsv.params`](../models/logsv/params.py), [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`products.payoffs`](../products/payoffs.py), [`utils._arrays`](../utils/_arrays.py), [`utils.config`](../utils/config.py) | [test_lsv_parametric.py](../tests/test_lsv_parametric.py) | — |
| [`lsv_projection.py`](lsv_projection.py) | Conditional variance and one-pass leverage projection on joint log-forward/volatility densities. | [`data.option_chain`](../data/option_chain.py), [`models.logsv.params`](../models/logsv/params.py), [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`models.lsv.propagation`](../models/lsv/propagation.py), [`pde_solvers`](../pde_solvers/__init__.py)<br>Lazy [`pricers.local_vol_pde_pricer`](../pricers/local_vol_pde_pricer.py), [`pricers.logsv_pde_pricer`](../pricers/logsv_pde_pricer.py) | [test_lsv_projection.py](../tests/test_lsv_projection.py) | — |
| [`surface_checks.py`](surface_checks.py) | Finite-domain checks for standard European Black volatility surfaces. | [`fitters.diagnostics`](diagnostics.py) | [test_surface_diagnostics.py](../tests/test_surface_diagnostics.py) | — |
| [`sparse_local_vol.py`](sparse_local_vol.py) | Fit a time-homogeneous local-volatility smile to five six-month equity quotes. | [`data.option_chain`](../data/option_chain.py), [`fitters.surface_checks`](surface_checks.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.local_vol_pde_pricer`](../pricers/local_vol_pde_pricer.py) | [brc_local_vol.py](../../../examples/brc_local_vol.py) | — |
| [`sparse_surface.py`](sparse_surface.py) | Calibrate successive sparse smiles and report coarse and refined implied-volatility errors. | [`data.option_chain`](../data/option_chain.py), [`fitters.surface_checks`](surface_checks.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.local_vol_pde_pricer`](../pricers/local_vol_pde_pricer.py) | [test_structured_product_extensions.py](../tests/test_structured_product_extensions.py) | — |
