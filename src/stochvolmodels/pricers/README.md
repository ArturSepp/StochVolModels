# stochvolmodels.pricers

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Combine a model with an instrument and valuation method. ModelPricer derives slice and single-option helpers from price_chain.

[Parent package guide](../README.md).

## Price a chain or add a pricer

`ModelPricer.price_chain` is the required method for a new vanilla adapter.
Return one discounted premium vector per expiry in the input strike order.
The base class provides slice pricing and implied-volatility inversion.
Declare unsupported simulation or fitting features explicitly. Follow the
[constant-volatility example](../../../examples/pricers/run_add_model.py)
for a small implementation and test put–call parity before adding calibration.

For the provisional one-factor API, `supported_methods(params)` lists available
transforms. `SVMethod.CHEBYSHEV` covers the seven specifications in the
[model table](../../../papers/robust_volatility_models_2026/README.md).
Heston also supports `EXACT_TRANSFORM` and both LogSV drifts support
`AFFINE_EXPANSION`. Use `fit_chain` with `SVFitSpec` for a bounded fit.
Omitted coordinates stay fixed. Check the selected quotes, residuals and
grid sensitivity before interpreting parameters.

### One-factor Monte Carlo

For the seven one-factor families, use `OneFactorSVPricer.model_mc_price_chain`
with European calls and puts under the money-market measure. For example, given
an `OptionChain` and its model parameters,

```python
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer

pricer = OneFactorSVPricer()
diagnostics = {}
prices, errors = pricer.model_mc_price_chain(
    chain, params, nb_path=131072, seed=20261218, refinement=1, diagnostics=diagnostics,
)
```

Each row follows the input quote order. Errors are in discounted price units
and use independent antithetic pair means by default. The conditional estimator
integrates the independent return shock. Its capped call uses the known forward
as a control. Set `capped=False` for ordinary conditional prices or
`estimator="direct"` for ordinary simulated payoffs. The direct estimator
ignores `capped`.

For a paired resolution check, keep the expiry partition, path count, seed
and block size fixed. Increase `refinement` by one to halve each step. For
non-Heston conditional prices, `richardson=True` combines adjacent grids as
twice the fine price minus the coarse price. The reported error uses the
paired combination. Inspect `diagnostics["finest_level"]` and
`diagnostics["noninvertible"]` before converting premiums to implied
volatility. The inherited `compute_mc_chain_implied_vols` expects an explicit
matching `nb_path` when the configuration changes the default path count.
Chebyshev remains the default for `price_chain` and `fit_chain`.

- [factor_hjm](factor_hjm/README.md) — Experimental factor HJM rate curves, affine expansions and Monte Carlo.
- [logsv](logsv/README.md) — Historical import paths for the LogSV parameters, affine expansion, moments and backbone fitter.
- [rough_logsv](rough_logsv/README.md) — Compatibility imports for experimental rough LogSV controls, pricing and split-step simulation.
- [tdist](tdist/README.md) — Value European contracts under the Student-t terminal law and invert premiums to implied volatility.

### Autocall quadrature

Use [AutocallTerms](../products/autocall.py) for a single underlying with an
annual memory coupon payable on first call. Express future observations in
years from valuation. Coupon years measure the total accrued entitlement
from issue. Discount each possible payment once with its own discount factor.

```python
import numpy as np

from stochvolmodels.pricers.autocall import price_autocall
from stochvolmodels.products.autocall import AutocallTerms

# Six years of quarterly observations and a flat 4% continuous discount rate.
years = np.arange(1, 25) / 4
times = np.rint(365 * years) / 365
terms = AutocallTerms(observation_times=times, coupon_years=years)
price = price_autocall(
    terms, spot_ratio=1.0, discount_factors=np.exp(-0.04 * times),
    volatility=0.18, decrement=0.02, overhedge=0.03,
)
coupon = price.issue_coupon(target=0.985)
assert np.isclose(price.pv(coupon), 0.985)
```

This example gives an annual coupon of 15.1117%. For a live mark, remove
elapsed dates, preserve cumulative accruals, update the spot ratio and
discount factors, then pass the original coupon to `pv`. A quarterly note
with two missed observations pays 0.75 coupon years on its next success.
A miss at maturity pays no coupon. Below the terminal put barrier it returns
the spot ratio, and otherwise it returns par.

A vector of `call_barriers` supports step-down calls. A positive `overhedge`
smooths the pricing weights immediately below the call and put barriers.
`AutocallTerms.redemption` uses the exact thresholds for settlements.
The scalar `decrement` sets the negative drift of the underlying ratio.
The rate curve enters through the supplied discount factors. Each observation
uses composite Gauss–Legendre quadrature, with 16 nodes per panel by default.
Increase `order` to check convergence.

### American calls and puts

Use [the pricing example](../../../examples/pricers/run_american_local_vol_pricer.py) to price a listed call
with a cash dividend, compare puts with equal total variance, or supply a local-volatility smile.
The provisional `AmericanLocalVolPricer.price_slice` accepts one expiry in years, positive
nominal strikes and `C` or `P` codes. Rates and residual income are continuously compounded.
The market includes all ex-dates through a single declared horizon, including payments after
the option expires. The model assumes no payments beyond that horizon.

Supply annual decimal volatility on the log pure-forward grid
`x = log((S - D) / H)`. Here D is the remaining cash floor and H is the forward less D.
A dividend changes spot to `(1 - fraction) * spot - cash` at fixed x. The expiry payoff
uses the ex-dividend spot. Exercise can occur immediately before the payment, including
at expiry. Choose European, specified dates or American exercise with immediate settlement.
See [Wiedemann, Jacquier and Gonon, equations 1–16](https://arxiv.org/abs/2612.37692).

The pricer solves two backward equations on the same grid in time-zero currency. It adds
their signed difference to a European reference from shifted Black or a forward density.
Each positive expiry has at least 64 time intervals, split at all event and curve knots.
When exercise is possible today, `american` is the larger of the resulting value and
immediate exercise. The raw signed difference stays in `premium`. Use `floor_adjustment`
to see how much the intrinsic floor added to the reported price per share.
Inspect `raw_american`, `raw_european` and the optional step diagnostics when refining
the mesh. A nonpositive shifted strike or zero expiry has no pure-stock implied volatility.

For a supplied money-market `LSVModel`, use the provisional [LSV example](../../../examples/pricers/run_american_lsv_pricer.py).
`AmericanLSVPricer.price_slice` accepts the same market, exercise dates and strikes.
Supply a Markovian LogSV law with H = 0.5 and no active jumps. Leverage acts on the
pure-stock log state. The mixed coefficient is the full covariance η L β σ².
The [HV-IT update](https://arxiv.org/abs/1309.0110) carries a multiplier between steps
and clears it at event projections. Inspect the exercise mask by volatility and compare
`implicit_residual` across time meshes separately from `complementarity`.
The European reference uses one `LogSvPdePricer` density per expiry. Refine both
axes, time steps and tail widths to assess the reported price.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Combine a model with an instrument and valuation method. | — | [quickstart.py](../../../examples/getting_started/quickstart.py) | — |
| [`american_local_vol.py`](american_local_vol.py) | Price listed calls and puts with early exercise and discrete dividends. | [`data.american`](../data/american.py), [`data.option_chain`](../data/option_chain.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pde_solvers.obstacle_1d`](../pde_solvers/obstacle_1d.py), [`pde_solvers.operators_1d`](../pde_solvers/operators_1d.py), [`pde_solvers.tridiagonal`](../pde_solvers/tridiagonal.py), [`pricers.local_vol_pde_pricer`](local_vol_pde_pricer.py) | [run_american_local_vol_pricer.py](../../../examples/pricers/run_american_local_vol_pricer.py) | — |
| [`american_lsv.py`](american_lsv.py) | Price listed calls and puts under supplied LogSV leverage and discrete dividends. | [`data.american`](../data/american.py), [`data.option_chain`](../data/option_chain.py), [`models.lsv`](../models/lsv/__init__.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pde_solvers.adi`](../pde_solvers/adi.py), [`pde_solvers.obstacle_2d`](../pde_solvers/obstacle_2d.py), [`pde_solvers.operators_2d`](../pde_solvers/operators_2d.py), [`pde_solvers.tridiagonal`](../pde_solvers/tridiagonal.py), [`pricers.american_local_vol`](american_local_vol.py), [`pricers.logsv_pde_pricer`](logsv_pde_pricer.py) | [run_american_lsv_pricer.py](../../../examples/pricers/run_american_lsv_pricer.py) | — |
| [`autocall.py`](autocall.py) | Price memory autocalls with lognormal quadrature on arbitrary fixing schedules. | [`products.autocall`](../products/autocall.py), [`products.payoffs`](../products/payoffs.py) | [test_autocall.py](../tests/test_autocall.py) | — |
| [`_fourier_calibration.py`](_fourier_calibration.py) | Common calibration grid, fixed IV objective and independent fitted-premium validation. | [`data.option_chain`](../data/option_chain.py), [`pricers.model_pricer`](model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.config`](../utils/config.py) | [test_fourier_calibration.py](../tests/test_fourier_calibration.py) | — |
| [`_prepared_fourier.py`](_prepared_fourier.py) | Store Heston and LogSV transform samples, certify new quotes and refine accepted panels. | [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py) | [test_prepared_heston_grid.py](../tests/test_prepared_heston_grid.py) | — |
| [`_prepared_logsv.py`](_prepared_logsv.py) | Reprice LogSV initial-volatility scenarios and sensitivities on a checked grid. | [`data.option_chain`](../data/option_chain.py), [`models.logsv.affine_expansion`](../models/logsv/affine_expansion.py), [`models.logsv.model`](../models/logsv/model.py), [`pricers._prepared_fourier`](_prepared_fourier.py) | [test_prepared_logsv_grid.py](../tests/test_prepared_logsv_grid.py) | — |
| [`density_pricer.py`](density_pricer.py) | Compatibility imports for density states and vanilla density valuation. | [`data.density`](../data/density.py), [`valuation`](../valuation/__init__.py) | [test_pde_density_pricing.py](../tests/test_pde_density_pricing.py) | — |
| [`gmm_pricer.py`](gmm_pricer.py) | Gaussian-mixture terminal-distribution pricing and calibration. | [`data.option_chain`](../data/option_chain.py), [`models.gmm`](../models/gmm/__init__.py), [`pricers.model_pricer`](model_pricer.py), [`utils.config`](../utils/config.py), [`utils.funcs`](../utils/funcs.py) | [run_gmm_pricer.py](../../../examples/pricers/run_gmm_pricer.py) | — |
| [`hawkes_jd_pricer.py`](hawkes_jd_pricer.py) | Hawkes jump-diffusion pricer with self- and cross-exciting jump intensities. | [`data.option_chain`](../data/option_chain.py), [`models.hawkes_jd.params`](../models/hawkes_jd/params.py), [`models.hawkes_jd.transforms`](../models/hawkes_jd/transforms.py), [`pricers.model_pricer`](model_pricer.py), [`utils.config`](../utils/config.py), [`utils.funcs`](../utils/funcs.py), [`utils.mc_payoffs`](../utils/mc_payoffs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [run_hawkes_jd_pricer.py](../../../examples/pricers/run_hawkes_jd_pricer.py) | — |
| [`heston_pricer.py`](heston_pricer.py) | Heston transform pricing with historical or adaptive grids, calibration and Monte Carlo. | [`data.option_chain`](../data/option_chain.py), [`models.heston.kernels`](../models/heston/kernels.py), [`models.heston.model`](../models/heston/model.py), [`models.heston.params`](../models/heston/params.py), [`pricers._fourier_calibration`](_fourier_calibration.py), [`pricers._prepared_fourier`](_prepared_fourier.py), [`pricers.model_pricer`](model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.config`](../utils/config.py), [`utils.funcs`](../utils/funcs.py), [`utils.mc_payoffs`](../utils/mc_payoffs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [run_heston_pricer.py](../../../examples/pricers/run_heston_pricer.py) | — |
| [`inverse_gamma_pricer.py`](inverse_gamma_pricer.py) | Price a single-expiry European option chain under the inverse-gamma/normal terminal law. | [`data.option_chain`](../data/option_chain.py), [`models.inverse_gamma`](../models/inverse_gamma/__init__.py), [`pricers.model_pricer`](model_pricer.py), [`utils.config`](../utils/config.py) | [run_inverse_gamma_pricer.py](../../../examples/pricers/run_inverse_gamma_pricer.py) | — |
| [`local_vol_pde_pricer.py`](local_vol_pde_pricer.py) | Opt-in one-dimensional forward PDE valuation of deterministic local-volatility vanillas. | [`data.option_chain`](../data/option_chain.py), [`models.lsv.local_vol`](../models/lsv/local_vol.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.model_pricer`](model_pricer.py), [`products.payoffs`](../products/payoffs.py), [`utils.config`](../utils/config.py) | [run_local_vol_pde_pricer.py](../../../examples/pricers/run_local_vol_pde_pricer.py) | — |
| [`logsv_pde_pricer.py`](logsv_pde_pricer.py) | Opt-in forward-density pricing for European LogSV calls and puts. | [`data.option_chain`](../data/option_chain.py), [`models.logsv`](../models/logsv/__init__.py), [`models.logsv.coefficients`](../models/logsv/coefficients.py), [`models.logsv.params`](../models/logsv/params.py), [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.propagation`](../models/lsv/propagation.py), [`pde_solvers`](../pde_solvers/__init__.py), [`pricers.model_pricer`](model_pricer.py), [`products.payoffs`](../products/payoffs.py), [`utils.config`](../utils/config.py) | [run_logsv_pde_pricer.py](../../../examples/pricers/run_logsv_pde_pricer.py) | — |
| [`logsv_pricer.py`](logsv_pricer.py) | LogSV chain pricing with uniform or frozen Fourier grids, calibration and Monte Carlo. | [`data.option_chain`](../data/option_chain.py), [`fitters.logsv_backbone`](../fitters/logsv_backbone.py), [`models.logsv._calibration_sensitivities`](../models/logsv/_calibration_sensitivities.py), [`models.logsv.affine_expansion`](../models/logsv/affine_expansion.py), [`models.logsv.calibration_spec`](../models/logsv/calibration_spec.py), [`models.logsv.params`](../models/logsv/params.py), [`models.logsv.simulation`](../models/logsv/simulation.py), [`models.rough_logsv.kernel_fit`](../models/rough_logsv/kernel_fit.py), [`models.rough_logsv.split_simulation`](../models/rough_logsv/split_simulation.py), [`pricers._prepared_logsv`](_prepared_logsv.py), [`pricers.model_pricer`](model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.config`](../utils/config.py), [`utils.funcs`](../utils/funcs.py), [`utils.mc_payoffs`](../utils/mc_payoffs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py)<br>Lazy [`calibration.model`](../calibration/model.py) | [run_rough_logsv_perf.py](../../../examples/models/run_rough_logsv_perf.py) | — |
| [`lsv_mc_pricer.py`](lsv_mc_pricer.py) | European LSV vanilla prices and sampling errors on the original option-chain strikes. | [`data.model_paths`](../data/model_paths.py), [`data.option_chain`](../data/option_chain.py), [`models.logsv`](../models/logsv/__init__.py), [`models.lsv`](../models/lsv/__init__.py), [`models.lsv.simulation`](../models/lsv/simulation.py), [`pricers.model_pricer`](model_pricer.py), [`products.payoffs`](../products/payoffs.py), [`utils.config`](../utils/config.py), [`valuation.mc_estimators`](../valuation/mc_estimators.py) | [run_lsv_mc_pricer.py](../../../examples/pricers/run_lsv_mc_pricer.py) | — |
| [`model_pricer.py`](model_pricer.py) | Value chains through the model adapter and derive single-option, slice and IV helpers. | [`data.option_chain`](../data/option_chain.py), [`models.base`](../models/base.py), [`utils.config`](../utils/config.py), [`utils.plots`](../utils/plots.py) | [run_add_model.py](../../../examples/pricers/run_add_model.py) | — |
| [`regime_switch_logsv_pricer.py`](regime_switch_logsv_pricer.py) | Transform, Fourier, and chain pricing for equilibrium regime-switching LogSV. | [`data.option_chain`](../data/option_chain.py), [`models.logsv.affine_expansion`](../models/logsv/affine_expansion.py), [`models.regime_logsv.equilibrium`](../models/regime_logsv/equilibrium.py), [`models.regime_logsv.params`](../models/regime_logsv/params.py), [`models.regime_logsv.simulation`](../models/regime_logsv/simulation.py), [`pricers.model_pricer`](model_pricer.py), [`utils.config`](../utils/config.py), [`utils.mc_payoffs`](../utils/mc_payoffs.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [run_regime_switch_logsv_pricer.py](../../../examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| [`rough_logsv_pricer.py`](rough_logsv_pricer.py) | Standalone experimental rough-logSV pricer for the validated paper workflow. | [`models.rough_logsv._classical_pde`](../models/rough_logsv/_classical_pde.py), [`models.rough_logsv.multilevel`](../models/rough_logsv/multilevel.py), [`models.rough_logsv.params`](../models/rough_logsv/params.py), [`pricers.model_pricer`](model_pricer.py), [`utils.config`](../utils/config.py) | [test_public_api_contracts.py](../tests/test_public_api_contracts.py) | — |
| [`tdist_pricer.py`](tdist_pricer.py) | Student-t terminal-distribution pricing and calibration. | [`data.option_chain`](../data/option_chain.py), [`models.tdist.distribution`](../models/tdist/distribution.py), [`models.tdist.params`](../models/tdist/params.py), [`pricers.model_pricer`](model_pricer.py), [`pricers.tdist.analytics`](tdist/analytics.py), [`utils.config`](../utils/config.py), [`utils.funcs`](../utils/funcs.py) | [run_tdist_pricer.py](../../../examples/pricers/run_tdist_pricer.py) | — |
| [`_barrier_monitoring.py`](_barrier_monitoring.py) | Within-step any-name lower-barrier probabilities under a frozen log diffusion. | — | [brc_local_vol.py](../../../examples/brc_local_vol.py) | — |
| [`barrier_reverse_convertible.py`](barrier_reverse_convertible.py) | Cash-settled worst-of BRC pricing in the settlement money-market measure. | [`models.basket.model`](../models/basket/model.py), [`models.basket.simulation`](../models/basket/simulation.py), [`models.lsv.simulation`](../models/lsv/simulation.py), [`pricers._barrier_monitoring`](_barrier_monitoring.py), [`products.barrier_reverse_convertible`](../products/barrier_reverse_convertible.py), [`valuation`](../valuation/__init__.py) | [brc_local_vol.py](../../../examples/brc_local_vol.py) | — |
| [`brc_exposures.py`](brc_exposures.py) | Estimate BRC spot and volatility sensitivities with paired Monte Carlo paths. | [`pricers.barrier_reverse_convertible`](barrier_reverse_convertible.py) | [test_structured_product_extensions.py](../tests/test_structured_product_extensions.py) | — |
| [`accumulator.py`](accumulator.py) | Quote par strikes and value fixed-strike accumulators by propagating the settlement-measure density between scheduled closes. | [`models.basket`](../models/basket/__init__.py), [`pde_solvers`](../pde_solvers/__init__.py), [`products.accumulator`](../products/accumulator.py) | [accumulator_local_vol.py](../../../examples/accumulator_local_vol.py) | — |
| [`chebyshev_pricer.py`](chebyshev_pricer.py) | Evaluate raw return transforms on a Chebyshev collocation grid. | [`models._factor`](../models/_factor.py), [`models.gaussian_vol`](../models/gaussian_vol/__init__.py), [`models.heston.params`](../models/heston/params.py), [`models.one_factor`](../models/one_factor.py) | [test_chebyshev_pricer.py](../tests/test_chebyshev_pricer.py) | — |
| [`one_factor_sv.py`](one_factor_sv.py) | Price one-factor Europeans by transform or Monte Carlo and simulate terminal states and paths. | [`data.option_chain`](../data/option_chain.py), [`models.exp_ou`](../models/exp_ou/__init__.py), [`models.garch_diffusion`](../models/garch_diffusion/__init__.py), [`models.gaussian_vol`](../models/gaussian_vol/__init__.py), [`models.heston.model`](../models/heston/model.py), [`models.heston.params`](../models/heston/params.py), [`models.logsv.affine_expansion`](../models/logsv/affine_expansion.py), [`models.logsv.params`](../models/logsv/params.py), [`models.logsv.path_expansion`](../models/logsv/path_expansion.py), [`models.one_factor`](../models/one_factor.py), [`models.three_halves`](../models/three_halves/__init__.py), [`pricers.chebyshev_pricer`](chebyshev_pricer.py), [`pricers.model_pricer`](model_pricer.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.config`](../utils/config.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py)<br>Lazy [`models.lsv.simulation`](../models/lsv/simulation.py), [`pricers._one_factor_mc`](_one_factor_mc.py), [`pricers._sv_calibration`](_sv_calibration.py), [`utils.funcs`](../utils/funcs.py) | [test_one_factor_mc_prices.py](../tests/test_one_factor_mc_prices.py) | — |
| [`_one_factor_mc.py`](_one_factor_mc.py) | Price grouped European payoffs on shared expiry grids and estimate uncertainty for paired extrapolation. | [`models.heston.params`](../models/heston/params.py), [`models.one_factor`](../models/one_factor.py), [`utils.mc_payoffs`](../utils/mc_payoffs.py), [`valuation`](../valuation/__init__.py)<br>Typing [`data.option_chain`](../data/option_chain.py), [`models.lsv.simulation`](../models/lsv/simulation.py) | [test_one_factor_mc_prices.py](../tests/test_one_factor_mc_prices.py) | — |
| [`_sv_parameters.py`](_sv_parameters.py) | Map bounded smile coordinates and enforce native martingale and stationary moment conditions. | [`models.exp_ou`](../models/exp_ou/__init__.py), [`models.garch_diffusion`](../models/garch_diffusion/__init__.py), [`models.gaussian_vol`](../models/gaussian_vol/__init__.py), [`models.heston.params`](../models/heston/params.py), [`models.logsv.params`](../models/logsv/params.py), [`models.one_factor`](../models/one_factor.py), [`models.three_halves`](../models/three_halves/__init__.py), [`pricers.one_factor_sv`](one_factor_sv.py) | [test_one_factor_sv_calibration.py](../tests/test_one_factor_sv_calibration.py) | — |
| [`_sv_calibration.py`](_sv_calibration.py) | Select market quotes, freeze the inversion and verify the final fit and expansion gap. | [`data.option_chain`](../data/option_chain.py), [`models.one_factor`](../models/one_factor.py), [`pricers._sv_parameters`](_sv_parameters.py), [`pricers.model_pricer`](model_pricer.py), [`pricers.one_factor_sv`](one_factor_sv.py), [`utils._fourier_quadrature`](../utils/_fourier_quadrature.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [test_one_factor_sv_calibration.py](../tests/test_one_factor_sv_calibration.py) | — |
| [`impermanent_loss.py`](impermanent_loss.py) | Price impermanent loss with BSM and LogSV and compute the BSM forward delta. | [`models.logsv.affine_expansion`](../models/logsv/affine_expansion.py), [`models.logsv.params`](../models/logsv/params.py), [`utils.mgf_pricer`](../utils/mgf_pricer.py) | [test_impermanent_loss_pricers.py](../tests/test_impermanent_loss_pricers.py) | — |
