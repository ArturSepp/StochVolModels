# stochvolmodels

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2022-08-03](https://github.com/ArturSepp/StochVolModels/commit/b35a931a94e680b89a59550deb998541549e980a)*

Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

[Publications and BibTeX](https://artursepp.github.io/ArturSepp/publications/?utm_source=github&utm_medium=readme&utm_campaign=StochVolModels&utm_content=publications) · [Research, talks and slides](https://artursepp.com/research/?utm_source=github&utm_medium=readme&utm_campaign=StochVolModels&utm_content=research)

**Calibrate the Karasinski–Sepp log-normal stochastic volatility model with quadratic drift
(LogSV) to an option chain and simulate paths from the fitted model in Python.**

Supply European option quotes to fit the implied-volatility surface. The same fitted
parameters drive Fourier pricing and Monte Carlo paths of the asset, volatility and
integrated variance. [Fit LogSV and simulate paths](#fit-logsv-and-simulate-paths)

**Install:** `pip install stochvolmodels` · **Import:** `stochvolmodels` · **Status:** stable core, provisional modules labelled in the [map](https://stochvolmodels.readthedocs.io/en/latest/models_and_methods.html)

[![PyPI](https://img.shields.io/pypi/v/stochvolmodels?style=flat-square)](https://pypi.org/project/stochvolmodels/)
[![Python](https://img.shields.io/pypi/pyversions/stochvolmodels?style=flat-square)](https://pypi.org/project/stochvolmodels/)
[![CI](https://github.com/ArturSepp/StochVolModels/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ArturSepp/StochVolModels/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/stochvolmodels/badge/?version=latest)](https://stochvolmodels.readthedocs.io/en/latest/)
[![License](https://img.shields.io/github/license/ArturSepp/StochVolModels.svg?style=flat-square)](LICENSE.txt)
[![Downloads](https://static.pepy.tech/badge/stochvolmodels)](https://pepy.tech/project/stochvolmodels)
[![Monthly](https://static.pepy.tech/badge/stochvolmodels/month)](https://pepy.tech/project/stochvolmodels)
[![Open LogSV quickstart in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArturSepp/StochVolModels/blob/main/examples/getting_started/quickstart_colab.ipynb)

**Paper:** Sepp, A. and Rakhmonov, P. (2023), *Log-normal stochastic volatility model with quadratic drift*, [International Journal of Theoretical and Applied Finance, 26(8)](https://www.worldscientific.com/doi/10.1142/S0219024924500031). See [Statement of need](#statement-of-need) for the six papers the repository reproduces and [Citation](#citation) for the full BibTeX list.

**Documentation:** [stochvolmodels.readthedocs.io](https://stochvolmodels.readthedocs.io/en/latest/) ·
[offline quickstart](examples/getting_started/quickstart.py) ·
[reproduce the JOSS submission](docs/getting_started.md#reproduce-the-joss-submission) ·
[seven-model pricing and calibration tutorial](docs/one_factor_sv.md) ·
[LogSV quickstart in Colab](https://colab.research.google.com/github/ArturSepp/StochVolModels/blob/main/examples/getting_started/quickstart_colab.ipynb) ·
[Submitted JOSS paper (2.20.0)](https://github.com/ArturSepp/StochVolModels/blob/joss-2.20.0/paper.md)

| Task | Where to start |
|---|---|
| Models and methods | [Compare pricers, calibration methods and stability tiers](https://stochvolmodels.readthedocs.io/en/latest/models_and_methods.html) |
| Price and calibrate on your option chain | [Five-minute quickstart](https://stochvolmodels.readthedocs.io/en/latest/getting_started.html#run-the-authoritative-quickstart) · [Calibration](https://stochvolmodels.readthedocs.io/en/latest/calibration.html) |
| Papers and replication | [Paper ledger and replication commands](https://stochvolmodels.readthedocs.io/en/latest/reproducing_the_papers.html) · [Citation](https://stochvolmodels.readthedocs.io/en/latest/#citation) |

---

## Why stochvolmodels

`stochvolmodels` is the reference implementation of quadratic-drift LogSV, maintained
by one of the model's originators. Volatility mean-reverts through a quadratic drift, and
its exposure to asset returns can produce either sign of implied-volatility skew. The
Fourier pricer approximates the model's transform by an affine expansion. Monte Carlo
simulation gives an independent way to value a payoff under the same dynamics. Heston
is available as a benchmark on the same quotes. [LogSV dynamics and pricing](docs/logsv_model.md)

## Five-minute quickstart

Price a three-month at-the-money call with a forward and strike of 1. The installed
package runs this example offline without credentials, local YAML, `qis` or OptionChainAnalytics.

```python
import stochvolmodels as svm

params = svm.LogSvParams(
    sigma0=1.0,
    theta=1.0,
    kappa1=5.0,
    kappa2=5.0,
    beta=0.2,
    volvol=2.0,
)
price, implied_vol = svm.LogSVPricer().price_vanilla(
    params=params,
    ttm=0.25,
    forward=1.0,
    strike=1.0,
    optiontype="C",
)
print(f"price={price:.6f}, implied_vol={implied_vol:.6f}")
```

Numba compiles the numerical kernels on the first call. The [2.20.0 reference run](docs/getting_started.md#run-the-authoritative-quickstart)
gives the following price and annualised implied volatility.

```text
price=0.197698, implied_vol=1.001478
```

The fuller [repository quickstart](examples/getting_started/quickstart.py) prices a two-maturity
synthetic chain and prints two five-strike slices with deterministic reference values including
`vanilla_price=0.197698` and `six_month_atm_price=0.275623`. To run the full example, clone
the repository and run the following command from its root.

```console
python examples/getting_started/quickstart.py
```

The pinned `2.6.0` release reports `vanilla_price=0.197331`,
`vanilla_ivol=0.999577`, `six_month_atm_price=0.275202` and
`six_month_atm_ivol=0.995757`. Use its version-matched tagged quickstart, as described
in the [installation guide](docs/getting_started.md), when reproducing that release.

## Fit LogSV and simulate paths

The bundled Bitcoin chain has 49 quotes across four expiries. This example fits initial
volatility, long-run volatility, volatility beta and residual volatility of volatility.
`PARAMS4` holds the two mean-reversion rates fixed. The fit imposes the martingale
condition for the money-market measure, which is also the measure used for simulation.

```python
import numpy as np
import stochvolmodels as svm
from stochvolmodels.models.logsv import LogSvModel

chain = svm.get_btc_test_chain_data()
start = svm.LogSvParams(sigma0=1.2, theta=0.6, kappa1=2.21, kappa2=2.18,
                        beta=-0.5, volvol=1.0)
fitted = svm.LogSVPricer().calibrate_model_params_to_chain(
    option_chain=chain, params0=start, fourier={},
    model_calibration_type=svm.LogsvModelCalibrationType.PARAMS4,
    constraints_type=svm.ConstraintsType.MMA_MARTINGALE,
)
paths = LogSvModel(fitted).simulate_paths(
    measure="Q_MMA", observation_times=np.r_[0.0, chain.ttms],
    spot0=1.0, n_paths=4096, steps_per_year=360, seed=17,
)
levels = paths.assets[:, :, 0]
sigma = paths.states["sigma"]
integrated_variance = paths.states["quadratic_variance"]
```

To fit your own `OptionChain`, supply times to expiry in years, forwards, discount factors,
strikes, call/put codes and bid and ask implied volatilities as annualised decimals.
You can supply explicit mids in `mid_ivs` from 2.21.0. The full Bitcoin fit takes several minutes.
[Option-chain inputs](docs/option_chains_and_conventions.md#calibration-to-explicit-mid-ivs) ·
[Calibration settings and bounds](docs/calibration.md)

To run new scenarios, keep `fitted` and change the observation times, path count or seed.
If you already have a parameter estimate, pass your own `LogSvParams` directly to
`LogSvModel`. This provisional path interface takes classical LogSV parameters with a unit
volatility backbone. Each array above has one row per path and one column per observation,
including time zero. Here the asset is a zero-drift level starting at one, and `sigma`
is annualised volatility. [Runnable example (from 2.21.0)](examples/getting_started/calibrate_and_simulate_logsv.py) ·
[Path simulation source](src/stochvolmodels/models/logsv/model.py)

## Installation

Install using
```bash
python -m pip install stochvolmodels
```
Upgrade using
```bash
pip install --upgrade stochvolmodels
```
Clone using
```bash
git clone https://github.com/ArturSepp/StochVolModels.git
```

Core dependencies:
- `python >= 3.11.5`
- `vanilla-option-pricers >= 2.1.0`
- `numba >= 0.60.0`
- `numpy >= 2.0`
- `scipy >= 1.12.0`
- `pandas >= 2.2.0`
- `matplotlib >= 3.8.0`
- `seaborn >= 0.13.0`

The package requires Python 3.11.5 or newer. Versions 2.6.0 through 2.18.7 required
Python 3.11 or newer. Python 3.12 is the development and primary CI interpreter.
Published version 2.5.0 retains its original Python 3.10 requirement.

Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `research` | `mpmath >= 1.3.0`, `qis >= 6.4.1`, `option-chain-analytics[cboe] >= 6.4.0` | option-chain calibration, local Parquet data, and scripts in `papers/` |
| `visualization` | `plotly >= 5.0.0` | interactive figures |
| `numerical` | `scikit-learn >= 1.3.0`, `statsmodels >= 0.14.2` | statistical fits |
| `jupyter` | `jupyter`, `notebook`, `jupyterlab`, `ipykernel`, `ipywidgets` | notebooks |

Install an extra using
```bash
python -m pip install "stochvolmodels[research]"
```
The library itself imports none of these: `import stochvolmodels` needs the core dependencies only.
Pinned contributor lint and audit tools live in PEP 735 groups and are installed with `uv`; see
[Testing](#testing).

Paper workflows and cached-data examples read two machine-local roots from the ignored
`src/stochvolmodels/settings.yaml` (copy `settings.yaml.example` and set `RESOURCE_PATH` and
`OUTPUT_PATH`); `stochvolmodels.local_path` returns them as absolute strings with a trailing
separator, following the `qis` convention. The local YAML is not included in Git or package
distributions; PyYAML is loaded only when it exists.

## Table of contents

1. [Why stochvolmodels](#why-stochvolmodels)
2. [Five-minute quickstart](#five-minute-quickstart)
3. [Fit LogSV and simulate paths](#fit-logsv-and-simulate-paths)
4. [Installation](#installation)
5. [Statement of need](#statement-of-need)
6. [Overview](#overview)
7. [Examples](#examples)
8. [Testing](#testing)
9. [Changelog](#changelog)
10. [Feedback & contributing](#feedback-contributing)
11. [Acknowledgments](#acknowledgments)
12. [Citation](#citation)
13. [Ecosystem](#ecosystem)
14. [License](#license)
15. [Disclaimer](#disclaimer)

## Statement of need

A stochastic-volatility specification is only evaluated when its analytic prices, its simulated
prices and its calibrated implied volatilities can be put side by side on quotes with explicit
conventions. `stochvolmodels` provides that workflow for the quadratic-drift log-normal SV model
and the Heston benchmark, and the same analytics power the research: the repository's `papers/`
directory reproduces the computations and figures of the papers below, from the quadratic-drift
log-normal SV model to cryptocurrency inverse options, robust stochastic volatility modelling,
impermanent-loss hedging in DeFi, stochastic volatility for the factor HJM framework and jump
risk premia under clustered jumps.

| Paper | Implemented analytics | Where |
|---|---|---|
| Sepp, A. and Rakhmonov, P. (2023), *Log-normal Stochastic Volatility Model with Quadratic Drift*, [IJTAF 26(8)](https://www.worldscientific.com/doi/10.1142/S0219024924500031) | The LogSV model: moment-generating-function Fourier pricing, Monte Carlo dynamics, martingale constraints and calibration; the paper figures and equation-mapped analysis | `pricers/logsv_pricer.py`, [`papers/logsv_model_with_quadratic_drift_ijtaf_2023`](papers/logsv_model_with_quadratic_drift_ijtaf_2023), [LogSV model](docs/logsv_model.md) |
| Sepp, A. and Rakhmonov, P. (2026), [*What Is a Robust Stochastic Volatility Model? Measure Changes, Martingality and a Common Pricing Method*](https://arxiv.org/abs/2612.36323). Revised 22 December 2026. Submitted to *Frontiers of Mathematical Finance*. Earlier version [SSRN 4647027](https://ssrn.com/abstract=4647027) | Seven stochastic volatility specifications on 38 surfaces. The synthetic example runs offline. The empirical study requires separate market inputs. | [Supported models and pricing example](papers/robust_volatility_models_2026/README.md#seven-supported-models) · [Replication and data](papers/robust_volatility_models_2026/README.md) |
| Lucic, V. and Sepp, A. (2024), *Valuation and Hedging of Cryptocurrency Inverse Options*, [Quantitative Finance 24(7), 851–869](https://www.tandfonline.com/doi/full/10.1080/14697688.2024.2364804) | Inverse-option valuation and hedging, with the Bitcoin chain calibration | [`papers/inverse_options_qf_2023`](papers/inverse_options_qf_2023), [inverse options](docs/inverse_options.md), [Bitcoin options](docs/app_bitcoin_options.md), [strategy backtests and exhibits in VolTradingStrats](https://github.com/ArturSepp/VolTradingStrats/blob/main/papers/crypto_options_qf_2024/README.md) |
| Lipton, A., Lucic, V. and Sepp, A. (2025), *Unified approach for hedging impermanent loss of liquidity provision*, [Digital Finance 7(3), 429–477](https://link.springer.com/article/10.1007/s42521-025-00144-5) | Impermanent-loss hedging analytics | [`papers/unified_approach_for_hedging_il_df_2025`](papers/unified_approach_for_hedging_il_df_2025), [impermanent-loss hedging](docs/app_impermanent_loss_hedging.md) |
| Sepp, A. and Rakhmonov, P. (2025), *Stochastic Volatility for Factor Heath-Jarrow-Morton Framework*, [Review of Derivatives Research 28(3), article 12](https://link.springer.com/article/10.1007/s11147-025-09217-4) (preprint [SSRN 4646925](https://ssrn.com/abstract=4646925)) | Factor HJM stochastic-volatility pricing (experimental research surface) | [`papers/sv_for_factor_hjm_rdr_2025`](papers/sv_for_factor_hjm_rdr_2025), [factor HJM](docs/factor_hjm_stochastic_volatility.md) |
| Liu, F., Packham, N. and Sepp, A. (2027), *Jump risk premia in the presence of clustered jumps*, forthcoming in *SIAM Journal on Financial Mathematics* ([2025 preprint](https://arxiv.org/abs/2510.21297)) | Bivariate Hawkes option valuation and related estimation and calibration | [Author manuscript](papers/jump_risk_premia_clustered_jumps_sifin_2027/paper/hawkes.pdf), [replication scope](papers/jump_risk_premia_clustered_jumps_sifin_2027/README.md), [Hawkes model](docs/hawkes_jump_diffusion.md) |
| Lipton, A. and Sepp, A. (2022), *Toward an efficient hybrid method for pricing barrier options on assets with stochastic volatility*, [*Wilmott* 2022(121), 74–88](https://doi.org/10.54946/wilm.11053) · [arXiv 2202.07849](https://arxiv.org/abs/2202.07849) · [SSRN 4035813](https://ssrn.com/abstract=4035813) | Conditional heat-potential and Monte Carlo comparisons on generated paths | [Figure runner and author-source inventory](papers/barrier_options_sv_wilmott_2022/README.md) |
| Sepp, A. and Rakhmonov, P. (2026), *Rough log-normal stochastic volatility with quadratic drift: second-moment stability and the martingale property under positive correlation*, working paper, 24 November 2026. [arXiv 2611.32791](https://arxiv.org/abs/2611.32791) · [DOI 10.48550/arXiv.2611.32791](https://doi.org/10.48550/arXiv.2611.32791) | Figures 2 and 3 run from the checkout using model parameters and published Monte Carlo summaries. Figure 1 uses the authors’ local calibration archive. | [Paper and reference figures](papers/rough_volterra_lognormal_sv_model_2026/README.md) · [Run the figures](papers/rough_volterra_lognormal_sv_model_2026/replication/README.md) |

The [replication index](docs/reproducing_the_papers.md) records the data each study needs. The GMM risk-premia study and its SPX panels are local. The GMM pricer provides an offline example of the underlying pricing law. [Gaussian-mixture pricer](examples/pricers/run_gmm_pricer.py)

### Independent research use

- [Mueller et al. (2024), §4.1](https://arxiv.org/html/2410.22568v1#S4.SS1) used
  StochVolModels to price 19 vanilla options at each step of a Heston simulation
  for a deep-hedging experiment.
- [Brongers (2026), §4.1](https://arxiv.org/html/2608.29423v1#S4.SS1) cites the
  factor HJM reference implementation as the basis for numerical conventions
  and Fourier pricing.
- [Li et al. (2026), Table 5](https://arxiv.org/html/2612.21946v1#A2.T5) include
  14 tasks from this repository in the SWE-Quant coding benchmark. These evaluate
  code changes, not the pricing accuracy of a released package.

## Overview

### Models and methods

Choose a model, then follow a method name to its implementation guide. A dash means
no entry is listed. The [full map](docs/models_and_methods.md) explains the stability
tiers, numerical methods and examples. The **Since** column marks features added
from 2.21.0. The first pricing column includes direct quadrature.

<!-- models-and-methods:begin -->
| Model | Transform or analytic pricing | Monte Carlo | PDE | Calibration | Stability tier | Since | Article | Runnable example | Paper |
|---|---|---|---|---|---|---|---|---|---|
| Karasinski–Sepp LogSV (quadratic drift) | [`LogSVPricer`](docs/logsv_model.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](docs/logsv_model.md#implementation-in-stochvolmodels) | [`LogSvPdePricer`](docs/software_design.md#logsv-vanilla-pde-valuation) | [`calibrate_model_params_to_chain`](docs/calibration.md#implementation-in-stochvolmodels) | Stable, provisional PDE | 2.20.0 or earlier | [LogSV](docs/logsv_model.md) | [Vanillas](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/logsv_model.py) | [IJTAF 2023](docs/logsv_model.md#references) |
| Heston | [`HestonPricer`](docs/heston_model.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](docs/heston_model.md#calibration-and-simulation) | — | [`calibrate_model_params_to_chain`](docs/heston_model.md#calibration-and-simulation) | Stable | 2.20.0 or earlier | [Heston](docs/heston_model.md) | [Smile](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/heston_model.py) | [Heston 1993](docs/heston_model.md#references) |
| One-factor SV (linear LogSV, Gaussian volatility, ExpOU, GARCH diffusion and 3/2) | [`OneFactorSVPricer`](docs/software_design.md#one-factor-transform-pricing) | [`model_mc_price_chain`](docs/one_factor_sv.md#compare-the-three-month-at-the-money-call) | — | [`fit_chain`](docs/software_design.md#one-factor-calibration) | Provisional | 2.21.0 | [One-factor SV](docs/one_factor_sv.md) | [Seven models](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/one_factor_sv.py) | [2026 manuscript](docs/app_robust_volatility_models.md#references) |
| Approximate LogSV smile | [`calc_logsv_ivols`](docs/logsv_smile_fitter.md#implementation-in-stochvolmodels) | — | — | [`fit_logsv_ivols`](docs/logsv_smile_fitter.md#implementation-in-stochvolmodels) | Provisional | 2.20.0 or earlier | [Smile fitter](docs/logsv_smile_fitter.md) | [One slice](https://github.com/ArturSepp/StochVolModels/blob/main/examples/fitters/run_logsv_smile_fitter.py) | — |
| Hawkes jump-diffusion | [`HawkesJDPricer`](docs/hawkes_jump_diffusion.md#implementation-in-stochvolmodels) | [`model_mc_price_chain`](docs/hawkes_jump_diffusion.md#simulation-and-calibration) | — | [`calibrate_model_params_to_chain`](docs/hawkes_jump_diffusion.md#simulation-and-calibration) | Advanced | 2.20.0 or earlier | [Clustered jumps](docs/hawkes_jump_diffusion.md) | [Jump risk](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/hawkes_jump_diffusion.py) | [2025 preprint](docs/hawkes_jump_diffusion.md#references) |
| Regime-switching LogSV | [`RegimeSwitchLogSVPricer`](docs/api.md#provisional-and-experimental-surfaces) | [`model_mc_price_chain`](docs/api.md#provisional-and-experimental-surfaces) | — | — | Provisional | 2.20.0 or earlier | [Regimes](docs/software_design.md#models-without-an-article) | [Conditional calls](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| Rough LogSV (PDE at H = 1/2) | — | [`RoughLogSVPricer.model_mc_price_chain`](docs/rough_logsv.md#pricing-interface) | [`price_chain_result`](docs/rough_logsv.md#pricing-interface) | — | Experimental | 2.20.0 or earlier | [Rough LogSV](docs/rough_logsv.md) | [Constant volatility](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_rough_logsv_pricer.py) | [2026 preprint](docs/rough_logsv.md#references) |
| TGARCH | — | [`TgarchModel.simulate_paths`](docs/software_design.md#models-without-an-article) | — | — | Provisional | 2.20.0 or earlier | [Recursion](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/models/tgarch/README.md) | [Path tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_tgarch_paths.py) | — |
| Gaussian-mixture terminal law | [`GmmPricer`](docs/terminal_distribution_models.md#implementation-in-stochvolmodels) | — | — | [`calibrate_model_params_to_chain`](docs/terminal_distribution_models.md#calibration) | Stable | 2.20.0 or earlier | [Mixture](docs/terminal_distribution_models.md#mixture-of-normal-log-returns) | [Smiles](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/terminal_distribution_models.py) | [Mixture literature](docs/terminal_distribution_models.md#references) |
| Student-t terminal law | [`TdistPricer`](docs/terminal_distribution_models.md#implementation-in-stochvolmodels) | — | — | [`calibrate_model_params_to_chain`](docs/terminal_distribution_models.md#calibration) | Stable | 2.20.0 or earlier | [Simple returns](docs/terminal_distribution_models.md#student-t-simple-return) | [Smiles](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/terminal_distribution_models.py) | [Student-t literature](docs/terminal_distribution_models.md#references) |
| Inverse-gamma normal terminal law | [`InverseGammaNormalPricer`](docs/api.md#provisional-and-experimental-surfaces) | — | — | — | Provisional | 2.20.0 or earlier | [Terminal law](docs/software_design.md#models-without-an-article) | [One expiry](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_inverse_gamma_pricer.py) | — |
| Factor HJM rates | [`logsv_chain_de_pricer`](docs/api.md#stochastic-volatility-for-factor-hjm-rates) | [`calc_mc_vols`](docs/api.md#stochastic-volatility-for-factor-hjm-rates) | — | — | Experimental | 2.20.0 or earlier | [Factor HJM](docs/factor_hjm_stochastic_volatility.md) | [Rates](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/factor_hjm_stochastic_volatility.py) | [RDR 2025](docs/factor_hjm_stochastic_volatility.md#references) |
| Black–Scholes–Merton | [`compute_bsm_vanilla_price`](docs/api.md#black-scholes-merton-analytics) | — | — | — | Stable | 2.20.0 or earlier | [Vanilla prices](docs/european_option_pricing.md#implementation-in-stochvolmodels) | [Black price](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/european_option_pricing.py) | — |
| Bachelier | [`compute_normal_price`](docs/api.md#absolute-normal-bachelier-analytics) | — | — | — | Stable | 2.20.0 or earlier | [Normal prices](docs/european_option_pricing.md#implementation-in-stochvolmodels) | [Normal price](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/european_option_pricing.py) | — |
| Deterministic local volatility | — | — | [`LocalVolPdePricer`](docs/software_design.md#deterministic-local-volatility) | [`DupireRecoverer`](docs/software_design.md#continuous-dupire-inversion) | Provisional | 2.20.0 or earlier | [Local volatility](docs/local_volatility_and_lsv.md) | [Dupire](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/local_volatility_and_lsv.py) | — |
| American calls and puts | — | — | [`AmericanLocalVolPricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/american_local_vol.py), [`AmericanLSVPricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/american_lsv.py) | [`deamericanise`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/calibration/american_classical.py) | Provisional | Unreleased | [American calls and puts](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#american-calls-and-puts) | [Cash dividend call](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_american_local_vol_pricer.py), [LSV put](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_american_lsv_pricer.py) | — |
| Local stochastic volatility (LSV) | — | [`LSVMonteCarloPricer`](docs/software_design.md#lsv-monte-carlo) | [`LogSvPdePricer`](docs/software_design.md#jump-aware-lsv-pde-pricing) | [`LSVMarketPipeline`](docs/software_design.md#lsv-market-calibration) | Provisional | 2.20.0 or earlier | [Leverage](docs/local_volatility_and_lsv.md) | [Fit and reprice](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/local_volatility_and_lsv.py) | — |
| Finite-difference PDE solvers | — | — | [`PDE1DSolver`](docs/api.md#finite-difference-pde-solvers) · [`PDE2DADISolver`](docs/api.md#finite-difference-pde-solvers) | — | Provisional | 2.20.0 or earlier | [Solvers](docs/pde_solvers.md) | [Grid refinement](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/pde_solvers.py) | — |
| Compound-Poisson exponential jumps | — | — | [`ExponentialJumpProcess`](docs/api.md#compound-poisson-exponential-jumps) | — | Provisional | 2.21.0 | [Two-name survival](docs/pde_solvers.md#two-name-survival-with-continuous-barriers) | [First default](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pde_solvers/run_two_name_survival.py) | — |
| Density and path valuation | [`DensityPricer`](docs/api.md#density-states-and-valuation) | [`value_paths`](docs/software_design.md#analytic-and-monte-carlo-paths) | — | — | Provisional | 2.20.0 or earlier | [Payoffs](docs/api.md#provisional-and-experimental-surfaces) | [Density](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pricers/run_density_pricer.py) · [Path tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_path_valuation.py) | — |
| Correlated local volatility basket | — | [`CorrelatedLocalVolModel`](docs/software_design.md#single-payment-otc-valuation) | — | [`fit_sparse_local_vol`](docs/software_design.md#single-payment-otc-valuation) · [`fit_sparse_local_vol_surface`](docs/api.md#structured-product-quote-targets-and-model-sensitivities) | Provisional | 2.21.0 | [Basket](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/models/basket/README.md) | [Marginals](https://github.com/ArturSepp/StochVolModels/blob/main/examples/brc_local_vol.py) | — |
| Barrier reverse convertibles | — | [`quote_brc_coupon`](docs/software_design.md#single-payment-otc-valuation) · [`value_brc`](docs/api.md#barrier-reverse-convertibles) | — | — | Provisional | 2.21.0 | [Barrier notes](docs/software_design.md#single-payment-otc-valuation) | [Coupon and mark](https://github.com/ArturSepp/StochVolModels/blob/main/examples/brc_local_vol.py) | — |
| Accumulators and decumulators | — | — | [`quote_accumulator_strike`](docs/api.md#accumulators-and-decumulators) · [`value_accumulator`](docs/api.md#accumulators-and-decumulators) | — | Provisional | 2.21.0 | [Fixings](docs/software_design.md#scheduled-accumulators-and-decumulators) | [Strike and mark](https://github.com/ArturSepp/StochVolModels/blob/main/examples/accumulator_local_vol.py) | — |
| Memory autocalls | [`price_autocall`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#autocall-quadrature) | — | — | — | Provisional | 2.21.0 | [Quadrature](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/README.md#autocall-quadrature) | [Pricing tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_autocall.py) | — |
| Impermanent loss | [`compute_bsm_il_value` · `logsv_il_pricer`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/pricers/impermanent_loss.py) | — | — | — | Provisional | Unreleased | [Hedging](docs/app_impermanent_loss_hedging.md) | [LogSV](https://github.com/ArturSepp/StochVolModels/blob/main/papers/unified_approach_for_hedging_il_df_2025/replication/run_logsv_for_il_payoff.py) | [Lipton, Lucic and Sepp (2025)](https://github.com/ArturSepp/StochVolModels/blob/main/papers/unified_approach_for_hedging_il_df_2025/README.md) |
| Historical volatility estimation and forecasting | — | — | — | [`fit_volatility_forecaster`](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/estimation/forecasting/README.md#forecast-without-looking-ahead) | Provisional | 2.20.0 or earlier | [OHLC estimators](docs/api.md#ohlc-volatility-estimation) · [Forecasts](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/estimation/forecasting/README.md) | [Price bars](https://github.com/ArturSepp/StochVolModels/blob/main/examples/estimation/run_ohlc.py) · [Walk forward](https://github.com/ArturSepp/StochVolModels/blob/main/examples/estimation/run_volatility_forecast.py) | — |
<!-- models-and-methods:end -->

### Analytics at a glance

A **model** specifies parameters and the supported dynamics, transform or terminal law. A **payoff** describes a contract's observations, cash flow and settlement units. A **pricer** combines a model, contract and valuation method to produce a premium or the instrument's documented quote. For example, the factor HJM adapters return annual normal implied volatility for swaptions and futures options. The examples multiply the absolute rate quote by 10,000 to display bp per square-root year.

`OptionChain` holds market observations by expiry. A path-dependent contract implements `products.Payoff`, and `stochvolmodels.valuation` discounts path cash flows or integrates a terminal density. `ModelPricer.price_chain` is the common pricing entry point. Fitters consume market quotes, historical estimators consume observed time series, and PDE solvers propagate supplied coefficients and boundary conditions. [Package ownership and module maps](src/stochvolmodels/README.md)

| Analytical question | Runnable checkout example | Guide |
|---|---|---|
| How do I price or calibrate a classical LogSV smile? | [LogSV model](examples/docs/logsv_model.py) | [LogSV dynamics and transform](docs/logsv_model.md) |
| How do Heston prices compare across strikes? | [Heston pricer](examples/pricers/run_heston_pricer.py) | [Heston model](docs/heston_model.md) |
| How do I check the experimental rough-LogSV pricer in the constant-volatility limit? | [Rough LogSV pricer](examples/pricers/run_rough_logsv_pricer.py) | [Rough LogSV and scope of replay](docs/rough_logsv.md) |
| How do I price an ATM option under two volatility regimes? | [Regime-switching LogSV](examples/pricers/run_regime_switch_logsv_pricer.py) | [Regime model modules](src/stochvolmodels/models/regime_logsv/README.md) |
| How do I propagate a density or value a local-vol or LSV vanilla? | [Local volatility and LSV](examples/docs/local_volatility_and_lsv.py) | [Generators, PDE pricing and leverage calibration](docs/local_volatility_and_lsv.md) |
| Which contracts can a GMM, Student-t or inverse-gamma terminal law value? | [GMM and Student-t](examples/docs/terminal_distribution_models.py) · [inverse-gamma](examples/pricers/run_inverse_gamma_pricer.py) | [Terminal distributions](docs/terminal_distribution_models.md) |
| How far is a fitted price or IV from its market quote? | [Native quote and fit reports](examples/docs/surface_diagnostics.py) | [Fit diagnostics](docs/surface_diagnostics.md) |
| Which OCA contracts and price units produced those residuals? | [Synthetic OCA reconstruction and fit](examples/fitters/oca_surface_diagnostics.py) | [OCA provenance handoff](docs/surface_diagnostics.md#optional-oca-provenance) |
| How do I forecast realized volatility from historical prices? | [Walk-forward forecast](examples/estimation/run_volatility_forecast.py) | [Forecast horizons, features and targets](src/stochvolmodels/estimation/forecasting/README.md) |
| How do I add a model and check its pricer? | [Constant-volatility tutorial](examples/pricers/run_add_model.py) | [Pricer interface](docs/software_design.md#the-pricer-interface) |

The package root lists its stable names in `stochvolmodels.__all__`. Model capabilities, path valuation and PDE interfaces are provisional direct imports. Rough LogSV and factor HJM are experimental. The [stability guide](docs/software_design.md#stability-tiers-and-exports) describes historical aliases and each tier's import contract.

The [package guide](src/stochvolmodels/README.md) traces market inputs through models,
numerical methods, payoffs and tests. The [seven-model comparison](papers/robust_volatility_models_2026/README.md#seven-supported-models)
uses the one-factor pricer available from 2.21.0 to price the same synthetic option
with Chebyshev and Monte Carlo methods.

### Implement a model or pricer

- For a new vanilla engine, subclass [`ModelPricer`](src/stochvolmodels/pricers/model_pricer.py)
  and implement `price_chain`. Return one vector of discounted prices per expiry,
  in strike order. The base class supplies single-option pricing, slice pricing
  and implied-volatility inversion. Implement simulation and calibration only
  for the capabilities the model supports. Start with the
  [constant-volatility example](examples/pricers/run_add_model.py).
- For a new diffusion in the shared one-factor engine, follow the
  [model registration checklist](src/stochvolmodels/models/README.md#add-a-one-factor-family).
  Import `ModelParams` from `stochvolmodels.models.base`. Keep dynamics in the model
  family and numerical method selection in the pricer.
- For an established reference, see `LogSVPricer` and `HestonPricer`. Check
  [software design](docs/software_design.md) for API stability and
  [contributing](CONTRIBUTING.md) for the test and review workflow.

## Examples

### Highlighted examples

**Computing model prices and vols** ([`examples/pricers/run_lognormal_sv_pricer.py`](examples/pricers/run_lognormal_sv_pricer.py)):

```python
import numpy as np
from stochvolmodels import LogSVPricer, LogSvParams, OptionChain

logsv_pricer = LogSVPricer()
params = LogSvParams(sigma0=1.0, theta=1.0, kappa1=5.0, kappa2=5.0, beta=0.2, volvol=2.0)

# 1. compute the price
model_price, vol = logsv_pricer.price_vanilla(params=params,
                                             ttm=0.25,
                                             forward=1.0,
                                             strike=1.0,
                                             optiontype='C')
print(f"price={model_price:0.4f}, implied vol={vol: 0.2%}")

# 2. prices for slices
model_prices, vols = logsv_pricer.price_slice(params=params,
                                             ttm=0.25,
                                             forward=1.0,
                                             strikes=np.array([0.9, 1.0, 1.1]),
                                             optiontypes=np.array(['P', 'C', 'C']))

# 3. prices for option chain with uniform strikes
option_chain = OptionChain.get_uniform_chain(ttms=np.array([0.083, 0.25]),
                                            ids=np.array(['1m', '3m']),
                                            strikes=np.linspace(0.9, 1.1, 3))
model_prices, vols = logsv_pricer.compute_chain_prices_with_vols(option_chain=option_chain, params=params)
```

**Calibration to sample Bitcoin options data** and **comparison of model prices with Monte
Carlo** (same script):

```python
import stochvolmodels as sv

btc_option_chain = sv.get_btc_test_chain_data()
params0 = LogSvParams(sigma0=0.8, theta=1.0, kappa1=5.0, kappa2=None, beta=0.15, volvol=2.0)
btc_calibrated_params = logsv_pricer.calibrate_model_params_to_chain(option_chain=btc_option_chain,
                                                                    params0=params0,
                                                                    constraints_type=sv.ConstraintsType.INVERSE_MARTINGALE)
logsv_pricer.plot_model_ivols_vs_bid_ask(option_chain=btc_option_chain,
                                         params=btc_calibrated_params)

uniform_chain_data = OptionChain.to_uniform_strikes(obj=btc_option_chain, num_strikes=31)
logsv_pricer.plot_comp_mma_inverse_options_with_mc(option_chain=uniform_chain_data,
                                                  params=btc_calibrated_params,
                                                  nb_path=400000)
```

The full fitted-surface and analytic-versus-Monte-Carlo figures are generated by the paper
workflow in [`papers/logsv_model_with_quadratic_drift_ijtaf_2023`](papers/logsv_model_with_quadratic_drift_ijtaf_2023)
and are not committed as build artifacts.

**Heston slices across correlations** ([`examples/pricers/run_heston_pricer.py`](examples/pricers/run_heston_pricer.py)):

```python
import numpy as np
import matplotlib.pyplot as plt
from stochvolmodels import HestonPricer, HestonParams, OptionChain

params_dict = {'rho=0.0': HestonParams(v0=0.2**2, theta=0.2**2, kappa=4.0, volvol=0.75, rho=0.0),
               'rho=-0.4': HestonParams(v0=0.2**2, theta=0.2**2, kappa=4.0, volvol=0.75, rho=-0.4),
               'rho=-0.8': HestonParams(v0=0.2**2, theta=0.2**2, kappa=4.0, volvol=0.75, rho=-0.8)}

option_chain = OptionChain.get_uniform_chain(ttms=np.array([0.25]), ids=np.array(['3m']), strikes=np.linspace(0.8, 1.15, 20))
option_slice = option_chain.get_slice(id='3m')

pricer = HestonPricer()
pricer.plot_model_slices_in_params(option_slice=option_slice, params_dict=params_dict)
plt.show()
```

**Approximate smile fit on the bundled chain** — one two-maturity chain captured from OCA's
deterministic simulator ships with the package; it is generated data rather than a vendor
snapshot:

```python
import numpy as np

from stochvolmodels.data.sample_option_chains import get_oca_simulated_chain_data
from stochvolmodels.fitters import calc_logsv_ivols, fit_logsv_ivols

chain = get_oca_simulated_chain_data()
idx = 1  # one-month slice
log_strikes = np.log(chain.strikes_ttms[idx] / chain.forwards[idx])
mid_vols = 0.5 * (chain.bid_ivs[idx] + chain.ask_ivs[idx])
fit = fit_logsv_ivols(log_strikes, mid_vols, chain.ttms[idx])
fitted_vols = calc_logsv_ivols(log_strikes, **fit)
```

The same chain can be passed to `LogSVPricer.calibrate_model_params_to_chain()` for a full
analytic model calibration.

### Structured products (from 2.21.0)

To fit a five-strike six-month smile for each underlying and price a worst-of barrier
reverse convertible, run the [offline BRC example](examples/brc_local_vol.py). The
[OTC pricing guide](docs/software_design.md#single-payment-otc-valuation) describes its market inputs,
monitoring conventions, coupon units and batch interface.

The [barrier put example](examples/barrier_logsv_vs_local_vol.py) reports daily
knock-in and knock-out put prices under LogSV and local volatility fitted to the
same vanilla quotes, with European controls and the combined standard error of
each price difference.

To quote a zero-premium accumulator or decumulator on the same type of marginal
and mark its accrued cash after knock-out, run the [accumulator example](examples/accumulator_local_vol.py).

### Runnable examples

| Data route | Local data needed | SVM entry point | Example |
|---|---|---|---|
| Bundled OCA-generated chain | No | `get_oca_simulated_chain_data()` | [`run_logsv_smile_fitter.py`](examples/fitters/run_logsv_smile_fitter.py) |
| Any normalised OCA panel | No for OCA's simulator | `load_option_chain()` | [`run_oca_logsv_calibration.py`](examples/fitters/run_oca_logsv_calibration.py) |
| OCA CBOE cache | Yes | `load_cboe_option_chain()` | [`load_cboe_option_chain.py`](examples/data/load_cboe_option_chain.py) |
| OCA ThetaData EOD cache | Yes | `load_thetadata_option_chain()` | [`run_spy_thetadata_month.py`](examples/data/run_spy_thetadata_month.py) |
| OCA Tardis hourly archive | Yes | `load_tardis_hourly_option_chain()` | clustered-jump paper workflows |
| OCA Tardis 08:00 UTC EOD cache | Yes | `load_tardis_eod_option_chain()` | clustered-jump chain calibration |

The CBOE, ThetaData and Tardis loaders require your own local caches. These caches are
separate from the bundled examples. OCA handles provider access, normalisation and caching.
For calibration, SVM receives strikes, option types, forwards, discounts and bid and ask
IVs. The loaders also accept explicit mid IVs from 2.21.0. The cached routes need
`pip install "stochvolmodels[research]"` and `RESOURCE_PATH` in the local settings file; the
[examples guide](examples/README.md) describes each loader and the cache layout, and
[`papers/jump_risk_premia_clustered_jumps_sifin_2027/README.md`](papers/jump_risk_premia_clustered_jumps_sifin_2027/README.md)
sets the script-by-script Tardis hourly-versus-EOD data policy. The
[`examples/docs/`](examples/docs/) scripts are the canonical scripts of the documentation
articles. Each concrete pricer has an offline example under [`examples/pricers/`](examples/pricers/).
The [example index](examples/README.md#offline-pricing-and-estimation) also gives the commands
for OHLC variance estimation and walk-forward volatility forecasting.

### From method to implementation

| Method | Implementation | Article · script |
|---|---|---|
| Fourier pricing from the moment generating function (IJTAF paper) | `LogSVPricer.price_chain` | [European option pricing](docs/european_option_pricing.md), [affine expansion](docs/affine_expansion.md) · [`european_option_pricing.py`](examples/docs/european_option_pricing.py) |
| Analytic versus Monte Carlo validation | `model_mc_price_chain`, `compute_mc_chain_implied_vols` | [analytic vs Monte Carlo](docs/analytic_vs_monte_carlo.md) · [`analytic_vs_monte_carlo.py`](examples/docs/analytic_vs_monte_carlo.py) |
| Martingale conditions and skews | `ConstraintsType` | [martingale conditions and skews](docs/martingale_conditions_and_skews.md) · [`martingale_conditions_and_skews.py`](examples/docs/martingale_conditions_and_skews.py) |
| Calibration to a chain | `calibrate_model_params_to_chain` | [calibration](docs/calibration.md) · [`calibration.py`](examples/docs/calibration.py) |
| Inverse options (Quantitative Finance paper) | inverse-option payoff branches | [inverse options](docs/inverse_options.md) · [`inverse_options.py`](examples/docs/inverse_options.py) |
| Quadratic variance options | `examples/pricers` QVAR runners | [quadratic variance options](docs/quadratic_variance_options.md) · [`quadratic_variance_options.py`](examples/docs/quadratic_variance_options.py) |
| Reproducing the papers | `papers/` | [reproducing the papers](docs/reproducing_the_papers.md) |

## Testing

```bash
uv sync --locked --group test
uv run --no-sync pytest
uv run --locked --only-group lint ruff check --select F,TID251,TID253,ICN src/stochvolmodels
```

From a source checkout, the complete public artifact and documentation path is verified with:

```console
uv sync --python 3.13 --locked --group test --extra docs
uv run --no-sync pytest -m "not slow"
uv run --no-sync pytest -m slow
uv run --no-sync pytest --cov=stochvolmodels --cov-report=json
uv run --no-sync python scripts/check_coverage_scopes.py coverage.json
uv run --no-sync python -m sphinx -W --keep-going -b html docs docs/_build/html
uv build
uv run --no-project python scripts/check_sdist_contents.py dist/*.tar.gz
uv run --no-project python scripts/check_wheel_contents.py dist/*.whl
```

See the [testing and coverage guide](https://stochvolmodels.readthedocs.io/en/latest/testing_and_coverage.html)
and the [full verification guide](https://stochvolmodels.readthedocs.io/en/latest/getting_started.html).

## Changelog

Release history is maintained in [CHANGELOG.md](CHANGELOG.md).

## Feedback & contributing <a name="feedback-contributing"></a>

- **Bug:** [report a reproducible bug](https://github.com/ArturSepp/StochVolModels/issues/new?template=bug_report.yml), including the package version, Python/platform, inputs, and expected versus actual result.
- **Feature:** [request a feature](https://github.com/ArturSepp/StochVolModels/issues/new?template=feature_request.yml), describing the payoff, quote convention, or model edge case, the current workaround, and the smallest useful API.
- **Question or methodology:** search or open an [issue](https://github.com/ArturSepp/StochVolModels/issues) and name the model, paper section, or convention involved.
- **Contribution:** read [CONTRIBUTING.md](CONTRIBUTING.md) for scope, development commands, numerical-change rules, and pull-request guidance.

## Acknowledgments

- Parviz Rakhmonov, co-developer of the log-normal stochastic volatility model with quadratic
  drift that the package implements.

## Citation

Machine-readable metadata is available in [`CITATION.cff`](CITATION.cff). If you use this
package in your research, please cite the software and the relevant papers.
For the 2026 robust volatility revision, `sepprakhmonov2026robust`,
`sepprakhmonov2023b` and `sepp2023robust` refer to the same
[working paper](https://artursepp.github.io/ArturSepp/publications/?utm_source=github&utm_medium=readme&utm_campaign=StochVolModels&utm_content=sepprakhmonov2023b#sepprakhmonov2023b).
Keep the key used in your manuscript.

```bibtex
@misc{sepp2026stochvolmodels,
  author    = {Sepp, Artur},
  title     = {{StochVolModels}: valuation, calibration and simulation of stochastic volatility models in {Python}},
  year      = {2026},
  version   = {2.22.0},
  publisher = {Python Package Index},
  url       = {https://pypi.org/project/stochvolmodels/}
}

@article{sepprakhmonov2023,
title={Log-normal stochastic volatility model with quadratic drift},
author={Sepp, Artur and Rakhmonov, Parviz},
journal={International Journal of Theoretical and Applied Finance},
volume={26},
number={8},
year={2023},
pages={2450003},
doi={10.1142/S0219024924500031},
url={https://www.worldscientific.com/doi/10.1142/S0219024924500031}
}

@article{lucicsepp2024,
title={Valuation and hedging of cryptocurrency inverse options},
author={Lucic, Vladimir and Sepp, Artur},
journal={Quantitative Finance},
volume={24},
number={7},
pages={851--869},
year={2024},
note={Preprint: https://ssrn.com/abstract=4606748},
doi={10.1080/14697688.2024.2364804},
url={https://www.tandfonline.com/doi/full/10.1080/14697688.2024.2364804}
}

@article{sepprakhmonov2025,
title={Stochastic volatility for factor {Heath--Jarrow--Morton} framework},
author={Sepp, Artur and Rakhmonov, Parviz},
volume={28},
number={3},
pages={12},
year={2025},
journal={Review of Derivatives Research},
doi={10.1007/s11147-025-09217-4},
note={Preprint: https://ssrn.com/abstract=4646925},
url={https://link.springer.com/article/10.1007/s11147-025-09217-4}
}

@article{liptonlucicsepp2025,
  author={Lipton, Alex and Lucic, Vladimir and Sepp, Artur},
  title={Unified approach for hedging impermanent loss of liquidity provision},
  journal={Digital Finance},
  volume={7},
  number={3},
  pages={429--477},
  year={2025},
  note={Preprint: https://ssrn.com/abstract=4887298},
  doi={10.1007/s42521-025-00144-5},
  url={https://link.springer.com/article/10.1007/s42521-025-00144-5}
}

@article{liupackhamsepp2025,
  author  = {Liu, Francis and Packham, Natalie and Sepp, Artur},
  title   = {Jump risk premia in the presence of clustered jumps},
  journal = {SIAM Journal on Financial Mathematics},
  year    = {2027},
  note    = {Forthcoming. 2025 preprint arXiv:2510.21297, DOI 10.48550/arXiv.2510.21297},
  url     = {https://arxiv.org/abs/2510.21297}
}

@article{liptonsepp2022barriers,
  author={Lipton, Alexander and Sepp, Artur},
  title={Toward an efficient hybrid method for pricing barrier options on assets with stochastic volatility},
  journal={Wilmott},
  year={2022},
  volume={2022},
  number={121},
  month={September},
  pages={74--88},
  note={Preprints: arXiv:2202.07849 and SSRN 4035813},
  doi={10.54946/wilm.11053},
  url={https://doi.org/10.54946/wilm.11053}
}

@unpublished{sepprakhmonov2026robust,
  author = {Sepp, Artur and Rakhmonov, Parviz},
  title  = {What Is a Robust Stochastic Volatility Model? Measure Changes, Martingality and a Common Pricing Method},
  year   = {2026},
  note   = {Working paper. Revised 22 December 2026. Submitted to Frontiers of Mathematical Finance.},
  url    = {https://arxiv.org/abs/2612.36323}
}

@unpublished{sepprakhmonov2026rough,
  author={Sepp, Artur and Rakhmonov, Parviz},
  title={Rough log-normal stochastic volatility with quadratic drift: second-moment stability and the martingale property under positive correlation},
  year={2026},
  note={Working paper. Submitted to Quantitative Finance and arXiv on 24 November 2026},
  doi={10.48550/arXiv.2611.32791},
  url={https://arxiv.org/abs/2611.32791}
}
```

## Ecosystem

This package is part of an open-source Python stack for quantitative finance. The
[ArturSepp profile](https://github.com/ArturSepp) is the canonical catalogue:

| Package | Purpose |
|---|---|
| [`qis`](https://github.com/ArturSepp/QuantInvestStrats) | Performance analytics, backtesting, and factsheet reporting |
| [`optimalportfolios`](https://github.com/ArturSepp/OptimalPortfolios) | Portfolio construction and rolling backtesting |
| [`factorlasso`](https://github.com/ArturSepp/factorlasso) | Sparse factor-model estimation |
| [`bbg-fetch`](https://github.com/ArturSepp/BloombergFetch) | Bloomberg data in pandas DataFrames |
| [`option-chain-analytics`](https://github.com/ArturSepp/OptionChainAnalytics) | Point-in-time option-chain data and queries |
| [`vanilla-option-pricers`](https://github.com/ArturSepp/VanillaOptionPricers) | Numba-vectorised BSM and Bachelier pricing |
| [`stochvolmodels`](https://github.com/ArturSepp/StochVolModels) *(this package)* | Stochastic-volatility pricing and calibration |
| [`vol-trading-strats`](https://github.com/ArturSepp/VolTradingStrats) | Option strategy backtests with delta hedging and P&L attribution |
| [`trendfollowing`](https://github.com/ArturSepp/TrendFollowingSystems) | Closed-form trend-following analytics |
| [`privateassets`](https://github.com/ArturSepp/privateassets) | Multi-factor PME for private assets |
| [`goal-based-allocation`](https://github.com/ArturSepp/GoalBasedAllocation) | Goal-based allocation under regime-switching jump-diffusions |

For this package, `vanilla-option-pricers` is a runtime dependency; the `research` extra adds `qis`
and `option-chain-analytics`.

## License

MIT — see [LICENSE.txt](LICENSE.txt).

## Disclaimer

`stochvolmodels` is distributed FREE & WITHOUT ANY WARRANTY under the MIT License. See
[LICENSE.txt](LICENSE.txt) in the release for details. Use the routes in
[Feedback & contributing](#feedback-contributing) for bugs, feature requests and
methodology questions.
