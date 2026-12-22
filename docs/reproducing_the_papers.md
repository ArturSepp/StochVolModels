---
myst:
  html_meta:
    description: >-
      Run the Python commands for the LogSV and factor HJM papers. Recreate the volatility density
      and USD swaption fits, and check which figures need historical data.
---

<a id="research-papers-and-replication"></a>

# Reproduce stochastic volatility papers and figures in Python

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/StochVolModels/commit/e9e01403a6ba36aad7708049028c64438a606234)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

The repository includes article manuscripts and research code for published and accepted papers,
including the bivariate Hawkes model in the accepted SIFIN article. Its experimental rough-logSV implementation
also accompanies an authors' working draft, identified separately below. This page maps the
papers to documentation, describes figure replication, and records data prerequisites
and the known issues of the paper directories.

## Replication commands

From the root of a source checkout, install the research extra once:

```console
python -m pip install -e ".[research]"
```

Choose a figure to regenerate. Each command writes its image, numerical table and manifest
to a new or empty directory outside the checkout.

| Paper and figure | Command to run from the repository root |
|---|---|
| LogSV with quadratic drift (IJTAF), Fig. 1. [Steady-state volatility density](volatility_distribution_and_moments.md) from the paper's model parameters. | `python -m scripts.docs_analytics.run --only steady_state_density.png --output-root ../svm-logsv-fig1` |
| Factor HJM (RDR), Fig. 5. [USD swaption smiles](app_swaptions_and_sofr_options.md) from the recorded market snapshot and the paper module's parameters. | `python -m scripts.docs_analytics.run --only rdr_fig5_swaption_fit.png --output-root ../svm-hjm-fig5` |

The [figure inventory](#published-figures-on-this-site) identifies the source of each exhibit.
To regenerate and validate the full bundle, then check the committed previews, run:

```console
python -m scripts.docs_analytics.run --all --output-root ../svm-all-figures
python -m scripts.docs_analytics.validate --run-root ../svm-all-figures
python -m scripts.docs_analytics.run --verify
```

`--only <exhibit>` regenerates one exhibit. Each documentation page's numbers are asserted by its
canonical script, which runs offline, for example `python examples/docs/app_swaptions_and_sofr_options.py`;
the [examples page](examples.md) lists them all. The narrow offline test lane of the IJTAF results
runs with `pytest -m paper_replication`. The paper directories' own entry points run from the
repository root, for example `python -m papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.figures.article_figures`;
read `papers/README.md` and the README of the directory first.

## The papers

The table links publisher, Crossref or arXiv records. The authors confirmed the SIFIN acceptance on 23 November 2026. The local authors' draft below has a separate
provenance record.

| Paper | Status | In the repository | Documentation pages |
|---|---|---|---|
| Sepp and Rakhmonov (2023), Log-normal stochastic volatility model with quadratic drift, *International Journal of Theoretical and Applied Finance* 26(8), 2450003, [DOI 10.1142/S0219024924500031](https://doi.org/10.1142/S0219024924500031) | Published, open access (CC BY 4.0) | PDF and LaTeX in `papers/logsv_model_with_quadratic_drift_ijtaf_2023/paper/`; figure code in `replication/figures/`, with theory, calibration, empirical and verification modules under `replication/` | [Log-normal SV model](logsv_model.md), [steady state and moments](volatility_distribution_and_moments.md), [martingale conditions](martingale_conditions_and_skews.md), [affine expansion](affine_expansion.md), [Fourier pricing](european_option_pricing.md), [inverse options](inverse_options.md), [QV options](quadratic_variance_options.md), [Monte Carlo schemes](monte_carlo_simulation.md), [analytic versus Monte Carlo](analytic_vs_monte_carlo.md), [calibration](calibration.md), [Bitcoin options](app_bitcoin_options.md) |
| Sepp and Rakhmonov (2025), Stochastic volatility for factor Heath-Jarrow-Morton framework, *Review of Derivatives Research* 28(3), article 12, [DOI 10.1007/s11147-025-09217-4](https://link.springer.com/article/10.1007/s11147-025-09217-4) | Published, exclusive licence to Springer | PDF and LaTeX in `papers/sv_for_factor_hjm_rdr_2025/paper/`; figure code in that directory | [Factor HJM rates](factor_hjm_stochastic_volatility.md), [USD swaptions and SOFR options](app_swaptions_and_sofr_options.md) |
| Lucic and Sepp (2024), Valuation and hedging of cryptocurrency inverse options, *Quantitative Finance* 24(7), 851-869, [DOI 10.1080/14697688.2024.2364804](https://doi.org/10.1080/14697688.2024.2364804) | Published | Code in `../papers/inverse_options_qf_2023/` | [Inverse options](inverse_options.md) |
| Lipton, Lucic and Sepp (2025), Unified approach for hedging impermanent loss of liquidity provision, *Digital Finance* 7(3), 429-477, [DOI 10.1007/s42521-025-00144-5](https://doi.org/10.1007/s42521-025-00144-5) | Published | Code in `papers/unified_approach_for_hedging_il_df_2025/` | [Impermanent loss hedging](app_impermanent_loss_hedging.md) |
| Liu, Packham and Sepp (2027), *Jump risk premia in the presence of clustered jumps*, forthcoming in *SIAM Journal on Financial Mathematics*. [2025 arXiv preprint](https://arxiv.org/abs/2510.21297) | Accepted for publication | [Author manuscript and replication scope](https://github.com/ArturSepp/StochVolModels/blob/main/papers/jump_risk_premia_clustered_jumps_sifin_2027/README.md) | [Clustered jumps](hawkes_jump_diffusion.md) |
| Sepp and Rakhmonov (2026), [*What Is a Robust Stochastic Volatility Model? Measure Changes, Martingality and a Common Pricing Method*](https://github.com/ArturSepp/StochVolModels/blob/main/papers/robust_volatility_models_2026/paper/robust_volatility_models.pdf) | Revised 22 December 2026. Submitted to *Frontiers of Mathematical Finance*. | [Manuscript and replication](https://github.com/ArturSepp/StochVolModels/tree/main/papers/robust_volatility_models_2026) | [Robust SV models](app_robust_volatility_models.md) |

Lipton and Sepp (2022), *Toward an efficient hybrid method for pricing barrier options on assets with stochastic volatility* ([*Wilmott* 2022(121), 70–84](https://doi.org/10.54946/wilm.11053)), combine conditional heat potentials and Monte Carlo. The tracked checkout carries the author manuscript, figure runner and generated-input comparisons. [arXiv 2202.07849](https://arxiv.org/abs/2202.07849) · [SSRN 4035813](https://ssrn.com/abstract=4035813)

The 2026 study uses `replication/stage_manuscript.py` to assemble its exhibits.
The [earlier SSRN version](https://ssrn.com/abstract=4647027) has separate
[original scripts and recorded parameters](https://github.com/ArturSepp/StochVolModels/tree/588193611f4fbf5595d60b198e34cb5c24826f8a/papers/volatility_models).
Run the earlier version's offline example with `python -m examples.docs.app_robust_volatility_models`.
Empirical comparisons require separately sourced volatility histories.

Articles cite the two published papers by section and by the equation numbers of their PDF; the
LaTeX sources number some equations differently, as each `paper/README.md` explains.
In the IJTAF journal PDF, (2.1)–(2.2) appear on page 5 and the affine-expansion systems
(4.17) and (4.25) on pages 29 and 32. In the RDR journal PDF, factor dynamics (9),
drift freezing (37), the first-order expansion (108) and the simulation scheme (124)
appear on pages 6, 12, 30 and 36, respectively.

## Rough-logSV authors' working draft

Sepp and Rakhmonov submitted *Rough log-normal stochastic volatility with quadratic drift:
second-moment stability and the martingale property under positive correlation*
to *Quantitative Finance* and arXiv on **24 November 2026**.

Working paper · [arXiv 2611.32791](https://arxiv.org/abs/2611.32791) · [DOI 10.48550/arXiv.2611.32791](https://doi.org/10.48550/arXiv.2611.32791).
The [paper folder](https://github.com/ArturSepp/StochVolModels/tree/main/papers/rough_volterra_lognormal_sv_model_2026)
links the reference figures and the [experimental rough-logSV guide](rough_logsv.md)
explains the computational methods.

The guide separates the draft's exact linear-drift moment equations, stability
criterion, nonlinear time-averaged bound and sufficient martingale condition from
the package's numerical algorithms. Strict positivity for singular kernels and the
general martingale converse remain open. The classical published IJTAF paper is a
separate reference; its equation numbers must not be used for the rough draft.

The [local figure runner](https://github.com/ArturSepp/StochVolModels/blob/main/papers/rough_volterra_lognormal_sv_model_2026/replication/README.md)
recomputes Figure 2 from the model parameters. Figure 1 replays four fixed-H fits
on 45 BTC and 39 ETH quotes using the authors’ quote panel and checkpoints.
Figure 3 renders the two Monte Carlo summaries included in the checkout.

## Published figures on this site

The [analytics gallery](analytics_gallery.md) lists every exhibit with its class and producer. For
the two published articles:

| Figure | On this site | Exhibit | Page |
|---|---|---|---|
| IJTAF Fig. 1 | Regenerated from `steady_state_pdf.py` | `steady_state_density.png` | [Steady state and moments](volatility_distribution_and_moments.md) |
| IJTAF Figs. 2 and 3 | Regenerated from `moments_vol_qvar.py` | `vol_moments_vs_mc.png`, `expected_qvar_vs_mc.png` | [Steady state and moments](volatility_distribution_and_moments.md) |
| IJTAF Figs. 4 and 5 | Regenerated from `ode_sol_in_time.py` | `first_order_odes.png`, `second_order_odes.png` | [Affine expansion](affine_expansion.md) |
| IJTAF Fig. 6 | Recomputed with the package, the figure code needing `qis` | `expansion_pdfs_vs_mc.png` | [Affine expansion](affine_expansion.md) |
| IJTAF Figs. 7 and 8 | Reproduced from the PDF under CC BY 4.0; the Deribit data are not distributable | `ijtaf_fig7_btc_calibrations.png`, `ijtaf_fig8_btc_fit.png` | [Bitcoin options](app_bitcoin_options.md) |
| IJTAF Fig. 9 | Not shown; an analogue on the bundled Bitcoin chain | `btc_case_measures.png` | [Bitcoin options](app_bitcoin_options.md) |
| IJTAF Fig. 10 | Recomputed with the package, the figure code needing `qis` | `qvar_option_smiles.png` | [QV options](quadratic_variance_options.md) |
| RDR Figs. 1 to 4 | Not shown: no figure code for Figs. 1 to 3; Fig. 4 needs online US Treasury data | | |
| RDR Figs. 5 to 9 | Regenerated from `calibration_fig_5_6_7.py` and `calibration_fig_8_9.py` with the modules' parameters, never cropped | `rdr_fig5_swaption_fit.png` to `rdr_fig9_sofr_mc.png` | [USD swaptions and SOFR options](app_swaptions_and_sofr_options.md) |

## Reproducibility record

Record the Git commit, package and dependency versions, script entry point, selected case, input
data provenance, local settings, output path, seed, path and step counts, and hardware. Keep
generated figures and private or local datasets outside Git, apart from the reviewed previews in
`docs/images/`. `src/stochvolmodels/settings.yaml.example` documents the shared path configuration;
copy it to the ignored `src/stochvolmodels/settings.yaml` and do not commit that machine-local file.

The repository CI performs import and characterized numerical smoke checks, not every long paper
calibration or figure. A full replication can take substantially longer and can depend on inputs
that are not distributable. Reproducing a plot is not evidence that a model is appropriate for a
new dataset; validate market conventions and residuals separately.

## Classification of the paper directories

| Directory | Classification | Inputs |
|---|---|---|
| `logsv_model_with_quadratic_drift_ijtaf_2023` | principal published-paper implementation with article source and PDF | generated model grids, bundled option chains, and documented local option data for the time-series calibrations |
| `sv_for_factor_hjm_rdr_2025` | published-paper implementation of an experimental package surface | hard-coded swaption and SOFR option data; online US Treasury data for Fig. 4 |
| `inverse_options_qf_2023`, `unified_approach_for_hedging_il_df_2025` | code of published papers | generated inputs |
| `robust_volatility_models_2026` | manuscript, exhibit staging, and empirical replication code | volatility-index histories and local option and market-data snapshots |
| `jump_risk_premia_clustered_jumps_sifin_2027` | Accepted manuscript, Hawkes option pricer and selected estimation and calibration workflows | historical BTC data and separate co-author code for empirical results |
| `barrier_options_sv_wilmott_2022` | Published conditional barrier pricing. Run `replication/article_figures.py` from its documented module path | generated model paths, author manuscript and archived figures |
| `forward_var` | Exploratory forward-variance calibration with `calibrate_forward_var.py` | recorded option chain |

No JOSS acceptance claim depends on licensed data or a full paper rerun. The offline quickstart,
synthetic option-chain examples, package tests, and built documentation are the reviewer gates.

## Known issues of the paper directories

The following notes distinguish corrected implementation defects from remaining limitations;
the pages that use the code describe their verification and workarounds.

- **`logsv_model_with_quadratic_drift_ijtaf_2023`.** `replication/figures/article_figures.py` draws Figs. 6 and 10 through `qis`.
  The stationary-moment scale in `replication/theory/steady_state_pdf.py` is corrected to
  $(q/b)^{r/2}$, including the inverse-gamma limit at zero quadratic mean reversion.
  The `--quick` verification entry point checks orders zero through four against independent
  density quadrature at non-unit scales and checks divergent inverse-gamma moments.
  The full verification also reports expansion prices, PDE refinement and Monte Carlo
  uncertainty for four vanilla cases. The [Fourier comparison](numerical_accuracy_and_performance.md#logsv-expansion-against-the-full-state-model)
  reproduces the report and compares the public pricer at the same inputs.
  This scale correction does not change the standardized skewness and kurtosis of Fig. 1.
  The docstring of `replication/calibration/calibrations.py`
  refers to figures and a table that the published article does not contain; the
  [skews case study](app_positive_and_negative_skews.md) uses its recorded parameters as a package
  illustration.
- **`sv_for_factor_hjm_rdr_2025`.** The recorded parameters differ from Tables 1 and 3 of the article, and
  some expiries and path counts differ from its text. The
  [case study](app_swaptions_and_sofr_options.md) sets both out.
- **Original SSRN scripts.** The [archived revision](https://github.com/ArturSepp/StochVolModels/tree/588193611f4fbf5595d60b198e34cb5c24826f8a/papers/volatility_models) uses `qis`. Its `autocorr_fit.py` calls
  `LogSVPricer.simulate_vol_paths` with a total step count, which the package reads as steps per
  year, so its simulated autocorrelation cannot be reproduced as written; two empirical plots use a
  pandas frequency that pandas 3 rejects.
- **`inverse_options_qf_2023`.** `compare_net_delta.py` imports `qis`, and its output could not be matched
  to a numbered figure of the article.
- **`unified_approach_for_hedging_il_df_2025`.** The corrected author manuscript and theoretical
  replication include independent payoff, quadrature and delta checks. See the paper README for
  their scope; these checks do not revalidate historical empirical results.
- **`jump_risk_premia_clustered_jumps_sifin_2027`.** Most scripts need Tardis or Deribit data and `qis`;
  `hawkes_estimator.py` uses `beta1_m` where the negative intensity needs `beta2_m`.

## See also

- [Analytics gallery](analytics_gallery.md)
- [Examples and recipes](examples.md)
- [Documentation standard](documentation_standard.md)
- [Testing and coverage](testing_and_coverage.md)
