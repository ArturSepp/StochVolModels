# What Is a Robust Stochastic Volatility Model?

*Authors: [Artur Sepp](https://github.com/ArturSepp) and Parviz Rakhmonov / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/ec1bd08e395a56a1ce14ca8a32ed9cd4dfb9ebe2)*

Research in [StochVolModels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

The [paper on arXiv](https://arxiv.org/abs/2612.36323) gives a criterion for when a stochastic volatility model retains its
form under changes of measure and derives the stock martingale condition for
quadratic-drift lognormal volatility. The empirical study compares volatility
indices across assets,
calibrates seven models including Heston and lognormal
stochastic volatility (LogSV), and examines how the choice of spot volatility
affects the inferred volatility risk premium.

Use the [current 38-surface replication](#reproduce-the-current-38-surface-panel) for the empirical comparison.
A separate [monthly study](#compare-historical-beta-and-implied-skew) matches historical betas to option skews.
For the earlier [SSRN version](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4647027),
see the [recorded-parameter case study](../../docs/app_robust_volatility_models.md)
and the [original scripts](https://github.com/ArturSepp/StochVolModels/tree/588193611f4fbf5595d60b198e34cb5c24826f8a/papers/volatility_models).

## Layout

| Directory | Contents |
|---|---|
| [paper](paper/) | Manuscript [PDF](paper/robust_volatility_models.pdf), [LaTeX source](paper/robust_volatility_models.tex), and figures |
| [replication](replication/) | Scripts for the empirical analysis, option calibration, and manuscript exhibits |

## Seven supported models

The [one-factor pricer](../../src/stochvolmodels/pricers/one_factor_sv.py)
supports European calls and puts under the money-market measure for all seven
specifications. Each model has Chebyshev pricing, bounded calibration and Monte
Carlo simulation. The links below explain the state, parameter units and domain
checks for each family.

| Model | Native parameters and state | Monte Carlo step for the state | Additional transform |
|---|---|---|---|
| [Heston](../../src/stochvolmodels/models/heston/README.md) | `HestonParams`, square-root variance diffusion with long-run variance `theta` | Quadratic exponential with martingale correction (QE-M) | `EXACT_TRANSFORM` |
| [Gaussian volatility](../../src/stochvolmodels/models/gaussian_vol/README.md) | `GaussianVolParams`, signed volatility with additive noise | Exact Ornstein–Uhlenbeck (OU) transition | — |
| [Exponential OU](../../src/stochvolmodels/models/exp_ou/README.md) | `ExpOUParams`, log volatility with long-run log level `m` | Exact OU transition for log volatility | — |
| [Linear LogSV](../../src/stochvolmodels/models/logsv/README.md) | `LogSvParams`, positive volatility with `kappa2=0.0` | Implicit drift in log volatility | `AFFINE_EXPANSION` |
| [Quadratic LogSV](../../src/stochvolmodels/models/logsv/README.md) | `LogSvParams`, reversion speed `kappa1 + kappa2*sigma` | Implicit drift in log volatility | `AFFINE_EXPANSION` |
| [GARCH diffusion](../../src/stochvolmodels/models/garch_diffusion/README.md) | `GarchDiffusionParams`, variance with proportional noise | Implicit drift in log variance | — |
| [3/2](../../src/stochvolmodels/models/three_halves/README.md) | `ThreeHalvesParams`, variance with drift `a*V - c*V**2` and a stationary shape floor of 2.01 in the paper | Positive implicit root for reciprocal volatility | — |

Use `supported_methods(params)` for the available transform methods. Monte Carlo
has a separate entry point, `model_mc_price_chain`. Exact OU steps still require
a time grid for the return. For LogSV use `H=0.5` and leave the volatility
backbone unset. The two LogSV rows share a class. Passing `kappa2=None` selects
a derived value, so use zero explicitly for linear drift.

To fit a surface, call `pricer.fit_chain(chain, params, spec=spec)` with an
`SVFitSpec` specifying the free coordinates and their bounds. The paper fixes
historical mean reversion where applicable and imposes additional restrictions,
including the Heston Feller condition. See the [calibration code](replication/one_factor_sv/)
for the data selection, weights and constraints.

### Price the same option under all seven models

Follow the [pricing and calibration tutorial](../../docs/one_factor_sv.md) or run
the [tested example](../../examples/docs/one_factor_sv.py) from a checkout after
[installing the core package](../../README.md#installation).

```console
python -m examples.docs.one_factor_sv
```

The example prices a three-month call with a unit forward and 20% starting
volatility, reports conditional Monte Carlo standard errors and checks time
refinement. It then recovers Heston and quadratic LogSV parameters from two
synthetic smiles per model. It needs no market files. The historical panel
below has separate data, parameters, grids and simulation budgets.

## Reproduce the current 38-surface panel

Use the [direct-c panel](replication/direct_c/panel.py) for the current
estimates, Chebyshev prices, Monte Carlo validation and exhibits. It combines
the 21-observation warm-up with the same 3/2 parameterisation for all nine SPX,
nine GLD, ten TLT and ten BTC surfaces. The dated comparison scripts below
retain their original input conventions. Keep their fit files separate.

For $dV=(aV-cV^2)dt+\nu V^{3/2}dZ$, the stationary inverse-gamma shape
is $\alpha=2+2c/\nu^2$. We impose $\alpha\geq 2.01$ in the physical fit,
the historical index map and the option calibration. This empirical margin
gives $c\geq0.005\nu^2$. The pricing coefficients also satisfy
$c\geq\rho\nu-\nu^2/2$ for stock martingality. The historical fit estimates
separate physical and index coefficients. Each option calibration fixes
the historical $a$ and estimates $\sigma_0,c_Q,\rho_Q,\nu_Q$.
The second entry of a saved 3/2 option vector is **c**. Passing that vector
to an older level-based decoder changes the model. Use the
[paper parameter adapter](replication/direct_c/panel.py) throughout.
The stationary root-mean-square volatility is $\sqrt{a/(c_Q+\nu_Q^2/2)}$.

### Free-speed counts of Section 7.3

Section 7.3 reports 34 surfaces with a speed at a limit, 24 with $\kappa_2$ at
its floor and 2 without an active limit. These counts are `free_speeds` in
`replication/final_revision_20261221/statistics.json`, written
by [revision.py](replication/final_revision_20261221/revision.py). The run
[american_exercise_20261221](replication/american_exercise_20261221/) gives 33,
23 and 3 in `results/speed_counts.json` and in `REPORT.md`. It tests a limit at
the relative tolerance of the optimiser, and the TLT fit of 30 June 2023 ends
at $\kappa_2=0.000109$ against the floor of 0.0001. `revision.py` counts a
speed within $10^{-4}$ of its floor as a fit at the floor.

### Inputs and commands

Run from the repository root with Python 3.12 and the research dependencies.
Set `$PythonExe` to the external interpreter. The replication needs the
separately supplied historical and option data, the dated calibration
archives and their manifests. In particular, retain the following paths
relative to `replication/`.

- `calibration_panel_20261217/` contains the frozen design, quote, screening
  and GLD files. The screen keeps absolute delta above 0.05 and assigns
  equal weight to each expiry, split by Black vega within the expiry.
- `warmup_21_20261221/` contains the histories, the 228 other main fits,
  the Heston and GARCH controls, and the signed input records for historical
  estimates and option fits. The historical sources include Bloomberg,
  Risk Lab and Deribit. The SPX sample uses the SPY realised variance proxy.
- `three_halves_margin_panel_20261221/` contains the 38 direct-c checkpoints,
  the two-start results, the comparisons and the input manifests. Its SPX
  records come from `spx_three_halves_margin_20261221/`. Retain the earlier
  reference files listed by these manifests. The scripts check the hashes
  before assembling the panel.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONIOENCODING = 'utf-8'
$m = 'papers.robust_volatility_models_2026.replication.direct_c'
& $PythonExe -B -m "$m.run" build
& $PythonExe -B -m "$m.run" verify
~~~

The [runner](replication/direct_c/run.py) builds the panel, runs or resumes
conditional Monte Carlo, repeats flagged comparisons on finer time steps
with two seeds, and regenerates the [exhibits](replication/direct_c/exhibits.py).
The `verify` command checks the archived inputs, stored parameter vectors,
simulation records, rankings and generated files. Outputs stay under
`replication/direct_c/results/`, including `fits.json`, `historical.csv`,
`parameters.csv`, `tables/`, `figures/` and `monte_carlo/`.
The manuscript is managed separately.

For fresh 3/2 optimisations use the [two-start estimator](replication/direct_c/optimise.py).
It saves new results in a separate time-stamped directory under
`replication/direct_c/refits/` and compares them with the recorded estimates.
Omit `--markets` to run all 38 option calibrations. Each selection uses the
same data cutoffs, calendar, margin and four fitted option coordinates.

~~~powershell
& $PythonExe -B -m "$m.optimise" history
& $PythonExe -B -m "$m.optimise" both --markets "SPXW" "GLD 2024-03-28" "TLT+" "BTC Mar"
~~~

## Compare historical beta and implied skew

The [table generator](replication/skew_panel_20261220/cboe_panel.py) builds
`tab:cboe-panel` for 12 Cboe indices, two Deribit volatility indices (DVOL)
and five additional stocks. Each asset uses its own month-ends with a
span-65 historical level beta and four eligible option skews. The stock
rows are descriptive. They require no model calibrations.

| Column | Condition on the same month-end |
|---|---|
| Beta > 0 | The trailing slope of the change in volatility on the asset log return is positive. |
| Skew + | Call implied volatility exceeds put implied volatility at all four expiries. |
| Both | Both conditions hold. |
| Strict | Both conditions hold and the lower end of the pointwise 95% Newey–West band for beta exceeds zero. |

For example, GLD has 129 eligible months, 86 positive betas and 88 positive
four-expiry skews. The signs coincide in 72 months (55.8%). Of these, 55
pass the stricter test (42.6% of 129). The stored classification
`class=positive` refers to **Strict**. The generator recomputes each column
from the numerical values.

### Run from monthly observations

From the repository root in PowerShell, set `$PythonExe` to your external
Python 3.12 interpreter. This route needs only NumPy, pandas and two local
CSVs under `replication/skew_panel_20261220/results/`. The market inputs
and generated results are excluded from Git.

| File | Required observations |
|---|---|
| `monthly_panel.csv` | Direct Cboe and DVOL pairs with `index`, `reference`, `proxy`, `slope_label` and the DVOL quote `timestamp`. |
| `atm30/monthly_detail.csv` | AMD, META, MSFT, NVDA and TSLA with a 30-day at-the-money (ATM) implied volatility series. |

Both files use `date`, `symbol` (the option root), `beta`, its bounds
`low` and `high`, and `skew1_pp` through `skew4_pp` in volatility points.
Leave unavailable values empty. Dates use `YYYY-MM-DD`. Each direct root
has at most one observation per month. The US sample runs from January
2016 through 28 October 2026, subject to availability.

```powershell
$panel = 'papers.robust_volatility_models_2026.replication.skew_panel_20261220.cboe_panel'
& $PythonExe -B -m $panel
if ($LASTEXITCODE) { throw 'Monthly panel replication failed' }
```

The default output directory is `replication/skew_panel_20261220/results/cboe_panel/`.
It contains `observations.csv` with the eligible dates and sign indicators,
`cboe_panel.csv` with dates, counts and percentages, and `cboe_panel.tex` with
the complete table. Expect **19 assets and 1,653 asset-months**.
The [current manuscript](paper/robust_volatility_models.tex) omits this table.
Use `--check` only with a revision that includes `tab:cboe-panel`. It compares
the full table and notes and fails if they are absent or differ.
Use `--input-dir` for another monthly
CSV directory and `--output-dir` to keep a separate run.

### Rebuild from daily histories and option chains

The [offline reconstruction](replication/skew_panel_20261220/rebuild.py)
recomputes both monthly files. It needs the research installation of
StochVolModels and PyArrow. Supply the following files relative to
`papers/robust_volatility_models_2026/replication/`.

| Directory | Frozen inputs |
|---|---|
| `empirical_bloomberg_20261029/inputs/` | `bloomberg_volatility.csv` in index points and `bloomberg_reference_split_adjusted.csv` in price levels, including the history before 2016 for the trailing regressions |
| `dvol_diagnostics_20261030/inputs/` | `btc_aligned_daily.csv` and `eth_aligned_daily.csv` with candle date, next midnight UTC close timestamp, DVOL points and USD index close |
| `skew_panel_20261220/inputs/` | Normalised ThetaData month-end files `EFA.parquet`, `RUTW.parquet`, `NDXP.parquet` and `DJX.parquet` from January 2020 onwards |

Set `ANALYTICS_RESOURCES` to the directory containing `options_data/`.
Supply these [Option Chain Analytics](https://github.com/ArturSepp/OptionChainAnalytics)
archives under `options_data/`. For monthly partitions, supply each
`YYYY-MM.parquet` from 2016-01 through 2026-10.

| Path | Contents |
|---|---|
| `cache/thetadata_eod_20261211/thetadata_options/gld/options/` | Monthly GLD partitions |
| `cache/thetadata_eod_20261211/thetadata_options_backtest/<name>/options/` | Monthly partitions for `spxw_400d_bbg` and `<root>_400d` with lowercase roots uso, eem, ewz, tlt, aapl, amzn, amd, meta, msft, nvda and tsla |
| `thetadata_archive_20261211/underlying/<SYMBOL>.parquet` | As-traded daily `date` and `price` for the five Panel C stocks. The code handles NVDA and TSLA splits. |
| `tardis/btc_options_oca.parquet` and `tardis/eth_options_oca.parquet` | Deribit options at 08:00 UTC. Each quote uses the daily DVOL candle labelled one day earlier. |

```powershell
$env:ANALYTICS_RESOURCES = 'C:\path\to\analytics_resources'
$env:PYTHONPATH = (Resolve-Path src).Path
$panel = 'papers.robust_volatility_models_2026.replication.skew_panel_20261220.cboe_panel'
& $PythonExe -B -m $panel --from-chains
if ($LASTEXITCODE) { throw 'Monthly panel reconstruction failed' }
```

The rebuild saves the two monthly files in `snapshots/` under the output
directory. Pass that folder to `--input-dir` for a fast replay. The
[quote screen](replication/skew_panel_20261220/scan.py) selects distinct
expiries nearest 12, 30, 60 and 90 days and the listed call and put nearest
0.25 in absolute forward delta at each expiry. The [ATM calculation](replication/skew_panel_20261220/atm30.py)
interpolates implied volatility in log-forward moneyness and total variance
in time. AAPL and AMZN use their Cboe series only. The table excludes exchange-traded fund
proxies for index options and uses no common-date restriction.

## Reproduce the Risk Lab SPX update

This section reproduces a dated comparison. For the current paper use the [direct-c workflow](#reproduce-the-current-38-surface-panel).

The [updated smile figure](paper/figures/fmf_exhibits_20261217/example_smiles.png)
shows the matched Heston fits with and without the Feller constraint in the
SPXW panels. The checked-in PDF and LaTeX text predate this SPX update.

The [historical estimator](replication/spx_risklab_history_20261219/history.py)
replaces the Oxford-Man realised variance series with a proxy from SPY trades.
It retains SPX returns, VIX and the original SPX option quotes. The sixth data
column of the Risk Lab file is annualised five-minute trade volatility. Values
at or below `1e-6` are missing. Squaring the rest and dividing by 252 gives
daily variance. Each historical fit ends at the preceding close.

The [calibration](replication/spx_risklab_calibration_20261219/calibrate.py)
fixes the updated historical mean reversion on eight quarter ends from June
2022 to March 2024 and the 15 July 2026 SPXW example. All seven models use
the same contracts with absolute forward delta above 0.05, equal expiry
weights and Black vega weights within each expiry. The
[July control](replication/spx_risklab_calibration_20261219/control.py)
refits the five previously reused vectors under the original history to
separate the effect of the starting values from the historical change.

### Inputs for the SPX update

Supply these files separately under `papers/robust_volatility_models_2026/replication/`.
Use the original bytes, including line endings. The scripts check the frozen
panel and its inputs before fitting. A newer download of the
[Chicago Booth Risk Lab SPY series](https://dachxiu.chicagobooth.edu/data.php?ticker=84398)
may differ from the snapshot used here.

| Directory | Required files |
|---|---|
| `spx_risklab_history_20261219/` | `inputs/spy_risklab.txt` (PERMNO 84398, 7,711 observations through 9 October 2026, SHA-256 prefix `01a599e7a9d8e231`) |
| `empirical_bloomberg_20261029/` | `bloomberg_request.json`, `inputs/bloomberg_reference_split_adjusted.csv`, `inputs/bloomberg_volatility.csv` |
| `spx_physical_pricing_20261124/` | `inputs/rv5.rda`, `physical.json`, `filtered_pricing.json` |
| `cross_asset_physical_pricing_20261124/quarterly_panel/` | `dates.json`, `date_results.csv` and `spx/<date>/history.json` for each of the eight SPX dates |
| `calibration_delta_20261217/` | `fits.json` (SHA-256 prefix `ede0420318fb651c`) |
| `calibration_panel_20261217/` | `fits.json` (SHA-256 prefix `8e20c946bc00217e`), `design.json`, `quotes.csv`, `replay.csv`, `ranks.csv`, `screen.csv`, `gld_dependence.csv` |
| `calibration_grid_report_20261219/` | `fits.json`, `archived_references.json`, `exhibit_values.json`, `monte_carlo/quotes.csv`, `monte_carlo/section_7_5.json` |

### Run the SPX update

From the repository root in PowerShell, set `$PythonExe` to a Python 3.12
executable with the package, its `research` extra and `pyarrow` installed.
Use a fresh checkout for a new run. The first command in the study refits
28 March 2024 with the original inputs and stops if the parameter differences
exceed `1e-6` (relative for nonzero values and absolute for zeros).

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$base = 'papers.robust_volatility_models_2026.replication'
$historyModule = "$base.spx_risklab_history_20261219.history"
$calibration = "$base.spx_risklab_calibration_20261219"
$exhibits = "$base.spx_risklab_exhibits_20261219"

function Invoke-RiskLabModule {
    & $PythonExe -B -m @args
    if ($LASTEXITCODE -ne 0) { throw "Risk Lab step failed ($args)" }
}
Invoke-RiskLabModule $historyModule reproduce
Invoke-RiskLabModule $historyModule fit
Invoke-RiskLabModule $historyModule record
Invoke-RiskLabModule "$calibration.calibrate" --workers 10
Invoke-RiskLabModule "$calibration.control"
Invoke-RiskLabModule "$calibration.compare"
Invoke-RiskLabModule "$exhibits.revalue" HESTON
Invoke-RiskLabModule "$exhibits.revalue" MONTE_CARLO --workers 7
Invoke-RiskLabModule "$exhibits.exhibits"
```

Reduce the worker counts as needed. To resume an interrupted calibration,
repeat the `calibrate` command with the same checkout, environment and history
files. Regenerating the run record changes the checkpoint fingerprint.

- [Compare fits](replication/spx_risklab_calibration_20261219/compare.py)
  checks the 63 SPX fits on the finer verification grid and writes
  `comparison.csv`, `model_summary.csv` and `july_start_control.csv`.
- [Revalue](replication/spx_risklab_exhibits_20261219/revalue.py)
  measures the Feller cost on the calibration grid as constrained minus
  unrestricted SPXW Heston IV RMSE in volatility points. Only the inequality
  changes. The unrestricted fit stays outside the rankings.
- [Build exhibits](replication/spx_risklab_exhibits_20261219/exhibits.py)
  combines the new SPX prices and Monte Carlo checks with the other 29
  surfaces. Look under `spx_risklab_exhibits_20261219/` for
  `heston_feller_cost.csv`, `tables/` and `figures/example_smiles.png`.
  The commands leave the manuscript files unchanged.

## Compare Monte Carlo and Chebyshev on the 38-surface panel

This section reproduces a dated comparison. For the current paper use the [direct-c workflow](#reproduce-the-current-38-surface-panel).

The [pricing comparison](replication/calibration_panel_20261217/monte_carlo.py)
holds the 266 main fits fixed. These cover Heston with the Feller constraint,
signed Gaussian volatility, exponential OU, linear and quadratic LogSV, GARCH
diffusion and 3/2. The 38 SPX, GLD, TLT and BTC surfaces include the six
individual examples. The 2,665 eligible quotes give 18,655 paired prices.

Use a source checkout with the [one-factor Monte Carlo API](../../src/stochvolmodels/pricers/one_factor_sv.py)
and Python 3.12 with the research dependencies installed. From the repository
root in PowerShell, set `$PythonExe` to the external Python executable. Supply
the panel's `fits.json` and `quotes.csv` separately in `$panel`, or point
`--inputs` to their directory. The recorded SHA-256 prefixes are
`8e20c946bc00217e` and `1d136f58a0f13327`, respectively. The runner checks
the quote file against the digest in the fit archive.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$panel = 'papers/robust_volatility_models_2026/replication/calibration_panel_20261217'
$mc = 'papers.robust_volatility_models_2026.replication.calibration_panel_20261217.monte_carlo'
& $PythonExe -B -m $mc --inputs $panel --workers 12
```

Reduce the worker count to suit the machine. For a single surface append
`--markets 'TLT+'`. For the six examples use
`--markets SPXW GLD TLT 'TLT+' 'BTC Mar' 'BTC Nov'`. To check sensitivity
to the time step, repeat with `--refinement 4`. Use `--archived-cheb` to reuse
saved Chebyshev premiums after verifying their Black implied volatilities (IVs).

By default `OneFactorSVPricer.price_chain` replays each final verification grid
with order 56 and checks the archived premiums and IVs. On the same chain,
`model_mc_price_chain` uses conditional Monte Carlo (MC) with the capped payoff,
65,536 paths in antithetic pairs, seed 20261218 and 360 base steps per year.
Refinement level 3 divides each base step into eight. Each expiry receives
one quarter of the weight, split by market Black vega among contracts with
absolute forward delta above 0.05.

Each run prints a fresh directory under `$panel/mc_comparison`. Use `--output`
to set a different parent. Only runs with `complete.json` have finished.

| File | Interpretation |
|---|---|
| `run.json` | Input hashes, software versions, simulation settings and cases |
| `quotes.csv` | Discounted premiums divided by the contract forward, MC standard error, paired IVs and weights |
| `surfaces.csv` | Pricing differences, time steps, schemes, timings and market-fit errors by surface and model |
| `models.csv` | Equal-surface summary for each model |

Errors are MC minus Chebyshev. One price basis point is 0.0001 of the forward.
The columns `price_rmse_bp` and `rms_se_bp` compare root mean squared price
differences with root mean squared MC standard errors. The latter use independent
pair averages and exclude time discretisation error. Contracts share paths, so
`outside_3se` counts individual differences above three standard errors without
assuming independent tests. The column `iv_rmse_pp` compares Black IVs in
volatility points, pooling squared differences across surfaces. The two
`*_fit_pp` columns instead average the per-surface IV root mean squared errors
against market midpoints. No parameters are refitted.

## Reproduce the seven-model Chebyshev study

This section reproduces a dated comparison. For the current paper use the [direct-c workflow](#reproduce-the-current-38-surface-panel).

The [one-factor runner](replication/one_factor_sv/) prices seven specifications
on SPXW, GLD, TLT, TLT+ and two BTC snapshots. It keeps the four maturities on
each surface equally weighted. Within each maturity, it weights contracts by
Black vega after filtering on absolute market forward delta strictly above
0.05. The main objective is squared IV error. Historical mean reversion stays
fixed. The extra March BTC Heston calibration is a sensitivity only.

### Offline inputs

Use Python 3.12 with the package and its research dependencies installed.
Run the commands below from the repository root in PowerShell. Set
`$PythonExe` to that environment's Python executable and `$offline` to a
directory containing the following original files. The checkout and the
package distributions exclude market data and calibration results.

| File relative to `$offline` | Use |
|---|---|
| `calibration_finite_variance_moment_20261216/quotes.csv` | Four US quote sets |
| `calibration_btc_positive_20261216/results.json` | November BTC |
| `calibration_btc_positive_20261216/2024-03-04/results.json` | March BTC |
| `calibration_vega_20261216/fits.json` | Study design and warm starts, SHA-256 prefix `42319ee15c2c57ad` |
| `calibration_delta_20261217/fits.json` | Five-delta fixed vectors and benchmark IVs, prefix `ede0420318fb651c` |

The one-time preparation checks all five SHA-256 digests. Use `--archive` with
the full path to the last file if it is stored separately. Preparation creates
a new `one_factor_sv/local/inputs/` directory with `quotes.csv`, `design.json`,
`warm.json`, `archive.json` and `inputs.json`. Reuse this directory on later
runs, or supply a new `--target` to preparation and the matching `--inputs`
to the runner and validator.

```powershell
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$p = 'papers.robust_volatility_models_2026.replication.one_factor_sv'
$run = "$p.run"
$rep = 'papers/robust_volatility_models_2026/replication'
$offline = $rep  # Change this if using an external data directory
$runs = "$rep/one_factor_sv/local/runs"
& $PythonExe -B -m "$p.prepare" --source $offline
```

### Fixed vectors, refits and rankings

```powershell
& $PythonExe -B -m $run --stage replay --workers 8
& $PythonExe -B -m $run --stage fit --workers 8
& $PythonExe -B -m $run --stage report
```

Each command prints a fresh UTC-stamped directory under `$runs`. Replay
reprices fixed parameters on three grids. Fit starts from the earlier vega
study, with a 100-evaluation budget and the archived relative difference step.
Both write per-case JSON, `fits.json` and a final `complete.json`. Fit records
parameters, active bounds, invalid trials, retries, grids and timings in
seconds. Worker warm-up and input preparation are outside the optimisation
timer. Wall time includes process startup and file output.

Report takes the latest completed replay and fit by default. Use
`--replay-dir` and `--fit-dir` to pin particular runs. Outputs include
`selection.csv`, `quotes.csv`, `quote_changes.csv`, `changes.csv`,
`convergence.csv`, `surface_metrics.csv`, `model_rankings.csv`, the matching
`fixed_` score tables and six smile plots. Compare unrounded scores before
rounding the six equal-surface means. At a zero leverage boundary the archived
finite-difference step can affect the optimum. Keep fixed-vector scores and
optimiser outcomes distinct.

For deterministic starts from observed ATM levels and historical loadings, use
`--stage fit --start market --inputs <directory> --output <separate-root>`.
Only `quotes.csv` and `design.json` in the prepared schema are needed for
this fit. A fresh calibration through `OneFactorSVPricer.fit_chain` takes a
chain, parameters and a fit specification directly.

### Independent checks and supplementary experiments

Run these checks in a source checkout. The validator uses analytical
transforms for Heston, signed Gaussian and 3/2, and extrapolates two
finite-difference meshes for the other four specifications. Its sibling
`*-validation-replay` directory includes `frequencies.csv` (318 nodes) and
`summary.csv` for the legacy expansion comparison. Each validation directory
contains `references.json` and the digest of the result it checked.

```powershell
function Get-CompletedStudyRun([string]$stage) {
    $dir = Get-ChildItem -LiteralPath $runs -Directory -Filter "*Z-$stage" |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'complete.json') } |
        Sort-Object Name | Select-Object -Last 1
    if (!$dir) { throw "No completed $stage run" }
    $dir.FullName
}
$fixed = Get-CompletedStudyRun replay
$fitted = Get-CompletedStudyRun fit
& $PythonExe -B -m "$p.validation" $fixed
& $PythonExe -B -m "$p.validation" $fitted
foreach ($stage in 'relative','bounds','loadings') {
    & $PythonExe -B -m $run --stage $stage --fit-dir $fixed
    & $PythonExe -B -m "$p.validation" (Get-CompletedStudyRun $stage)
}
& $PythonExe -B -m $run --stage sensitivity
& $PythonExe -B -m "$p.validation" (Get-CompletedStudyRun sensitivity)
```

These separate runs refit with relative IV loss, relax one active box bound
at a time, profile quadratic LogSV loadings and check the original March BTC
Heston cap. Each study writes its own fits. The first three also write changes
from the starting scores. The constraints on moments and martingality remain
in force.

### Original four-surface comparison

For the separate equal-strike manuscript exhibits, supply these files under
`$offline`. Replace `<stem>` with each of `spxw`, `gld`, `tlt` and `tlt_positive`.

- `calibration_seven_chebyshev_20261216/quotes.csv`, `<stem>_heston.json` and `<stem>_quadratic.json` in the same directory.
- `calibration_chebyshev_fixed_kappa_20261216/quote_results.csv`, `<stem>_heston.json` and `<stem>_chebyshev.json` in the same directory.
- `spx_physical_pricing_20261124/quote_fits.csv` for the single-premium SPXW curve.

```powershell
& $PythonExe -B -m "$p.exhibits" --source $offline
$uniform = (Get-ChildItem -LiteralPath $runs -Directory -Filter '*Z-uniform' |
    Sort-Object Name | Select-Object -Last 1).FullName
& $PythonExe -B -m "$p.check_uniform" --source $offline --exhibits $uniform
```

The first command reconstructs three tables and the SPXW plot using saved
fits for 393 quotes. The second verifies the numerical results and writes
`numerical_checks.csv` once. These quotes and weights stay separate from the
420-quote five-delta comparison.

### Historical December scripts

For the original dated Chebyshev scripts, use a separate source checkout at
commit `aa70e9ee4aed4a572ab041a4e18ba52a1447d519` with its own `src` on
`PYTHONPATH`. These scripts depend on the prototype API and check old source
and data hashes. Place the US and BTC inputs and the vega starts above in
their original directories under `$rep` in that checkout. Also supply
`calibration_finite_variance_moment_20261216/comparison.csv` and its 28
`<stem>_<model>.json` files for the four stems above and `heston`,
`gaussian`, `quadratic`, `expou`, `threehalves`, `linear` and `garch`.

```powershell
$dated = 'papers.robust_volatility_models_2026.replication.calibration_delta_20261217'
& $PythonExe -B -m "$dated.study" --workers 8
& $PythonExe -B -m "$dated.report"
```

The historical study writes into its own dated folder and skips validated
results. Use a disposable output copy for a fresh run. To regenerate only
the historical report, supply the original five-delta `fits.json` there and
run just the report command. Keep the original offline files unchanged.

## Affine risk kernel for quadratic LogSV

The separate research note compares proportional and affine risk kernels,
examines the effect of the stationary moment restrictions and studies 27
earnings announcements for AMD and TSLA. Its table and figure numbers are
independent of the manuscript.

For checkouts with the note supplement, `notes/replication/README.md` maps
all 39 tables and 10 figures to their inputs, commands and validation checks.
From the repository root with the project Python environment, the following
commands rebuild the self-contained note, rerun the earnings study from the
local option and historical archives, and check its results.

```powershell
$py = 'C:\Python\StochVolModels312\Scripts\python.exe'
$env:PYTHONPATH = "$(Get-Location);$(Resolve-Path src)"
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'
$env:SVM_AFFINE_OUTPUT = Join-Path $env:LOCALAPPDATA 'StochVolModels\affine-kernel'
$m = 'papers.robust_volatility_models_2026.notes.replication'
& $py -m "$m.exhibits" --build
& $py -m "$m.earnings" --workers 4
& $py -m "$m.exhibits" --compare
```

The first command needs no market data. The earnings run uses the archived
OCA chains, 30-day ATM volatility series and five-minute realised variance
described in the supplement guide. It checks 1,849 quotes on 27 dates and
compares the Gaussian and fitted mixture prices with an independent PDE.

## Build the manuscript

From the StochVolModels repository root, run the following with a LaTeX
distribution that provides `pdflatex`. The Monte Carlo comparison
table is embedded in the TeX source. The manuscript builds from the checkout without
the local data or simulation results.

```powershell
Push-Location papers/robust_volatility_models_2026/paper
try {
    1..3 | ForEach-Object {
        pdflatex -interaction=nonstopmode -halt-on-error robust_volatility_models.tex
        if ($LASTEXITCODE -ne 0) { throw "LaTeX pass $_ failed" }
    }
} finally {
    Pop-Location
}
```

## Regenerate the exhibits from saved results

This section reproduces a dated comparison. For the current paper use the [direct-c workflow](#reproduce-the-current-38-surface-panel).

Use the [monthly sign workflow](#compare-historical-beta-and-implied-skew)
for the standalone comparison and the [Risk Lab workflow](#reproduce-the-risk-lab-spx-update)
for the updated SPX smile figure. The following saved-result scripts reproduce
the earlier exhibits. The daily index report in `make_empirical_section.py` uses
a different sample and cannot regenerate the monthly table.

The checkout provides the scripts and the material needed to compile the
manuscript. Exhibit regeneration also needs the saved fit results and market-data
snapshots listed below. Preserve the original filenames and bytes where the
scripts verify input hashes.

### Data supplied separately

Place these files under `papers/robust_volatility_models_2026/replication/`.
In the table, braces indicate lists of filenames or filename components.

| Directory | Required files |
|---|---|
| `empirical_bloomberg_20261029/` | `panel_results.json`, `bloomberg_request.json`, `inputs/bloomberg_volatility.csv`, `inputs/bloomberg_reference_cash_adjusted.csv`, and `tables/{VIX,OVX,MOVE}_beta_span{65,260}.csv` |
| `empirical_bloomberg_20261030/` | `descriptive_results.json` |
| `dvol_diagnostics_20261030/` | `descriptive_results.json` and `tables/{btc,eth}_beta_{65,260}.csv` |
| `vix_fit_20261123/` | `synthetic_results.json` |
| `calibration_fits_20261029/` | `{spxw,gld,tlt}_20260715_selected_quotes.csv` |
| `calibration_pde_20261029/` | `{comparison_table,maturity_comparison,numerical_checks}.csv`, `{spxw,gld,tlt}_pde_{fit,checks}.json`, and `{spxw,gld,tlt}_quote_results.csv` |
| `calibration_positive_skew_20261031/` | `{comparison_table,maturity_comparison,numerical_checks,selected_surface_summary}.csv`, `scan_summary.json`, `tlt_20240802_selected_quotes.csv`, `tlt_pde_{fit,checks}.json`, and `tlt_quote_results.csv` |
| `spx_physical_pricing_20261124/` | `{physical,pricing,filtered_pricing,free_drift}.json` and `quote_fits.csv` |
| `cross_asset_physical_pricing_20261124/` | `history_checks.json` and `{gld,tlt,tlt_positive,uso,btc,eth}_{physical,filtered,inverted,spot,drift,unrestricted}.json`. Under `inputs/`, supply `{gld,tlt,uso}_risklab.txt`, `{btc,eth}_history.{csv,json}`, and `{uso,btc,eth}_quotes.{csv,json}`. |
| `cross_asset_physical_pricing_20261124/quarterly_panel/` | `dates.json`, each asset's `results.csv` and `checks.json`, and the files for each accepted asset and date in `dates.json`. In every `<asset>/<date>/` directory, supply `quotes.csv`, `source.json`, `history.json`, and `<asset>_{filtered,inverted,spot,drift,unrestricted}.json`. This covers 47 surfaces across SPXW, GLD, TLT, USO, BTC, and ETH. |

Point `ANALYTICS_RESOURCES` at the market-data root. The cross-asset exhibit
checks selected GLD and TLT quotes against the three original
Option Chain Analytics (OCA) partitions. The quarterly exhibit checks BTC and
ETH spot prices against the hourly Tardis index series. Supply these five files
under that root with the original directory structure.

```text
options_data/thetadata_options/gld/options/2026-07.parquet
options_data/thetadata_options/tlt/options/2026-07.parquet
options_data/thetadata_options/tlt/options/2024-08.parquet
tardis/BTC_perp_freq_H.feather
tardis/ETH_perp_freq_H.feather
```

### Commands

Use Python 3.12 in your external project environment. From the repository root,
install the research dependencies and the Parquet and Feather reader.

```powershell
python -m pip install -e ".[research]" pyarrow
```

Run the exhibits in this order. Replace `C:\path\to\analytics_resources` with
the root holding the five market-data files above.

```powershell
$ErrorActionPreference = 'Stop'
$env:ANALYTICS_RESOURCES = 'C:\path\to\analytics_resources'
$env:PYTHONPATH = (Resolve-Path src).Path
$rep = 'papers/robust_volatility_models_2026/replication'
$cross = 'papers.robust_volatility_models_2026.replication.cross_asset_physical_pricing_20261124'

python -B "$rep/empirical_bloomberg_20261030/make_empirical_section.py"
python -B "$rep/empirical_bloomberg_20261030/make_beta_panel.py"
python -B "$rep/calibration_section_20261030/make_calibration_section.py"
python -B -m "$cross.exhibits"
python -B "$rep/physical_pricing_section_20261127/make_section.py"
python -B -m "$cross.panel_exhibit"
```

For these earlier exhibits, `stage_manuscript.py --check` verifies marked
blocks and figures and `--sync` writes those components.

## Check the option fits from frozen quotes

This section reproduces a dated comparison. For the current paper use the [direct-c workflow](#reproduce-the-current-38-surface-panel).

Run from the repository root using `$rep` and the Python environment above.
The four Heston fits use the selected quote CSVs from the table. The commands
write Heston fit JSONs into the corresponding replication folders.

```powershell
python -B "$rep/calibration_fits_20261029/run_calibrations.py" --model Heston
python -B "$rep/calibration_positive_skew_20261031/run_calibrations.py" --ticker TLT --date 2024-08-02 --model Heston
```

The independent forward-density replay reprices SPXW, GLD, TLT, and TLT+
at the reported LogSV parameters. In addition to the quote CSVs and
`*_pde_fit.json` files above, supply
`calibration_pde_20261029/{spxw,gld,tlt}_pde_mc.json` and
`calibration_pde_20261029/runtime_provenance.json`, plus
`calibration_positive_skew_20261031/tlt_pde_mc.json` and
`calibration_positive_skew_20261031/BUNDLE_MANIFEST.json`.

```powershell
python -B -m papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification.review_density --review "$rep" --case all --output review_density.json
```

## Rerun analyses from market snapshots

The exhibit commands reuse saved results. To refit the models, supply the
dated volatility histories, realised-variance series, and selected option
quotes used by the analysis scripts. The calibration runners also use saved
starting fits, and the validation steps use saved fit and Monte Carlo
records. The SPXW and cross-asset guides give the market sources, file
locations, and commands for the physical and pricing fits. [Index panel
runner](replication/empirical_bloomberg_20261029/run_expanded_panel.py) ·
[SPXW workflow](replication/spx_physical_pricing_20261124/README.md) ·
[Cross-asset and quarterly workflow](replication/cross_asset_physical_pricing_20261124/README.md) ·
[PDE calibration runner](replication/calibration_pde_20261029/run_pde.py) ·
[Positive-skew TLT runner](replication/calibration_positive_skew_20261031/run_pde.py)
