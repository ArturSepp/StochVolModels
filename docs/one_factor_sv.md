---
myst:
  html_meta:
    description: >-
      Price the same European option under seven stochastic volatility models, compare
      Chebyshev and conditional Monte Carlo premiums, then recover Heston and LogSV
      parameters from two synthetic smiles and verify the fitted prices.
---

# One-factor stochastic volatility pricing and calibration

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

The **provisional** `OneFactorSVPricer` lets you change the volatility dynamics while
keeping the contracts, pricer and error measures fixed. This example prices one call
under seven specifications, recovers two parameters each for Heston and quadratic
log-normal stochastic volatility (LogSV), and shows how a contributor can trace the
signed Gaussian model from its dynamics to a price.

## Overview

Start with the [executable example](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/one_factor_sv.py).
From a checkout with the core package installed, run all four cases offline.

```console
python -m examples.docs.one_factor_sv
```

Read the premium table across a row. Chebyshev collocation and Monte Carlo (MC) price
the same model independently. Then inspect the change when the MC step is halved.
The two fitting cases ask a different question. If we know which model generated the
quotes, can we recover its starting variance or volatility and its leverage parameter?
The last case checks what changes when volatility crosses zero.

## Inputs, notation, and assumptions

Time is in years. For each maturity $T$, supply the forward $F$, discount factor $D$,
strike $K$ and option type `C` or `P`. The money-market measure and deterministic carry
give the terminal price $F e^X$, where $X$ is the log forward return. Volatilities are
annualised decimals and variance inputs are their squares. All seven cases start at
20% volatility. Their stationary distributions and noise scales differ.

```python
chain = OptionChain.get_uniform_chain(
    ttms=np.array([0.25]), ids=np.array(["3m"]), forwards=np.array([1.0]),
    strikes=np.array([0.95, 1.00, 1.05]),
)
```

Here $D=1$. The middle strike is a call. The calibration below also exercises
non-unit discounts and two distinct forwards.

| Model | Native state and drift target | Monte Carlo state step | Other transform |
|---|---|---|---|
| Heston | Variance reverting to `theta` | Quadratic exponential with martingale correction | Exact |
| Gaussian | Signed loading reverting to `theta` | Exact Ornstein–Uhlenbeck (OU) | None |
| Exponential OU | Log volatility reverting to `m` | Exact OU in logs | None |
| Linear LogSV | Volatility reverting to `theta` at `kappa1` | Implicit drift in log volatility | Affine and path-centred expansions |
| Quadratic LogSV | Speed `kappa1 + kappa2 * sigma` towards `theta` | Implicit drift in log volatility | Affine and path-centred expansions |
| GARCH diffusion | Variance reverting to `theta` with proportional noise | Implicit drift in log variance | None |
| 3/2 | Variance with drift $aV-cV^2$ | Positive implicit root for reciprocal volatility | None |

For 3/2 the positive drift root $a/c$ need not equal the stationary mean.
For LogSV the loading on the return driver is `beta` and the independent loading is
`volvol`, giving total volatility of log volatility $\sqrt{\beta^2+\mathrm{volvol}^2}$.
Set `kappa2=0.0` explicitly for linear drift. `None` derives a value.
The one-factor LogSV implementation requires `H=0.5` and no volatility backbone.

## Methodology

### Use one payoff and two independent valuation methods

Define $U=D \mathbb{E}[\min(F e^X,K)]$. Under the martingale condition the call
costs $DF-U$ and the put costs $DK-U$. Sepp and Rakhmonov (2023, Proposition 5.1,
Eq. (5.4)) give the [capped-payoff inversion](european_option_pricing.md#the-capped-payoff-by-fourier-inversion).
For frequency $\phi=-1/2+iu$ the package computes $g(T,y)=\mathbb E_y[e^{-\phi X}]$.
Write $b$, $a$, $c$ and $v$ for factor drift, factor variance rate, covariance rate
with log returns and return variance rate in coordinate $y$. Applying the diffusion
generator to $e^{-\phi X}g$ gives

$$
\partial_T g = (b-\phi c)\partial_y g +
\frac{a}{2}\partial_{yy}g + \frac{\phi(\phi+1)}{2}v g,
\qquad g(0,y)=1.
$$

Chebyshev collocation replaces the two state derivatives by differentiation matrices.
The matrix evolution gives the transform directly. Its errors include domain truncation,
polynomial resolution and Fourier integration. Heston's analytic transform removes
the spatial approximation while retaining numerical inversion. Refining the degree and
domain makes collocation converge, unlike the LogSV expansions, whose truncation is
asymptotic; see the [comparison](path_expansion.md#comparison-with-chebyshev-collocation).

Conditional MC simulates the volatility shocks and integrates out the independent
normal part of the return. To estimate sampling uncertainty, average the two discounted
payoffs in each antithetic pair. Divide the sample standard deviation of these pair
means by the square root of the number of pairs. The 16,384 paths give 8,192 independent
observations. Halving the time step gives a separate check on discretisation.

### Fit the same quotes throughout optimisation

For each expiry $i$, retain quotes with absolute Black **forward** delta strictly
above 0.05 using market mid implied volatility (IV). Freeze the selection and compute
Black vegas $\nu_{ij}$ at those mids. With $m$ retained expiries the weights and
the squared loss in volatility points are

$$
w_{ij}=\frac{\nu_{ij}}{m\sum_k\nu_{ik}},\qquad
L=\sum_{i,j} w_{ij}
\left[100(\sigma^{\mathrm{model}}_{ij}-\sigma^{\mathrm{mid}}_{ij})\right]^2.
$$

Each smile receives half the total weight here. The least-squares residual uses
$\sqrt{w_{ij}}$ so that squaring applies the weight once. The script reconstructs
the selected indices and weights from the normal distribution. Vega factors constant
within a maturity cancel in the normalisation.

## Worked example

### Compare the three-month at-the-money call

The script uses seed 20261218. The seed, observation times, path grouping, block size and base frequency stay fixed.
The package uses `int(T * nb_steps_per_year) + 1` steps per interval. For this
quarter the base count is 91. Refinement bisects each step using coupled innovations
and gives 182 steps. The script checks the random stream identifiers.

```python
cheb = pricer.price_chain(chain, params, method=SVMethod.CHEBYSHEV)
settings = dict(nb_path=16384, seed=20261218, nb_steps_per_year=360,
                antithetic=True, estimator="conditional", capped=True)
base, fine = {}, {}
coarse, _ = pricer.model_mc_price_chain(
    chain, params, refinement=0, diagnostics=base, **settings,
)
mc, se = pricer.model_mc_price_chain(
    chain, params, refinement=1, diagnostics=fine, **settings,
)
```

The table gives discounted premiums. The last column reports the fine-grid MC
standard error in basis points of $DF$, where one basis point is $10^{-4}$.

| Model | Chebyshev | Conditional MC | MC standard error (bp) |
|---|---:|---:|---:|
| Heston | 0.0392 | 0.0392 | 0.88 |
| Gaussian | 0.0408 | 0.0407 | 1.18 |
| Exponential OU | 0.0405 | 0.0405 | 0.85 |
| Linear LogSV | 0.0399 | 0.0398 | 1.48 |
| Quadratic LogSV | 0.0398 | 0.0397 | 1.42 |
| GARCH diffusion | 0.0395 | 0.0395 | 0.76 |
| 3/2 | 0.0396 | 0.0396 | 0.64 |

Use unrounded premiums when comparing differences. For each middle strike the
coupled change was below one tenth of its fine-grid standard error. Across all three
strikes the script flags a discrepancy above five standard errors. These are checks
for this setup. Sampling errors exclude time bias, and the two grid estimates are
correlated, so combining their standard errors as independent would be inappropriate.

### Recover level and leverage

Generate two smiles at 0.15 and 0.60 years with forwards 100 and 102 and discounts
0.98 and 0.95. The delta filter keeps five of seven strikes per expiry. The script
uses the same Heston and quadratic LogSV parameters as the first case. Each row
below gives a free coordinate. All omitted fields stay fixed, including both
LogSV mean reversion coefficients.

| Model | Field | Start | Bounds | Recovered target | Absolute tolerance |
|---|---|---:|---|---:|---:|
| Heston | `v0` | 0.05 | 0.02 to 0.08 | 0.04 | 0.0001 |
| Heston | `rho` | -0.25 | -0.9 to 0.8 | -0.4 | 0.001 |
| Quadratic LogSV | `sigma0` | 0.23 | 0.1 to 0.3 | 0.20 | 0.0001 |
| Quadratic LogSV | `beta` | -0.25 | -1 to 0.2 | -0.4 | 0.001 |

Use a finer and wider state grid for synthetic targets and final validation.
The fixed composite Gauss–Legendre rule supplies raw frequency weights on panels
up to 512. Holding it constant isolates sensitivity to the state grid.
For Heston the search width 1.25 is an upper variance bound. For LogSV the
width 3 is a half-width in log volatility relative to its initial level.

```python
search = grid(48, width)
fine = grid(72, 1.2 * width)
data = market(truth, fine)
spec = SVFitSpec(
    bounds=bounds, min_abs_delta=0.05, is_vega_weighted=True,
    moment_policy=SVMomentPolicy.FINITE_VARIANCE_SECOND_MOMENT,
    validation_settings=(fine,), iv_tol_pp=0.005, max_nfev=35, diff_step=1e-5,
)
fit = pricer.fit_chain(data, start, spec=spec, settings=search)
```

Check the largest absolute IV error against the target and the largest IV change
between search and validation grids at the fitted parameters. Both must stay
below 0.005 volatility points. The script also checks every fixed field, the
objective and exact premium replay. Use the stored settings for replay.

```python
replay = pricer.price_chain(fit.selected_chain, fit.params, settings=fit.final_settings)
np.testing.assert_array_equal(np.concatenate(replay), np.concatenate(fit.prices))
```

Both runs recovered the targets within the stated limits. A fit and its targets can share a numerical error. The example therefore compares
all selected Heston premiums to the exact transform with adaptive inversion.
Its absolute tolerance is $2\times10^{-6}DF$, the default spatial price tolerance.
For quadratic LogSV it checks the 0.60-year call at strike 102 with a separate
two-dimensional finite-difference solver, `LogSvPdePricer`. It compares the default
mesh with a second mesh of 241 by 121 nodes and 512 steps. Both the mesh change and
the Chebyshev difference against that second price must be below $2\times10^{-4}DF$,
the mesh comparison scale used in `test_logsv_pde_pricer.py`. These are empirical
acceptance limits for liquid options.

## Implementation in stochvolmodels

Import the provisional pricer and fit controls from their defining module.

```python
from stochvolmodels.pricers.one_factor_sv import (
    OneFactorSVPricer, SVFitSpec, SVMethod, SVMomentPolicy, SVSettings, supported_methods,
)
```

### Follow the signed Gaussian model through the package

Start from $\sigma=\sigma_0+y$. The signed loading follows
$d\sigma=\kappa(\theta-\sigma)dt+\eta dZ$ with $\eta$ given by `volvol`.
The return driver has correlation $\rho$ with $Z$. The four rates are

$$
(b,a,c,v) =
\left(\kappa(\theta-\sigma),\eta^2,\rho\eta\sigma,\sigma^2\right).
$$

Both $\sigma$ and $y$ range over the full real line. A change of sign reverses
the covariance while preserving return variance. Replacing the loading by its
absolute value would erase this feature.

```python
sigma = np.array([-0.2, 0.2])
factor_spec(p).validate(p)
rates = factor_coefficients(p, sigma - p.sigma0)
np.testing.assert_allclose(rates.drift, [1.2, 0.0])
np.testing.assert_allclose(rates.variance, [0.0625, 0.0625])
np.testing.assert_allclose(rates.covariance, [0.02, -0.02])
np.testing.assert_allclose(rates.return_variance, [0.04, 0.04])
```

For an independent standard normal $Z_h$ and a step $h$, the exact OU endpoint is

$$
\sigma_{t+h}=\theta+(\sigma_t-\theta)e^{-\kappa h} +
\eta\sqrt{\frac{1-e^{-2\kappa h}}{2\kappa}}Z_h.
$$

With $\eta=0$ integrate the square of the deterministic reversion path. When
$\sigma_0=\theta$ it is constant, and the script checks the ATM price against
Black's formula. For nonzero noise the return still uses the left loading in the
correlated shock and trapezoidal variance for the independent part. An exact
loading endpoint alone cannot remove this time error.

1. Read `models/gaussian_vol/factor.py`. Its `SPEC` selects a signed coordinate and
   zero slope at both ends of the finite computational interval. Zero itself is an
   interior state. `simulation.py` selects the signed OU transition.
2. Follow `GaussianVolParams` into `OneFactorParams` and `_FAMILIES` in
   `models/one_factor.py`. One entry pairs the specification with a lazy simulation
   factory. The lookup searches the class hierarchy. The script and
   `test_one_factor_mc_driver.py::test_zero_time_and_subclass` exercise a subclass.
3. Inspect `_METHODS` in `pricers/one_factor_sv.py`. For this family
   `supported_methods` returns only `CHEBYSHEV`. The separate `model_mc_price_chain`
   method gives the stochastic comparison in the premium table.
4. In `pricers/_sv_parameters.py`, `ParameterMap` maps `initial_vol` and `target_vol`
   to `sigma0` and `theta` while preserving signs. The names beginning with an
   underscore are internal implementation details. Use the public fit specification
   in applications.

## Interpretation and limitations

- A small fitted residual can coexist with a large grid change. Refine the state
  resolution and domain together, then vary the frequency range separately.
  Small vegas amplify premium errors in IV units.
- A failed delta cut can empty an expiry. Inspect the input forward, option types
  and mid IVs before changing the cut. Check `fit.rejected`, `fit.active_bounds`
  and `fit.invalid_reasons` before interpreting fitted parameters.
- Pricing admissibility and stationary moments answer different questions.
  The example requires a finite second moment of variance. It does not impose
  the historical panel's additional Heston Feller restriction.
- Requesting the exact Heston transform for Gaussian volatility fails. Both LogSV
  expansions also need an independent accuracy check, particularly for long expiries
  or large volatility of volatility. `PATH_EXPANSION` removes the error from an initial
  volatility far from `theta`, not the error from large noise; see the
  [path-centred expansion](path_expansion.md).
- The examples use synthetic data. A difference across rows measures the effect
  of the specified dynamics and parameters. A market ranking would require
  fitting all models to the same observed quotes.

## See also

- [Model families, methods and calibration controls](software_design.md#one-factor-volatility-families)
- [Path-centred expansion of the LogSV transform](path_expansion.md)
- [API and parameter maps](api.md#provisional-and-experimental-surfaces)
- [PDE solvers](pde_solvers.md) and [calibration to implied volatilities](calibration.md)
- [Earlier robustness study on recorded parameters](app_robust_volatility_models.md)
- [Package tests](https://github.com/ArturSepp/StochVolModels/tree/main/src/stochvolmodels/tests)
  include `test_one_factor_sv_calibration.py::test_recover_smile`,
  `test_one_factor_mc_ou.py::test_signed_covariance` and `test_docs_examples.py`.

## References

- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with
  applications to bond and currency options. *The Review of Financial Studies* 6(2), 327–343.
  [DOI 10.1093/rfs/6.2.327](https://doi.org/10.1093/rfs/6.2.327).
- Sepp, A. and Rakhmonov, P. (2023). Log-normal stochastic volatility model with quadratic drift.
  *International Journal of Theoretical and Applied Finance* 26(8), 2450003.
  [DOI 10.1142/S0219024924500031](https://doi.org/10.1142/S0219024924500031).
- [stochvolmodels software citation](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).
