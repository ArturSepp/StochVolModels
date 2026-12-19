---
myst:
  html_meta:
    description: >-
      A path-centred polynomial expansion of the log-normal stochastic volatility transform: the
      coefficient system for a moving centre and any degree, the zero-noise volatility path, exact
      limits, the order of the truncation and the mode amplification that limits it, accuracy
      against Chebyshev collocation, why collocation converges where the expansion does not, and
      where the expansion fails.
---

# Path-centred expansion of the LogSV transform

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

The affine expansion of Sepp and Rakhmonov (2023, Section 4) writes the logarithm of the
log-normal stochastic volatility (LogSV) transform as a polynomial in volatility around the drift
level $\theta$. The path-centred expansion keeps that construction but centres the polynomial on
the zero-noise volatility path that starts at the initial volatility $\sigma_0$, and raises the
degree from four to six. This page derives the coefficient system for a general centre and degree,
states what it keeps exactly, measures it against Chebyshev collocation and shows where it fails.
Its names are **provisional**: import them from `stochvolmodels.models.logsv.path_expansion` and
`stochvolmodels.pricers.one_factor_sv` (see [stability tiers](option_chains_and_conventions.md#stability-tiers)).

## Overview

The [affine expansion](affine_expansion.md) evaluates its polynomial at $\sigma_0 - \theta$. Its
error grows with that distance, because the truncated coefficients must also carry the drift of
volatility from $\sigma_0$ towards $\theta$. A centre that follows the deterministic path removes
the drift from the expansion variable, so the polynomial only has to describe the noise around the
path. Use the path-centred expansion as a fast transform when the volatility noise over the
horizon is small, for example at loadings estimated from history, and check it against collocation
at the parameters you use. The amplification rate derived [below](#accuracy-order-and-the-limit-of-the-truncation)
measures that noise from the parameters. When the noise is large neither expansion is reliable;
use [Chebyshev collocation](one_factor_sv.md).

The centring and the degree are implementation choices of this package. The published article
uses the centre $\theta$ with degree two or four, which the package reproduces exactly.

## Inputs, notation, and assumptions

| Symbol | Meaning | Code |
|---|---|---|
| $\sigma_0$, $\theta$ | Initial volatility and drift level | `sigma0`, `theta` |
| $\kappa_1$, $\kappa_2$ | Linear and quadratic mean-reversion speeds | `kappa1`, `kappa2` |
| $\beta$, $\varepsilon$ | Return and residual loadings of volatility | `beta`, `volvol` |
| $\vartheta^2$ | Total variance rate of log volatility, $\beta^2 + \varepsilon^2$ | |
| $T$, $\tau$ | Maturity and time to maturity in years | `ttms` |
| $\Phi$ | Transform variable of the log forward return, $-1 \le \Re \Phi \le 0$ | `phi` |
| $c(t)$, $m(t)$ | Centre of the polynomial and zero-noise volatility path | `ExpansionCenter` |
| $N$ | Degree of the polynomial | `degree` |
| $A_k(\tau)$ | Coefficient of $Y^k$ in the exponent, $k = 0, \ldots, N$ | |

Volatility is annualised and time is in years. The expansion is derived under the
money-market-account (MMA) measure for the transform of the log forward return, with
$\Re \Phi = -1/2$ for option pricing. The parameters must satisfy the pricing restrictions of the
[model article](logsv_model.md): $H = 1/2$, no volatility backbone and $\beta \le \kappa_2$.

## Methodology

### The transform and its equation

Under the MMA measure the model of Sepp and Rakhmonov (2023), Eq. (3.12), is

$$
dX_t = -\frac{1}{2} \sigma_t^2 dt + \sigma_t dW_t , \qquad
d\sigma_t = \mu(\sigma_t) dt + \sigma_t (\beta dW_t + \varepsilon dZ_t) ,
$$

with $\mu(\sigma) = (\kappa_1 + \kappa_2 \sigma)(\theta - \sigma)$ and independent Brownian motions
$W$ and $Z$. The transform $g(\tau, \sigma) = E[e^{-\Phi (X_\tau - X_0)}]$ solves

$$
\partial_\tau g = \left( \mu(\sigma) - \beta \Phi \sigma^2 \right) \partial_\sigma g +
\frac{1}{2} \vartheta^2 \sigma^2 \partial_{\sigma \sigma} g +
\frac{1}{2} \Phi (\Phi + 1) \sigma^2 g , \qquad g(0, \sigma) = 1 .
$$

This is the equation that the [one-factor pricer](one_factor_sv.md#use-one-payoff-and-two-independent-valuation-methods)
integrates by collocation, written in volatility.

### The expansion around a moving centre

Choose a centre $c(t)$ in calendar time and write $\sigma = c(t) + Y$ and
$\log g = S = \sum_{k=0}^{N} A_k(\tau) Y^k$. At time to maturity $\tau$ the centre is $c(T - \tau)$,
and holding $\sigma$ fixed adds $-\dot{c} \partial_Y$ to the drift. Substituting the polynomial
into the equation gives a polynomial in $Y$,

$$
R(Y) = \frac{1}{2} \Phi (\Phi + 1) s^2 + \left( \mu(s) - \dot{c} - \beta \Phi s^2 \right) S_Y +
\frac{1}{2} \vartheta^2 s^2 \left( S_{YY} + S_Y^2 \right) , \qquad s = c + Y .
$$

The coefficients follow $d A_k / d\tau = R_k$, the coefficient of $Y^k$ in $R$, for
$k = 0, \ldots, N$, from $A_k(0) = 0$. Powers above $Y^N$ are dropped, which is the truncation of
the infinite ansatz of Eq. (4.13). The transform at the initial volatility is
$\log g \approx \sum_k A_k(T) (\sigma_0 - c(0))^k$.

| Centre | Choice of $c(t)$ | Evaluated at |
|---|---|---|
| `THETA` | The drift level $\theta$; degree two is Eq. (4.16), degree four Eq. (4.24) | $\sigma_0 - \theta$ |
| `SIGMA0` | The initial volatility $\sigma_0$ | $Y = 0$, so $\log g \approx A_0(T)$ |
| `PATH` | The zero-noise path $m(t)$ from $\sigma_0$ | $Y = 0$, so $\log g \approx A_0(T)$ |

### The zero-noise path

With $\beta = \varepsilon = 0$ volatility follows $\dot m = \mu(m)$ from $m(0) = \sigma_0$. With
$\kappa = \kappa_1 + \kappa_2 \theta$ the reciprocal of $\theta - m$ solves a linear equation, so

$$
\theta - m(t) = \frac{(\theta - \sigma_0) e^{-\kappa t}}
{1 - (\kappa_2 / \kappa)(\theta - \sigma_0)(1 - e^{-\kappa t})} .
$$

For nonnegative speeds and positive levels the denominator stays positive, and $m(t)$ moves
monotonically from $\sigma_0$ to $\theta$. For linear drift, $\kappa_2 = 0$, this is
$m(t) = \theta + (\sigma_0 - \theta) e^{-\kappa_1 t}$. With the path as centre the constant
drift term $\mu(c) - \dot c$ of $R$ vanishes for all $t$.

### Properties that hold exactly

- **The published system.** With centre `THETA` the system is Eq. (4.16) at degree two and
  Eq. (4.24) at degree four, including the corrected coefficients of the
  [affine expansion article](affine_expansion.md#second-order-linear-terms).
- **Martingale nodes.** At $\Phi = 0$ and $\Phi = -1$ the free term vanishes, so $A \equiv 0$ and
  the transform equals one.
- **Zero noise.** With $\beta = \varepsilon = 0$ and centre `PATH`, $R_0 = \frac{1}{2} \Phi (\Phi + 1) m^2$,
  and the expansion returns the exact log-normal transform of the integrated variance
  $\int_0^T m(t)^2 dt$.
- **Modulus bound.** For $-1 \le \Re \Phi \le 0$ Hölder's inequality and $E[e^{X_T - X_0}] = 1$
  give $\lvert g \rvert \le 1$. The implementation rejects a larger modulus as an expansion
  failure rather than pricing with it.

### Accuracy order and the limit of the truncation

The coefficients $A_k(\tau)$ solve their equations exactly, so the expansion is not a power series
in the noise $\vartheta^2 T$. Its only approximation is the truncation in $Y$. At small noise this
truncation is of high order. The fluctuations of $Y$ scale with $\vartheta$, and the diffusion term
$\frac{1}{2} \vartheta^2 c^2 k (k - 1) A_k$ returns the power $Y^k$ to $Y^{k-2}$ at a cost of
$\vartheta^2$ per step, so the dropped powers reach $A_0$ only at a high power of $\vartheta^2 T$. The
worked example measures the order: without leverage the error of degrees two and four falls like
$(\vartheta^2 T)^3$ and $(\vartheta^2 T)^5$, and with leverage like $(\vartheta^2 T)^2$ and
$(\vartheta^2 T)^4$.

The truncation is nevertheless asymptotic. On the pricing contour $\Re \Phi = -1/2$, the diagonal
entry of the equation for $A_k$ in Eqs. (4.17) and (4.25) has the real part

$$
r_k = \frac{1}{2} \vartheta^2 k (k - 1) - k (\kappa - \theta \beta) , \qquad
\kappa = \kappa_1 + \kappa_2 \theta .
$$

Without drift and leverage, $r_k$ is the growth rate of the lognormal moment
$E[(\sigma_t / \sigma_0)^k] = e^{\vartheta^2 k (k - 1) t / 2}$. Because $r_k$ grows like $k^2$, the
small-noise series behind the expansion has coefficients that grow faster than geometrically, as
the moments of a lognormal law do. A higher degree reduces the error only while the modes it
keeps are not amplified over the horizon. Beyond that, the truncation discards the fastest-growing
modes and the error grows with the degree. The amplification of the top mode, $r_N t$, therefore
measures how close an expansion of degree $N$ is to its limit at maturity $t$.

In the stationary limit, $r_N \le 0$ is equivalent to $\frac{1}{2} \vartheta^2 (N - 1) \le \kappa - \theta \beta$.
For $\beta = 0$ and linear drift this is the condition for a finite stationary moment of order $N$
of volatility (see the [steady-state article](volatility_distribution_and_moments.md)). With
quadratic drift, $\kappa_2$ reaches the diagonal only through the linearised speed
$\kappa_1 + \kappa_2 \theta$. Its damping of high volatility acts through the coupling of each power
to the next one, which the truncation removes at the top degree. The truncated system therefore
damps its top modes like a linear-drift model, however strongly $\kappa_2$ damps the actual process.

### Comparison with Chebyshev collocation

[Chebyshev collocation](one_factor_sv.md#use-one-payoff-and-two-independent-valuation-methods)
solves the same transform equation with a different approximation.

| | Expansion | Chebyshev collocation |
|---|---|---|
| Unknown | $\log g$, a polynomial in $\sigma$ around one centre | $g$, interpolated at $N + 1$ Chebyshev nodes |
| State coordinate | Volatility $\sigma$ | Log volatility $\log(\sigma / \sigma_0)$ on a finite interval |
| Equation | Truncated quadratic system for the coefficients | The linear equation for $g$, with differentiation matrices |
| Time | Ordinary differential equation solver | Exact, through a matrix exponential |
| Raising the degree | Helps only while $r_N t$ is small | Converges, together with a wider interval |

Three differences explain why collocation does not inherit the limit above.

- **No closure.** The equation for $g$ is linear, so the discretisation drops nothing that feeds
  back into the retained unknowns. The expansion works with $\log g$, whose equation is quadratic,
  and the truncation removes terms that would have fed the kept coefficients.
- **Log volatility.** At two standard deviations lognormal volatility spans a factor of about
  $e^{2 \sqrt{\vartheta^2 T}}$ in each direction, about 25 at $\vartheta^2 T = 2.56$. No low-degree
  polynomial in $\sigma$ represents a function over that range. In log volatility the same range is
  an interval of half-width $2 \sqrt{\vartheta^2 T}$, on which $g$ is smooth.
- **Interpolation on an interval.** For a smooth function the error of Chebyshev interpolation
  falls geometrically with the degree and involves no moments of the process. The expansion's
  coefficients carry the lognormal moment rates $r_k$, which make its series asymptotic.

Collocation has its own errors: the resolution of the degree and the truncation of the interval.
Both are measured by refinement. Without a fixed grid the pricer compares degree 80 with degree
120 on a 20% wider interval and rejects a change above its spatial tolerance. Some parameters need
a degree well above the default, and each frequency costs an eigendecomposition or a matrix
exponential of an $(N + 1) \times (N + 1)$ complex matrix. Neither method can detect a strict
local martingale, so the [martingale conditions](martingale_conditions_and_skews.md) are imposed
on the parameters.

## Worked example

Every block below is an excerpt of
[`examples/docs/path_expansion.py`](../examples/docs/path_expansion.py), which asserts every
number quoted here. The parameters are synthetic. Each surface has expiries of 0.08 and 0.25 years
and seven strikes from 0.85 to 1.15 of the forward. All methods use the same 128 composite
Gauss–Legendre frequency nodes on $[0, 2048]$.

```python
SURFACES = {
    "Above": LogSvParams(sigma0=0.20, theta=0.05, kappa1=3.0, kappa2=0.0, beta=-0.1, volvol=0.8),
    "Below": LogSvParams(sigma0=0.12, theta=0.25, kappa1=1.5, kappa2=10.0, beta=-0.5, volvol=1.0),
    "At theta": LogSvParams(sigma0=0.20, theta=0.20, kappa1=3.0, kappa2=5.0, beta=-0.4,
                            volvol=0.6),
}
NOISY = LogSvParams(sigma0=0.15, theta=0.20, kappa1=2.0, kappa2=10.0, beta=-2.0, volvol=2.5)
```

The reference is Chebyshev collocation on two grids refined beyond the package default, which must
agree to $10^{-5}$ volatility points. Each gap is the largest absolute implied-volatility (IV)
difference from that reference over the 14 options.

```python
def reference(p: LogSvParams) -> np.ndarray:
    """Collocation on two refined grids; their IVs must agree to 1e-5 points."""
    width = factor_width(p)
    fine, finer = (ivols(p, SVMethod.CHEBYSHEV, replace(NODES, grid=ChebyshevGrid(n, s * width)))
                   for n, s in ((160, 1.0), (200, 0.8)))
    assert 100 * np.max(np.abs(fine - finer)) < 1e-5
    return finer


def gaps(p: LogSvParams) -> dict:
    """Largest absolute IV gap of each expansion against refined collocation, in points."""
    ref = reference(p)
    return {m: 100 * np.max(np.abs(ivols(p, m) - ref))
            for m in (SVMethod.AFFINE_EXPANSION, SVMethod.PATH_EXPANSION)}
```

| Surface | $\sigma_0$ | $\theta$ | $\kappa_2$ | $\vartheta^2 T$ | `AFFINE_EXPANSION` | `PATH_EXPANSION` |
|---|---:|---:|---:|---:|---:|---:|
| Above | 0.20 | 0.05 | 0 | 0.16 | 0.0691 | below 0.0001 |
| Below | 0.12 | 0.25 | 10 | 0.31 | 0.497 | 0.00115 |
| At theta | 0.20 | 0.20 | 5 | 0.13 | below 0.0001 | below 0.0001 |
| Noisy | 0.15 | 0.20 | 10 | 2.56 | 8.45 | 155 |

$T$ is the longer expiry. When volatility starts away from its drift level, the published
expansion misses by 0.07 and 0.5 volatility points, while the path-centred expansion stays within
0.005 points, the default `iv_tol_pp` of `SVFitSpec`. When
$\sigma_0 = \theta$ both are accurate. On the noisy surface both fail, and the path-centred
expansion fails worse.

For the surface `Below` the script also compares the raw transforms at the two expiries and
$\Phi = -1/2 + iu$ with $u$ = 0.5, 2, 8 and 30. The table gives the largest absolute transform error
against collocation.

| Centre | Degree 4 | Degree 6 | Degree 8 |
|---|---:|---:|---:|
| `THETA` | 0.0035 | 0.00052 | 0.000082 |
| `SIGMA0` | 0.00027 | 0.000057 | 0.000032 |
| `PATH` | 0.00012 | 0.0000098 | 0.0000025 |

At this small noise the error falls with the degree for every centre, and the path is the best
centre at every degree. Without noise ($\beta = \varepsilon = 0$) the same surface has
$m = 0.146$, 0.190 and 0.247 at 0.08, 0.25 and 1 year, and the path-centred expansion equals the
log-normal transform of $\int_0^T m(t)^2 dt$ to $10^{-9}$ relative accuracy.

### Order and amplification

The order of the truncation is measured at $\sigma_0 = \theta = 0.2$, $\kappa_1 = 8$, $\kappa_2 = 0$ and
$T = 0.25$, with a frequency fixed by $\frac{1}{8} + \frac{1}{2} u^2 = 4 / (\sigma_0^2 T)$. The script
regresses the logarithm of the error of $\log g$ on $\log \vartheta^2 T$ for $\vartheta^2 T$ = 0.005,
0.01 and 0.02, where all centres coincide. The slopes, rounded to integers, are the orders.

| Correlation $\beta / \vartheta$ | Degree 2 | Degree 4 |
|---|---:|---:|
| 0 | 3 | 5 |
| -0.7 | 2 | 4 |

The amplification of the top mode is computed from the parameters alone:

```python
def mode_rate(p: LogSvParams, n: int) -> float:
    """Real part of the diagonal entry for A_n, Eqs. (4.17) and (4.25), on Re(Phi) = -1/2."""
    kappa = p.kappa1 + p.kappa2 * p.theta
    return 0.5 * (p.beta ** 2 + p.volvol ** 2) * n * (n - 1) - n * (kappa - p.theta * p.beta)
```

The published Bitcoin fit of Sepp and Rakhmonov (2023), Eq. (6.4), has $\sigma_0 = 0.41$,
$\theta = 0.38$, $\kappa_1 = 2.21$, $\kappa_2 = 2.18$, $\beta = 0.50$ and $\varepsilon = 3.06$. The
script prices 11 options per expiry, with log-moneyness from $-2.5$ to $2.5$ times $\sigma_0 \sqrt{t}$,
and compares both expansions with refined collocation on the same frequency nodes.

| Expiry | $r_4 t$ | $r_6 t$ | `AFFINE_EXPANSION` | `PATH_EXPANSION` |
|---|---:|---:|---:|---:|
| 7 days | 0.89 | 2.4 | 0.0058 | 0.00027 |
| 14 days | 1.8 | 4.9 | 0.030 | 0.0103 |
| 28 days | 3.6 | 9.8 | 0.39 | 0.22 |
| 91 days | 11.5 | 31.7 | 32.0 | 158 |

The gaps are the largest absolute IV differences, in volatility points. At one and two weeks
both expansions are within about 0.03 points. At four weeks, the longest expiry of the paper's
fit, the error reaches 0.2 to 0.4 points at the outer strikes, and at three months both
expansions are unusable. The path-centred expansion is more accurate while its amplification
$r_6 t$ is moderate, because its order is higher, and it fails faster once $r_6 t$ is large.

### Refinement against collocation

On the noisy surface ($\vartheta^2 T = 2.56$ at $T = 0.25$) the script raises the degree of both
methods and measures the largest error of $\log g$ over two frequencies, with Fourier-weighted
variance $x$ = 0.5 and 2 as in the order measurement. The reference is collocation at degree 240,
which agrees across two interval widths to $10^{-8}$.

```python
def refinement_errors(p: LogSvParams, t: float, x: np.ndarray) -> tuple[dict, dict]:
    """Largest error of log g when collocation and the expansion raise their degree."""
    phi = -0.5 + 1j * np.sqrt(2 * (x / (p.sigma0 ** 2 * t) - 0.125))
    ttm, width = np.array([t]), factor_width(p)
    exact, check = (np.log(chebyshev_transform(p, ttm, phi, grid=ChebyshevGrid(240, s * width)))[0]
                    for s in (1.2, 1.0))
    assert np.max(np.abs(exact - check)) < 1e-8
    collocation = {n: np.max(np.abs(np.log(chebyshev_transform(
        p, ttm, phi, grid=ChebyshevGrid(n, width)))[0] - exact)) for n in (16, 24, 32, 48, 64, 80)}
    expansion = {}
    for centre in (ExpansionCenter.THETA, ExpansionCenter.PATH):
        for n in (2, 4, 6, 8):
            try:
                logs = path_expansion_logs(p, ttm, phi, center=centre, degree=n)[0]
                expansion[centre, n] = np.max(np.abs(logs - exact))
            except FloatingPointError:
                expansion[centre, n] = np.inf
    return collocation, expansion
```

| Collocation degree | 16 | 24 | 32 | 48 | 64 | 80 |
|---|---:|---:|---:|---:|---:|---:|
| Error of $\log g$ | $9 \times 10^{-3}$ | $4 \times 10^{-4}$ | $3 \times 10^{-5}$ | $3 \times 10^{-7}$ | $2 \times 10^{-9}$ | below $10^{-9}$ |

| Expansion degree | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|
| Centre `THETA` | 0.16 | 0.044 | 0.096 | 2.6 |
| Centre `PATH` | 0.11 | 0.043 | 0.21 | 1.5 |

Collocation gains about an order of magnitude every eight degrees until it meets the accuracy of
the reference. The expansion is best at degree four, near 0.04 for either centre, and diverges
beyond it. When collocation is under-resolved, a refinement exposes the error. When the
expansion is beyond its limit, a higher degree makes the error larger without warning.

## Implementation in stochvolmodels

| Name | Module | Role |
|---|---|---|
| `SVMethod.PATH_EXPANSION` | `stochvolmodels.pricers.one_factor_sv` | Path centre and degree six for linear and quadratic LogSV in `OneFactorSVPricer` |
| `path_expansion_logs` | `stochvolmodels.models.logsv.path_expansion` | Log transform on a maturity and frequency grid for any centre and degree from 2 to 12 |
| `ExpansionCenter` | same | `THETA`, `SIGMA0` or `PATH` |
| `deterministic_vol_path` | same | The zero-noise path $m(t)$ and its derivative |
| `DEFAULT_DEGREE` | same | Six, the degree used by `PATH_EXPANSION` |

`supported_methods` lists `CHEBYSHEV`, `AFFINE_EXPANSION` and `PATH_EXPANSION` for
`LogSvParams`. Pass `method=SVMethod.PATH_EXPANSION` to `price_chain`, `price_slice`,
`price_vanilla` or `fit_chain`, or call `resolve_transform(p, method=SVMethod.PATH_EXPANSION)`
for the raw transform. The method has no state grid, so its settings take only frequency
controls. With centre `THETA` and degree four the module reproduces `AFFINE_EXPANSION`:

```python
second_order = resolve_transform(p, method=SVMethod.AFFINE_EXPANSION)(p, t, phi)
theta_four = np.exp(path_expansion_logs(p, t, phi, center=ExpansionCenter.THETA, degree=4))
assert np.max(np.abs(theta_four - second_order)) < 1e-12
```

Each maturity is integrated separately from the terminal condition with the DOP853 solver at a
relative tolerance of $10^{-11}$, because the path centre depends on calendar time. A solve that
stops early or returns nonfinite values, or a log modulus above $\log(1 + 10^{-10})$, raises
`FloatingPointError` with the expiry and frequency. The pricer never substitutes another method.
In `fit_chain`, an expansion fit reports its largest IV gap against Chebyshev collocation as
`expansion_gap_pp`, and `expansion_gap_tol_pp` rejects a larger gap, as for `AFFINE_EXPANSION`.

Run the example from a checkout with `python -m examples.docs.path_expansion`. It needs only the
core installation and runs offline.

## Interpretation and limitations

- **Noise over the horizon.** The truncation is of high order at small noise but asymptotic,
  because the coefficient of $Y^k$ is amplified at the lognormal moment rate $r_k$ of the
  [order and limit section](#accuracy-order-and-the-limit-of-the-truncation). Check $r_N t$ at the
  longest expiry before relying on an expansion of degree $N$. In the Eq. (6.4) example the published
  expansion stays within about 0.03 points up to $r_4 t = 1.8$ and the path-centred expansion up to
  $r_6 t = 4.9$, while at $r_4 t = 3.6$ and $r_6 t = 9.8$ they miss by 0.39 and 0.22 points. A
  higher degree helps only at small $r_N t$ and makes large-noise cases worse. The rate ignores
  the separate error from an initial volatility far from $\theta$ under centre `THETA`, and
  leverage lowers the order. No threshold is certified, and the examples above are illustrations.
- **Moment conditions.** A fitted parameter set that violates the moment condition
  $\frac{1}{2} \vartheta^2 (N - 1) \le \kappa_1 + \kappa_2 \theta - \theta \beta$ has $r_N > 0$, and its
  expansion of degree $N$ degrades with maturity. For quadratic drift this condition uses the
  linearised speed, not the stronger damping of the actual process.
- **Validation.** A successful solve and a modulus below one do not establish accuracy. Compare the
  expansion with collocation, a finite-difference solution or Monte Carlo at the fitted parameters,
  strikes and maturities, for example through the `expansion_gap_pp` check of `fit_chain`. Prefer
  a refined collocation or finite-difference reference: Monte Carlo sampling noise can hide
  expansion errors of the size discussed here.
- **Refinement.** Raising the expansion degree is not a convergence check. Collocation is,
  together with a wider interval, as the [refinement comparison](#refinement-against-collocation)
  shows.
- **Scope.** The expansion covers the MMA measure and the log forward return. Quadratic-variance
  and volatility transforms, the inverse measure and the volatility backbone remain with the
  [affine expansion](affine_expansion.md) and `LogSVPricer`.
- **Cost.** Each maturity and frequency needs its own coefficient solve, as for
  `AFFINE_EXPANSION`, and a higher degree solves a larger system. Collocation is often faster
  on a full chain.
- **Not a published result.** The centring and the higher degree are package extensions of the
  published expansion, verified here against collocation only.

## See also

- [The moment generating function and its affine expansion](affine_expansion.md)
- [One-factor stochastic volatility pricing and calibration](one_factor_sv.md)
- [Log-normal stochastic volatility model with quadratic drift](logsv_model.md)
- [Numerical accuracy and performance](numerical_accuracy_and_performance.md)

## References

- Sepp, A. and Rakhmonov, P. (2023). Log-normal stochastic volatility model with quadratic drift.
  *International Journal of Theoretical and Applied Finance* 26(8), 2450003.
  [DOI 10.1142/S0219024924500031](https://doi.org/10.1142/S0219024924500031).
- [stochvolmodels software citation](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).
