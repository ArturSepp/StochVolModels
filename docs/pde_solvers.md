---
myst:
  html_meta:
    description: >-
      One- and two-dimensional PDE solvers for diffusions and compound-Poisson exponential
      jumps, with two-name first-passage probabilities and LogSV vanilla price refinement.
---

# Finite-difference PDE solvers

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-17](https://github.com/ArturSepp/StochVolModels/commit/45ca508c2d0d0439292df3591f37e905ee4d625c)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

A partial differential equation (PDE) solver evolves a value function or a probability
density on a finite grid. The provisional `stochvolmodels.pde_solvers` API provides
one-dimensional theta stepping and two-dimensional alternating-direction implicit (ADI)
stepping. Adding compound-Poisson jumps gives a partial integro-differential equation (PIDE).
Its jump term depends on the expected change in value at each arrival. The
two-name survival example below uses the 2.21.0.dev11 source checkout. The unsplit
reference solver and positive spatial discretization described below are repository experiments.

## Overview

Use `PDE1DSolver` for a one-dimensional diffusion and `PDE2DADISolver` for a
two-dimensional diffusion with a mixed derivative. The generic solver receives numerical
coefficients, boundaries and a time grid. Model classes supply dynamics, product classes
supply payoffs, and pricers apply discounting and quote-unit conventions.

Both solvers accept compound-Poisson jumps with constant intensities. A mark has a fixed size
or an exponential magnitude. The section on the
[jump generator](#jump-generator-and-compound-poisson-step) states the discretization, its
cost and its measured accuracy.

For ordinary European LogSV calls and puts, `LogSvPdePricer` performs a forward-density
solve for the entire chain. `LogSVPricer` is the transform-based entry point.
Local volatility and local stochastic volatility have a separate worked guide.
[Local volatility and LSV](local_volatility_and_lsv.md)

## Inputs, notation, and assumptions

| Input | Meaning | Convention |
|---|---|---|
| `Grid1D`, `TensorGrid2D` | Ordered spatial nodes and quadrature weights | Densities are pointwise values, integrated with these weights |
| `variance`, `variance_x`, `variance_y` | Pure second-derivative coefficients | Half the instantaneous variance |
| `covariance_xy` | Mixed-derivative coefficient | Full instantaneous cross covariance |
| `drift`, `drift_x`, `drift_y` | First-derivative coefficients | Coordinate units per year |
| `discount` | Killing rate | A positive rate reduces integrated mass |
| `time_grid` | Calendar dates | Strictly increasing for either direction |
| `values` | Initial density or terminal payoff | Array shape equals grid shape |
| `rate` | Inverse mean magnitude of an exponential mark | Inverse coordinate units |
| `x_intensity`, `y_intensity`, `common_intensity` | Arrival rates of the exclusive Poisson clocks | Events per year, constant within a solve |
| `jump_size` | Displacement of a fixed-size jump | Coordinate units, or log units for a level-multiplicative jump |

The two-dimensional covariance must satisfy $c^2 \leq 4a_xa_y$. A deterministic
coordinate therefore has zero covariance with the other coordinate. LogSV pricing uses
$x=\log(S/F)$ and volatility $y=\sigma$. Prices use the forward and discount factor
provided at each expiry.

## Methodology

The backward generator is

$$
\mathcal{L}u=a_xu_{xx}+a_yu_{yy}+cu_{xy}+b_xu_x+b_yu_y-ru.
$$

A backward solve evolves terminal values from the last calendar date to the first.
A forward solve evolves a density from the first date to the last. If $A$ is the
discrete backward generator and $W$ contains the quadrature weights, its forward
counterpart is $W^{-1}A^\mathsf{T}W$. Payoff integration and density propagation then
use the same weighted pairing.

`TimeStepConfig` selects the one-dimensional theta scheme. `ADIConfig` selects
Douglas, Craig–Sneyd or Hundsdorfer–Verwer splitting. The generic solver obeys the
supplied dates exactly. `LogSvPdePricer` uses quadratic spacing in its first bucket
to resolve the initial point mass, and uniform spacing thereafter. Each leverage
or backbone knot splits the propagation. Explicit space and time refinement remains
part of a pricing accuracy check.

Backward boundaries support fixed values, linear relations and natural endpoints.
Forward propagation supports natural boundaries. With zero killing, a natural
endpoint retains mass arriving along its axis. The mixed stencil can produce signed
densities. Inspect total mass, negative mass, forward moment and boundary occupancy
together. `boundary_mass.absolute_total` counts the perimeter once, including corners.
The optional density policy can reject a solve, and any renormalization is explicit.
[Boundary and stepping contracts](software_design.md#generic-finite-difference-solvers)

### Jump generator and compound-Poisson step

A jump term adds the generator

$$
\mathcal{J}u=\sum_k\lambda_k(\mathcal{E}_ku-u)
$$

to the diffusion generator. Clock $k$ has constant intensity $\lambda_k$ in events per year, and
$\mathcal{E}_ku(x)$ is the expected value of $u$ after one event at state $x$. Two mark laws
are implemented: a fixed displacement and an exponential magnitude. Each event operator acts
on nodal values through their piecewise-linear interpolant. Each forward operator is the
quadrature-weighted transpose of its backward operator, as for the diffusion.

Let $\Lambda=\sum_k\lambda_k$ be the total intensity and $E_n$ the grid operator for $n$ events.
Over a step $\Delta t$ the jump stage applies the truncated Poisson series

$$
P(\Delta t)=\sum_{n=0}^{N}p_nE_n,\qquad
p_n\propto e^{-\Lambda\Delta t}\frac{(\Lambda\Delta t)^n}{n!}.
$$

The cutoff $N$ is the smallest count, at or above the mean $\Lambda\Delta t$, whose omitted tail
probability is at most `tail_tolerance`, which defaults to $10^{-14}$. The retained
probabilities $p_n$ are rescaled to sum to one, and the omitted tail is reported as
`truncated_probability`. The step raises `RuntimeError` when the cutoff would need more than
`max_terms` terms, 10,000 by default.

For exponential marks, $E_n$ is the $n$-th power of the one-event mixture
$E=\sum_k(\lambda_k/\Lambda)E_k$. For a fixed displacement, $E_n$ is one interpolation at the
total displacement. The series has no time-stepping error for constant intensities, so the
product $\Lambda\Delta t$ has no stability limit. The explicit Euler
alternative, `TranslationJump.explicit_step`, keeps a density non-negative only for
$\lambda\Delta t\leq 1$ and raises above that limit by default.

`PDE1DSolver.solve` and `PDE2DADISolver.solve` use Strang splitting: a jump half-step, one
theta or ADI step of the diffusion, and a second jump half-step. The splitting is second order
in $\Delta t$ when the diffusion step is second order. That requires $\theta=0.5$ in
`TimeStepConfig`, or the Craig–Sneyd or Hundsdorfer–Verwer scheme in `ADIConfig`. The default
one-dimensional step is implicit Euler, which is first order, and the default Douglas scheme is
first order when the mixed derivative is nonzero. A backward solve imposes fixed-value and
linear boundary relations again after each jump half-step.
[Time-refinement and duality tests](https://github.com/ArturSepp/StochVolModels/blob/main/src/stochvolmodels/tests/test_exponential_jumps.py)

The solvers add no drift compensation. In log-forward coordinates a clock with intensity
$\lambda$ and signed log jump $Z$ requires the additional drift $-\lambda(E[e^Z]-1)$. For a
fixed jump $j$ the drift is $-\lambda(e^j-1)$, which `log_forward_jump_compensator` returns.
For a downward exponential mark with rate $\alpha$ the drift is $\lambda/(1+\alpha)$. For an
upward exponential mark it is $-\lambda/(\alpha-1)$, which requires a rate above one.

### Fixed-size jumps

`TranslationJump(grid, intensity, jump_size, coordinate)` moves the state by a constant amount.
The post-jump state is $x+j$ for `JumpCoordinate.ADDITIVE` and $xe^j$ for
`JumpCoordinate.LEVEL_MULTIPLICATIVE`, which requires a non-negative grid. The backward
operator evaluates the linear interpolant of the values at the post-jump state. A target
outside the grid takes the value at the nearest endpoint. The forward operator deposits the
quadrature mass of each node on the two nodes that bracket its target. Total mass is therefore
conserved, and mass that leaves the domain accumulates at the endpoint.

For $n$ events, `poisson_step` interpolates once at the total displacement $nj$. Repeated
single-event interpolation would add interpolation error at every event. On a uniform grid with
spacing $h$, one interpolation adds $f(1-f)h^2$ to the variance of a density, where $f$ is the
fraction of a cell by which the displacement overshoots a node. The addition is at most
$h^2/4$ and vanishes when the displacement is a multiple of $h$. An additive translation that
stays inside the grid shifts the first moment by exactly the displacement.

`translate` applies one event and `apply_generator` returns $\lambda(E_1u-u)$. Both
`translation_step` and `poisson_step` return a `JumpStepResult`. For a forward step its
`JumpStepDiagnostics` report mass and first moment before and after, the mass change at both
endpoints, negative mass, and the retained and omitted count probabilities. The methods
`translate_tensor`, `apply_tensor_generator` and `poisson_step_tensor` act along one axis of a
`TensorGrid2D`.

`PDE1DSolver.solve` takes exponential marks only. To combine a `TranslationJump` with a
one-dimensional diffusion step, pass both to
`strang_split_step(values, direction, step_size, jump, diffusion_step)`. In
`PDE2DADISolver.solve`, `forward_x_jump` accepts any object with `intensity` and `jump_size`
attributes, such as the `FixedLogForwardJump` of an `LSVModel`. The solver then applies the
count-wise translation along x as a prepared sparse matrix on each side of the ADI step. That
path is forward only, uses a count tail tolerance of $10^{-14}$, and reports
`jump_clamped_mass`.
[Jump-aware LSV PDE pricing](software_design.md#jump-aware-lsv-pde-pricing)

### Exponential jump marks

`ExponentialJumpKernel` computes the expectation after one additive jump. Its
`rate` is the inverse mean jump magnitude in coordinate units. Use `side="down"`
(the default) for a negative jump and `side="up"` for a positive jump. Backward
application integrates the piecewise-linear payoff over each cell. Forward application
moves the pointwise density using the quadrature-weighted transpose. The default
`exterior="clamp"` assigns an overshoot to the endpoint. Use `exterior="zero"`
to kill it. In the latter case, `kernel.exterior_mass(density)` gives the integrated
probability lost in a single event.

For a downward mark $Y$ with rate $\alpha$, the event operator is

$$
\mathcal{K}u(x)=E[u(x-Y)]=\alpha\int_0^\infty u(x-y)e^{-\alpha y}dy.
$$

On increasing nodes $x_0,\dots,x_N$ with $h_i=x_i-x_{i-1}$ and $z_i=\alpha h_i$, the kernel
replaces $u$ by its piecewise-linear interpolant and integrates each cell exactly. Because the
exponential law is memoryless, the contribution of all cells below $x_{i-1}$ equals
$e^{-z_i}(Ku)_{i-1}$. One pass over the nodes therefore gives

$$
(Ku)_i=e^{-z_i}(Ku)_{i-1}+w^{\mathrm{far}}_iu_{i-1}+w^{\mathrm{near}}_iu_i,
$$

$$
w^{\mathrm{far}}_i=\frac{1-e^{-z_i}}{z_i}-e^{-z_i},\qquad
w^{\mathrm{near}}_i=1-\frac{1-e^{-z_i}}{z_i}.
$$

The start value $(Ku)_0$ is $u_0$ for the clamp policy and zero for the zero policy. The three
coefficients are non-negative and sum to one. A clamped kernel therefore preserves constants,
and both policies keep a non-negative input non-negative. One application costs $O(N)$
operations on any grid. For $z_i$ below $10^{-3}$ the weights use a power series, because the
closed forms lose accuracy to cancellation. An upward mark runs the same recursion from the
upper end. The forward operator runs the transposed recursion in reverse node order on
quadrature masses, also in $O(N)$ operations.

The rule is exact when $u$ is linear on every cell and second order in the cell width for
smooth $u$. The attribute `kernel.exterior_probability` holds $e^{-\alpha(x_i-x_0)}$, the
probability that one mark from node $i$ leaves the grid. The two exterior policies differ by
that probability times $u_0$.

Recursions of linear cost for exponential jump integrals are established for Kou's model.
Toivanen (2008) derives recursion formulas on nonuniform grids, and Carr and Mayo (2007)
evaluate the integrals through the differential equations that they satisfy. The weights,
exterior policies, weighted adjoint and Poisson step described here are implementation
choices of this package.

For a common arrival with conditionally independent marks, call
`apply_common_exponential_jump(values, x_kernel, y_kernel, direction)` on an
`(nx, ny)` array. The call applies the x sweep and then the y sweep, so one common event
costs $O(N_xN_y)$ operations. To evolve over a time interval, prepare the clocks once and pass the
process to the solver. The three constant Poisson intensities count x-only, y-only
and common events per year. Denote these intensities by $\lambda_x$, $\lambda_y$
and $\lambda_c$, respectively. Write $K_x$ and $K_y$ for the single-axis backward
expectations and $I$ for the identity. The jump generator added to the diffusion is

$$
J = \lambda_x(K_x-I) + \lambda_y(K_y-I) + \lambda_c(K_xK_y-I).
$$

The product in the common term applies both marks at the same arrival time. Each
coordinate's marginal arrival intensity includes the common clock. For example,
the x coordinate in the snippet below jumps at $0.4+0.2=0.6$ arrivals per year.

<!-- fragment -->
```python
from stochvolmodels.pde_solvers import ExponentialJumpKernel, ExponentialJumpProcess

jumps = ExponentialJumpProcess(
    grid,
    x_kernel=ExponentialJumpKernel(grid.x, 5.0, exterior="zero"),
    y_kernel=ExponentialJumpKernel(grid.y, 10.0, exterior="zero"),
    x_intensity=0.4, y_intensity=0.6, common_intensity=0.2,
)
solution = solver.solve(grid, provider, boundaries, direction, times, values, jump=jumps)
```

Here `grid` is a `TensorGrid2D` and `solver` is a `PDE2DADISolver`. For a
`PDE1DSolver`, pass a `Grid1D`, `x_kernel` and `x_intensity`. Omitting a clock sets
its intensity to zero. Supply any model drift compensation through the coefficient provider.

Both solvers apply the compound-Poisson half-step described above on each side of the
diffusion step. One event of the mixture needs at most two sweeps. For a
standalone jump step, `jumps.poisson_step(values, direction, dt)` accepts
`tail_tolerance` and `max_terms`.
For a completed solver interval, `jump_truncated_probability` reports the probability
that either half-step exceeds its count cutoff. The forward `jump_killed_mass` sums
physical overshoot losses from both half-steps, in integrated density units. The
expected-mass diagnostic accounts for those losses and for discounting. Weighted
forward/backward duality applies with natural diffusion boundaries and density
renormalization disabled. The `forward_x_jump` interface for
[fixed-size jumps](#fixed-size-jumps) is mutually exclusive with `jump`.

[Exponential-jump API](api.md#compound-poisson-exponential-jumps)

### Two-name survival with continuous barriers

Lipton and Sepp (2009) value counterparty risk of credit default swaps in a multi-dimensional
jump-diffusion structural default model with negative asset-value jumps. The example below
computes survival probabilities in a two-name setting of that kind, without contractual
cash flows.

Install the core package from the 2.21.0.dev11 checkout with `python -m pip install -e .`.
From the same repository root, run the pricing example and its independent check.
Both computations use only the bundled inputs and run offline.

```bash
python -m examples.pde_solvers.run_two_name_survival
python -m validation.pde_two_name_survival --output results.json
```

[Pricing example](https://github.com/ArturSepp/StochVolModels/blob/main/examples/pde_solvers/run_two_name_survival.py) ·
[Frozen parameters and reference probabilities](https://github.com/ArturSepp/StochVolModels/blob/main/validation/two_name_survival.json) ·
[Qualification runner](https://github.com/ArturSepp/StochVolModels/blob/main/validation/pde_two_name_survival.py)

Both names start at log value zero. Their lower barriers are −0.2 and −0.1. Each name
has an individual jump clock, and a third clock moves both names. All three clocks
have annual intensity one. Jump sizes on a common arrival are independent exponentials
with means 0.2 and 0.1. The example reports marginal and joint survival, the probability
of at least one default, and the probability that both have defaulted. At zero interest,
the first-default probability is also the price of one unit paid on first default.

Both cases use zero log drift. With pure downward jumps, cumulative losses only
increase, so mixing gamma loss distributions over the Poisson counts gives exact
survival. Adding annual Brownian variances 0.00027 and 0.000583 and correlation
0.5 allows a name to cross its barrier between jumps. The example therefore prices
backward with absorbing lower faces for diffusion and a zero exterior for jump
overshoots.

| Maturity | Both survive, pure jumps (exact) | Both survive, jump-diffusion (PIDE) | Unit first-default protection, jump-diffusion |
|---|---:|---:|---:|
| 3 months | 0.702 | 0.693 | 0.307 |
| 6 months | 0.477 | 0.461 | 0.539 |
| 1 year | 0.205 | 0.189 | 0.811 |

On 289 nodes per axis and 64 steps per year, the maximum pure-jump joint survival
error is $5.98\times10^{-7}$ across the three maturities. For the diffusion case,
the independent check simulates 800,000 paths with exact jump times. Between jumps,
one-dimensional Brownian-bridge crossing probabilities bound the chance that both
names survive. The largest estimated gap between the bounds is $3.93\times10^{-6}$.
The JSON reports Monte Carlo sampling errors separately and varies space, time and
upper bounds individually. Both marginals and joint survival pass at every maturity
when the bounds include four sampling standard errors. Using 145 nodes per axis
misses that tolerance for the first name at three months.

### Reference solvers and volatility boundaries

To measure time-stepping error on a fixed spatial grid, the repository's unsplit reference
assembles the full sparse generator, including the mixed derivative. Backward Euler and
Crank–Nicolson advance this matrix directly. A matrix exponential provides a small-grid
check. The startup experiment replaces the first nominal step from the point mass with
two unsplit backward Euler half-steps, then resumes the selected integrator.

To measure spatial error, the experimental positive generator uses nonnegative transition
rates along interpolated directions to represent covariance. It records any extra axial
diffusion needed at the stencil radius limit. At zero volatility, where normal diffusion
vanishes, the inward transition has rate $b/h$ for inward drift $b$ and first cell width
$h$. At the upper cap the default freezes motion normal to the face. Selecting
`MonotoneConfig(reflect_upper_vol=True)` in `validation.pde_monotone` returns mass to the
adjacent volatility node at the same log-forward. For last spacing $h$, volatility drift
$b$ and instantaneous volatility variance $v=2a_y$, the return rate is
$v/h^2+\max(-b,0)/h$. This control tests how much the finite cap affects the volatility law.

## Worked example

The one-dimensional example starts with a point mass at zero, half-variance 0.02,
zero drift and zero killing. At one quarter of a year the exact mass is one and
the exact second moment is 0.01. The canonical script asserts both. Its two-dimensional
case also checks a negative cross covariance against the Gaussian moment formula.

```python
from enum import Enum

import numpy as np
from scipy.stats import norm, poisson

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.pde_solvers import (
    BoundaryPair1D, BoundarySet2D, Grid1D, TensorGrid2D,
    PDE1DCoefficients, PDE2DCoefficients, PDE1DSolver, PDE2DADISolver,
    PDEDirection, StaticCoefficientProvider1D, StaticCoefficientProvider2D,
    ExponentialJumpKernel, ExponentialJumpProcess, JumpCoordinate, TimeStepConfig,
    TranslationJump,
)
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pricers.logsv_pde_pricer import LogSvPdePricer
from stochvolmodels.pricers.logsv_pricer import LogSVPricer
from stochvolmodels import compute_bsm_vanilla_slice_prices
```

```python
def heat_1d():
    """Check probability mass and the exact second moment of Brownian diffusion."""
    grid = Grid1D.uniform(-1.0, 1.0, 101)
    coefficients = PDE1DCoefficients.constant(grid.size, 0.02, 0.0, 0.0)
    result = PDE1DSolver().solve(
        grid, StaticCoefficientProvider1D(coefficients), BoundaryPair1D.natural(),
        PDEDirection.FORWARD, np.linspace(0.0, 0.25, 65), grid.project_delta(0.0),
    )
    mass = grid.integrate(result.values)
    variance = grid.integrate(grid.nodes**2 * result.values)
    np.testing.assert_allclose([mass, variance], [1.0, 0.2**2 * 0.25], atol=1e-10)
    return result
```

The synthetic one-week smile uses initial and mean volatility 20%, both drift
coefficients equal to 2, forward 100, discount factor 0.98 and strikes 95, 100 and 105.
The Black row sets both volatility diffusion loadings to zero. The LogSV row uses
$\beta=-0.5$ and $\varepsilon=0.7$. Its independent comparator is the second-order
affine expansion on 6,001 frequency nodes, so that difference includes expansion error.

| Reference | Grid | Steps | Maximum premium error (bp) |
|---|---:|---:|---:|
| Black | 121 × 61 | 64 | 0.382 |
| Black | 241 × 121 | 128 | 0.167 |
| LogSV | 121 × 61 | 64 | 0.375 |
| LogSV | 241 × 121 | 128 | 0.164 |

Errors are maxima over the three quoted contracts, in basis points of discounted
forward, $10{,}000|\Delta PV|/(DF)$. The x domain is $[-0.8,0.8]$, concentrated on
$0.2\sqrt{7/365}$, and the volatility domain is $[0,0.8]$, concentrated around 0.2
with scale 0.05. The script also checks mass and records signed forward-moment error,
terminal negative mass and absolute boundary mass.

![Synthetic PDE and local-volatility refinement](images/pde_refinement.png)

*Synthetic teaching exhibit. The left panel compares the one-week PDE with Black and
the affine expansion. The right panel independently checks Dupire bucket repricing
against deterministic integrated variance. Each point uses the mesh and time settings
reported by the canonical scripts. Refinement changes both space and time.*

### Jump-diffusion density and operator accuracy

The jump example propagates a point mass in log-forward coordinates with 20% volatility and
downward exponential marks. The clock has one arrival per year and the mean mark magnitude is
0.1, so the rate is 10. The drift includes the compensator $\lambda/(1+\alpha)$. At half a
year the exact mean is −0.0145 and the exact variance is 0.03. The quadratic time grid
resolves the initial point mass. With uniform Crank–Nicolson steps the first steps from a
point mass produce negative density.

```python
def jump_diffusion_1d():
    """Check a jump-diffusion density against exact moments and the backward put value."""
    vol, intensity, rate, maturity = 0.2, 1.0, 10.0, 0.5
    # Log-forward drift: -vol^2/2 plus the compensator of downward exponential marks.
    drift = -0.5 * vol**2 + intensity / (1.0 + rate)
    grid = Grid1D.uniform(-3.0, 2.0, 501)
    jumps = ExponentialJumpProcess(
        grid, x_kernel=ExponentialJumpKernel(grid, rate), x_intensity=intensity)
    provider = StaticCoefficientProvider1D(
        PDE1DCoefficients.constant(grid.size, 0.5 * vol**2, drift, 0.0))
    solver, boundaries = PDE1DSolver(TimeStepConfig(theta=0.5)), BoundaryPair1D.natural()
    times = maturity * np.linspace(0.0, 1.0, 65)**2
    start = grid.project_delta(0.0)
    forward = solver.solve(grid, provider, boundaries, PDEDirection.FORWARD, times, start,
                           jump=jumps)
    density = forward.values
    mean = grid.integrate(grid.nodes * density)
    variance = grid.integrate(grid.nodes**2 * density) - mean**2
    np.testing.assert_allclose([grid.integrate(density), mean],
                               [1.0, (drift - intensity / rate) * maturity], atol=1e-10)
    assert max(step.negative_mass for step in forward.diagnostics) < 1e-12
    # Linear interpolation adds spacing^2 / 6 to the second moment at each exponential event.
    errors = [variance - (vol**2 + 2.0 * intensity / rate**2) * maturity,
              grid.integrate(np.exp(grid.nodes) * density) - 1.0]
    np.testing.assert_allclose(errors, [8.33e-6, 4.47e-6], rtol=0.005)
    np.testing.assert_allclose(errors[0], intensity * maturity * grid.spacings[0]**2 / 6.0,
                               rtol=0.01)
    payoff = np.maximum(1.0 - np.exp(grid.nodes), 0.0)
    backward = solver.solve(grid, provider, boundaries, PDEDirection.BACKWARD, times, payoff,
                            jump=jumps)
    np.testing.assert_allclose(grid.integrate(start * backward.values),
                               grid.integrate(density * payoff), atol=1e-13)
    return errors
```

The script asserts mass and mean to $10^{-10}$ and no negative mass in any step. It also
asserts that the backward put value at the start node equals the density-weighted payoff to
$10^{-13}$, which is the weighted-adjoint identity with jumps. The table collects the errors
of the three jump cases against closed forms.

| Case | Reference | Mesh | Error |
|---|---|---|---|
| `EXPONENTIAL_KERNEL`: one event with rate 5 applied to $e^x$ | Closed form with a clamped edge | 51, 101 and 201 concentrated nodes | Maximum $4.70\times10^{-4}$, $1.18\times10^{-4}$, $2.96\times10^{-5}$ |
| `FIXED_JUMP`: Poisson step with jump −0.333 and mean count 0.72 | Gaussian mixture | Spacing 0.02, 0.01 and 0.005 | Integrated absolute $2.42\times10^{-4}$, $5.70\times10^{-5}$, $1.57\times10^{-5}$ |
| `JUMP_DIFFUSION_1D`: variance | Exact value 0.03 | 501 nodes, 64 steps | $8.33\times10^{-6}$ |
| `JUMP_DIFFUSION_1D`: forward moment $E[e^X]$ | One | 501 nodes, 64 steps | $4.47\times10^{-6}$ |

The kernel error falls by a factor of four when the mesh is halved. For linear $u$ the
kernel reproduces the closed form to $10^{-13}$. The variance error of the solve equals
$\lambda Th^2/6$ to within 1%, because the linear interpolant overstates $x^2$ by $h^2/6$ on
average over a cell at each event. The fixed-jump distance depends on where the displacement
lands between nodes. For a jump of −0.35 on spacing 0.01 it is below $10^{-12}$.

## Implementation in stochvolmodels

Import `PDE1DSolver`, `PDE2DADISolver`, their grids and configuration types from
`stochvolmodels.pde_solvers`. Detailed solutions expose step diagnostics and requested
saved states. `LogSvPdePricer.price_chain_detailed` returns original-order premiums,
Black implied volatilities, failed-inversion masks and expiry diagnostics.
For a return-volatility backbone, construct `LSVModel.from_params(params)` before
passing it to the pricer.

The jump operators are `ExponentialJumpKernel`, `apply_common_exponential_jump`,
`ExponentialJumpProcess` and `TranslationJump`, with `strang_split_step` and
`log_forward_jump_compensator` as helpers. `ExponentialJumpStep`, `JumpStepResult` and
`JumpStepDiagnostics` carry the results of standalone steps. Import all of them from
`stochvolmodels.pde_solvers`. Exponential marks require 2.21.0 or later.
[Exponential-jump API](api.md#compound-poisson-exponential-jumps) ·
[Solver and translation API](api.md#finite-difference-pde-solvers)

Run the canonical script through its normal entry point.

~~~console
python examples/docs/pde_solvers.py
python scripts/check_pde_examples.py
~~~

The second command imports the reviewed provisional modules and runs their examples
in empty namespaces. CI also runs both guide scripts using an isolated installed-wheel
interpreter outside the checkout. The source remains runnable offline with core dependencies.
[Canonical script](https://github.com/ArturSepp/StochVolModels/blob/main/examples/docs/pde_solvers.py)
· [Rendered solver API](api.md#finite-difference-pde-solvers)

From a source checkout, run the independent volatility-moment reference on the bundled
two-year stress case. It writes a numerical record and report to a new study directory.

~~~console
python -m validation.pde_volatility_moments --stage reference
~~~

The reference evolves cell probabilities in log volatility with zero flux at the outer
faces and checks the result against the IJTAF solver in volatility levels. The later
`attribution`, `boundaries`, `projection` and `audit` stages consume archived study
records. A subsequent study used coupled Monte Carlo paths to check both fixed PDE grids.
[Conditional-variance method and results](local_volatility_and_lsv.md#conditional-variance-by-log-forward-bin)

## Interpretation and limitations

Finite-domain occupancy can bias prices even when mass and the forward moment look
accurate. Narrow grids and strong correlations require separate domain, spatial and time
checks. Terminal negative mass and the maximum over all substeps answer different
questions. `peak_negative_mass` reports the latter.

The vanilla PDE pricer supports ordinary European calls and puts under the money-market
measure. The generic generator also supports inverse-measure coefficients, while the
vanilla wrapper enforces its own contract. Inverse and quadratic-variance contracts use
their dedicated package entry points. Small wing premiums can give unstable implied
volatility errors, so retain premium errors and failed-inversion masks.

### Limits of the jump operators

The jump stage supports fixed-size and exponential marks. Intensities are fixed at
construction, so piecewise-constant intensities need one process and one `solve` call per
interval. Each axis of an `ExponentialJumpProcess` carries one kernel, so the marks on an axis
have one sign. Normal marks, double-exponential marks on one axis and infinite-activity laws
are not implemented.

Linear interpolation is the source of the spatial error of the jump stage. On a uniform grid
with spacing $h$, each exponential event adds about $h^2/6$ to the second moment, and each
fixed-size interpolation adds at most $h^2/4$ to the variance. Refine the mesh where the jump
stage matters for the observable.

The clamp policy assigns an overshoot to the endpoint value, which suits a payoff that is flat
beyond the grid. The zero policy kills the overshoot, which suits a region of zero value
beyond a barrier. When neither description holds, extend the grid by several mean mark
magnitudes, because the exterior effect decays as $e^{-\alpha d}$ with the distance $d$ from
the edge.

Forward propagation supports natural diffusion boundaries only. A first-passage problem with
jumps therefore uses the backward direction, with absorbing faces for the diffusion and a zero
exterior for the overshoots, as in the two-name example. The cost of one jump stage is the
number of retained Poisson counts times the cost of one event.

### What the frozen grids establish

In the two-year stress case, initial and mean volatility are 0.2, both mean-reversion
coefficients are 0.5, the return-shock loading is −1 and orthogonal vol-of-vol is 1.5.
The table gives the **unconditional variance of volatility** at two years. The two
607 × 309 runs use identical nodes, a volatility cap of 22.6 and 512 time steps.

| Method | Grid | Terminal variance of volatility |
|---|---:|---:|
| Independent log-volatility reference | 2,305 nodes | 0.091799 |
| Positive generator, upper normal motion frozen | 607 × 309 | 0.099883 |
| Positive generator, returning upper boundary | 607 × 309 | 0.091883 |
| Returning boundary, refined in space and time | 727 × 446 | 0.091917 |

The largest difference between the two returning grids over five vanilla calls was
0.0890 basis points of discounted forward. In a separate adverse BTC fit, refining
the grid from 599 × 353 to 733 × 427 at fixed domain and 1,680 time steps changed
all 49 vanilla quotes by at most 0.510120 basis points. That figure measures successive
spatial refinement for the fitted chain. Conditional moments require their own check
against joint price–volatility observations.

## See also

- The [solver and validation command index](https://github.com/ArturSepp/StochVolModels/blob/main/validation/README.md#command-index) lists the 1D and 2D examples and the longer refinement, startup, positivity and historical studies.
- [Local volatility and LSV](local_volatility_and_lsv.md)
- [Jump-aware LSV PDE pricing](software_design.md#jump-aware-lsv-pde-pricing)
- [Option pricing with a Hawkes jump-diffusion model](hawkes_jump_diffusion.md), for transform pricing with clustered jumps
- [Existing LogSV PDE pricing guide](software_design.md#logsv-vanilla-pde-valuation)
- [Numerical accuracy and performance](numerical_accuracy_and_performance.md)
- [API reference](api.md#finite-difference-pde-solvers)

## References

- Sepp, A. and Rakhmonov, P. (2023). Log-normal stochastic volatility model with
  quadratic drift. *International Journal of Theoretical and Applied Finance*
  26(8), 2450003. [DOI](https://doi.org/10.1142/S0219024924500031).
- Carr, P. and Mayo, A. (2007). On the numerical evaluation of option prices in jump
  diffusion processes. *The European Journal of Finance* 13(4), 353–372.
  [DOI](https://doi.org/10.1080/13518470701201512).
- Lipton, A. and Sepp, A. (2009). Credit value adjustment for credit default swaps via the
  structural default model. *The Journal of Credit Risk* 5(2), 127–150.
  [DOI](https://doi.org/10.21314/JCR.2009.092).
- Toivanen, J. (2008). Numerical valuation of European and American options under Kou's
  jump-diffusion model. *SIAM Journal on Scientific Computing* 30(4), 1949–1970.
  [DOI](https://doi.org/10.1137/060674697).
- The weighted-adjoint and boundary conventions above describe this package's
  implementation. [Solver source](https://github.com/ArturSepp/StochVolModels/tree/main/src/stochvolmodels/pde_solvers).
