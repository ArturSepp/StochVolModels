"""Canonical offline cases for docs/pde_solvers.md, using the provisional APIs.

Run this file with a source or installed-wheel interpreter. Prices are in quote
currency, errors in basis points of discounted forward. The examples require
the 2.18.8 development source and check independent analytic references. The jump
cases require 2.21.0 or later.
"""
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


def heat_2d():
    """Check two-dimensional Gaussian moments including a full mixed covariance."""
    grid = TensorGrid2D(Grid1D.uniform(-1.0, 1.0, 81), Grid1D.uniform(-1.0, 1.0, 81))
    coefficients = PDE2DCoefficients.constant(grid.shape, 0.02, 0.0, 0.045, 0.0, -0.03, 0.0)
    result = PDE2DADISolver().solve(
        grid, StaticCoefficientProvider2D(coefficients),
        BoundarySet2D(BoundaryPair1D.natural(), BoundaryPair1D.natural()),
        PDEDirection.FORWARD, 0.1 * np.linspace(0.0, 1.0, 65)**2,
        grid.project_delta(0.0, 0.0),
    )
    moments = [grid.integrate(result.values),
               grid.integrate(grid.x_mesh**2 * result.values),
               grid.integrate(grid.y_mesh**2 * result.values),
               grid.integrate(grid.x_mesh * grid.y_mesh * result.values)]
    np.testing.assert_allclose(moments, [1.0, 0.004, 0.009, -0.003], atol=2e-9)
    return result


def short_expiry_refinement():
    """Compare one-week deterministic and correlated LogSV smiles with Black and Fourier."""
    maturity = 7.0 / 365.0
    strikes = np.array([95.0, 100.0, 105.0])
    kinds = np.array(["P", "C", "C"])
    chain = OptionChain(ttms=np.array([maturity]), forwards=np.array([100.0]),
                        discfactors=np.array([0.98]), strikes_ttms=(strikes,),
                        optiontypes_ttms=(kinds,), ids=np.array(["1w"]))
    rows = []
    for label, beta, volvol in (("Black", 0.0, 0.0), ("LogSV", -0.5, 0.7)):
        params = LogSvParams(sigma0=0.2, theta=0.2, kappa1=2.0, kappa2=2.0,
                             beta=beta, volvol=volvol)
        if label == "Black":
            reference = compute_bsm_vanilla_slice_prices(
                maturity, 100.0, strikes, np.full(3, 0.2), kinds, 0.98)
        else:
            reference = LogSVPricer().price_chain(chain, params, max_phi=6001)[0]
        for nx, ny, steps in ((121, 61, 64), (241, 121, 128)):
            grid = TensorGrid2D(
                Grid1D.concentrated(-0.8, 0.8, nx, 0.0, 0.2 * np.sqrt(maturity)),
                Grid1D.concentrated(0.0, 0.8, ny, 0.2, 0.05),
            )
            result = LogSvPdePricer(grid=grid, steps_per_interval=steps).price_chain_detailed(
                chain, params)
            expiry = result.expiries[0]
            error = float(np.max(np.abs(result.prices[0] - reference)) * 10000 / 98)
            assert error < 2.0
            assert abs(expiry.mass - 1.0) < 1e-10
            rows.append(dict(model=label, nx=nx, ny=ny, steps=steps, price_error_bp=error,
                             negative_mass=expiry.negative_mass,
                             forward_error=expiry.normalized_forward - 1.0,
                             boundary_mass=expiry.boundary_mass.absolute_total))
    np.testing.assert_allclose([r['price_error_bp'] for r in rows],
                               [0.382, 0.167, 0.375, 0.164], atol=0.001, rtol=0)
    return rows


def exponential_kernel_refinement():
    """Check one exponential mark against closed forms on a nonuniform grid."""
    rate = 5.0
    errors = []
    for nodes in (51, 101, 201):
        grid = Grid1D.concentrated(-1.0, 1.0, nodes, 0.2, 0.4)
        x, edge = grid.nodes, grid.nodes[0]
        kernel = ExponentialJumpKernel(grid, rate)
        # A clamped downward mark Y gives E[u(max(x - Y, edge))]. Linear u is integrated exactly.
        overshoot = np.exp(-rate * (x - edge))
        np.testing.assert_allclose(kernel.exterior_probability, overshoot, atol=1e-15)
        np.testing.assert_allclose(kernel.apply(x, PDEDirection.BACKWARD),
                                   x - (1.0 - overshoot) / rate, atol=1e-13)
        exact = (rate * np.exp(x) + np.exp(edge) * overshoot) / (rate + 1.0)
        approx = kernel.apply(np.exp(x), PDEDirection.BACKWARD)
        errors.append(float(np.max(np.abs(approx - exact))))
        # The two exterior policies differ by the overshoot probability times the edge value.
        killed = ExponentialJumpKernel(grid, rate, exterior="zero")
        np.testing.assert_allclose(approx - killed.apply(np.exp(x), PDEDirection.BACKWARD),
                                   overshoot * np.exp(edge), atol=1e-13)
    np.testing.assert_allclose(errors, [4.70e-4, 1.18e-4, 2.96e-5], rtol=0.005)
    return errors


def fixed_jump_poisson_step():
    """Check a fixed-size Poisson step against the analytic Gaussian mixture."""
    sd, intensity, step, jump_size = 0.25, 0.9, 0.8, -0.333
    counts = np.arange(40)
    weights = poisson.pmf(counts, intensity * step)
    distances = []
    for nodes in (501, 1001, 2001):
        grid = Grid1D.uniform(-5.0, 5.0, nodes)
        jump = TranslationJump(grid, intensity, jump_size, JumpCoordinate.ADDITIVE)
        result = jump.poisson_step(norm.pdf(grid.nodes, 0.0, sd), PDEDirection.FORWARD, step)
        mixture = norm.pdf(grid.nodes[:, None], counts * jump_size, sd) @ weights
        distances.append(grid.integrate(np.abs(result.values - mixture)))
        moments = [result.diagnostics.mass_after, result.diagnostics.first_moment_after]
        np.testing.assert_allclose(moments, [1.0, intensity * step * jump_size], atol=1e-12)
        # One interpolation per count adds f * (1 - f) * spacing^2 to the variance, where f is
        # the fraction of a cell by which the total displacement overshoots a node.
        fraction = np.mod(counts * abs(jump_size) / grid.spacings[0], 1.0)
        variance = grid.integrate(grid.nodes**2 * result.values) - moments[1]**2
        np.testing.assert_allclose(
            variance - sd**2 - intensity * step * jump_size**2,
            grid.spacings[0]**2 * weights @ (fraction * (1.0 - fraction)), rtol=1e-4)
    np.testing.assert_allclose(distances, [2.42e-4, 5.70e-5, 1.57e-5], rtol=0.005)
    # A displacement that is a multiple of the spacing needs no interpolation.
    grid = Grid1D.uniform(-5.0, 5.0, 1001)
    aligned = TranslationJump(grid, intensity, -0.35, JumpCoordinate.ADDITIVE).poisson_step(
        norm.pdf(grid.nodes, 0.0, sd), PDEDirection.FORWARD, step)
    mixture = norm.pdf(grid.nodes[:, None], counts * -0.35, sd) @ weights
    assert grid.integrate(np.abs(aligned.values - mixture)) < 1e-12
    return distances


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


class Locals(Enum):
    """All cases run offline in the documentation test lane."""
    HEAT_1D = 1
    HEAT_2D = 2
    SHORT_EXPIRY = 3
    EXPONENTIAL_KERNEL = 4
    FIXED_JUMP = 5
    JUMP_DIFFUSION_1D = 6


def run_local(local: Locals):
    """Run one example and its independent checks."""
    if local == Locals.HEAT_1D:
        return heat_1d()
    if local == Locals.HEAT_2D:
        return heat_2d()
    if local == Locals.SHORT_EXPIRY:
        return short_expiry_refinement()
    if local == Locals.EXPONENTIAL_KERNEL:
        return exponential_kernel_refinement()
    if local == Locals.FIXED_JUMP:
        return fixed_jump_poisson_step()
    if local == Locals.JUMP_DIFFUSION_1D:
        return jump_diffusion_1d()
    raise ValueError(local)


if __name__ == "__main__":
    for case in Locals:
        run_local(case)
