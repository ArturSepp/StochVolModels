"""Flat-volatility accumulator reference by convolution on a barrier-aligned log-spot grid.

Each transition integrates only over the surviving half-line. A fixed price barrier is a
quadrature endpoint under any carry. Integrate discounted mass over time before solving
the par strike. The output uses original spot for strikes and scheduled base notional for PV.
"""
import argparse
from time import perf_counter

import numpy as np
from scipy.optimize import brentq


def reference(nodes: int, direction: int, carry: float, monthly: bool) -> tuple[float, float]:
    sigma, rate, count = 0.20, 0.03, 252
    barrier = np.log(1.05 if direction == 1 else 0.95)
    lower, upper = (-1.2, barrier) if direction == 1 else (barrier, 1.2)
    z = np.linspace(lower, upper, nodes)
    dx = z[1] - z[0]
    weights = np.full(nodes, dx)
    weights[[0, -1]] = dx / 2
    variance = sigma**2 / count
    drift = (carry - 0.5 * sigma**2) / count
    scale = 1 / np.sqrt(2 * np.pi * variance)

    def density(distance: np.ndarray) -> np.ndarray:
        return scale * np.exp(-(distance - drift)**2 / (2 * variance))

    band = int(np.ceil(10 * np.sqrt(variance) / dx))
    kernel = density(dx * np.arange(-band, band + 1))
    alive = density(z)
    discounted = np.zeros_like(z)
    for j in range(1, count + 1):
        if j > 1:
            alive = np.convolve(alive * weights, kernel, mode="same")
        pay = 21 * ((j + 20) // 21) if monthly else j
        discounted += np.exp(-rate * pay / count) * alive
    weighted = discounted * weights / count
    spot = np.exp(z)

    def pv(k: float) -> float:
        y = direction * (spot - k)
        return float(weighted @ (y + np.minimum(y, 0.0)))

    strike = brentq(pv, 0.5, 2.0, xtol=1e-13)
    return strike, pv(1.0)


def compare_pde(nodes: int, direction: int, carry: float) -> None:
    """Compare both payment schedules to barrier-aligned quadrature on the same PDE evolution."""
    from stochvolmodels.pde_solvers import (BoundaryPair1D, Grid1D, PDE1DCoefficients,
                                            PDE1DSolver, PDEDirection, StaticCoefficientProvider1D,
                                            TimeStepConfig)

    grid = Grid1D.uniform(-1.2, 1.2, nodes)
    provider = StaticCoefficientProvider1D(PDE1DCoefficients.constant(nodes, 0.02, -0.02, 0.0))
    edges = grid.cell_edges
    log_barrier = np.log(1.05 if direction == 1 else 0.95)
    times = np.arange(253) / 252
    levels = np.exp(grid.nodes[None, :] + carry * times[1:, None])
    alive_mass = np.empty_like(levels)
    implicit = PDE1DSolver(TimeStepConfig(theta=1.0))
    centred = PDE1DSolver(TimeStepConfig(theta=0.5))
    boundaries = BoundaryPair1D.natural()
    state = grid.project_delta(0.0)
    peak_negative = 0.0
    start = perf_counter()
    for j in range(252):
        mesh = np.linspace(times[j], times[j+1], 5)
        split = [mesh[0], (mesh[0] + mesh[1]) / 2, mesh[1]]
        for solver, segment in ((implicit, split), (centred, mesh[1:])):
            sol = solver.solve(grid, provider, boundaries, PDEDirection.FORWARD, segment, state)
            state = sol.values
            peak_negative = max(peak_negative, max(d.negative_mass for d in sol.diagnostics))
        fraction = np.clip((log_barrier - carry*times[j+1] - edges[:-1]) / np.diff(edges), 0, 1)
        state = state * (fraction if direction == 1 else 1 - fraction)
        alive_mass[j] = state * grid.quadrature_weights
    elapsed = perf_counter() - start
    for monthly in (False, True):
        pay = (21*((np.arange(1, 253) + 20)//21)/252) if monthly else times[1:]
        weighted = alive_mass * np.exp(-0.03*pay[:, None]) / 252

        def pv(k: float) -> float:
            y = direction * (levels - k)
            return float(np.sum(weighted * (y + np.minimum(y, 0.0))))

        ref, _ = reference(6401, direction, carry, monthly)
        strike = brentq(pv, 0.5, 2.0)
        print(f"PDE d={direction:+d} carry={carry:+.2f} n={nodes} monthly={monthly} "
              f"PV/strike error bp={1e4*pv(ref):+.4f}/{1e4*(strike-ref):+.4f} "
              f"negative={peak_negative:.2e} evolution_s={elapsed:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pde", action="store_true", help="Also compare SVM PDE for both payment schedules")
    args = parser.parse_args()
    for d in (1, -1):
        for carry_rate in (0.0, 0.03, -0.02):
            for grouped in (False, True):
                start = perf_counter()
                coarse = reference(3201, d, carry_rate, grouped)
                k, pv_at_spot = reference(6401, d, carry_rate, grouped)
                print(f"d={d:+d} carry={carry_rate:+.2f} monthly={grouped} k={k:.9f} "
                      f"PV(k=1)={pv_at_spot:.9f} coarse-fine strike/PV bp="
                      f"{1e4*(coarse[0]-k):+.4f}/{1e4*(coarse[1]-pv_at_spot):+.4f} "
                      f"elapsed={perf_counter()-start:.2f}s", flush=True)
            if args.pde:
                compare_pde(1601, d, carry_rate)
