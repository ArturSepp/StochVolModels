"""Check terminal LP cash flows and hedge interpolation independently of pricing."""

import numpy as np
import pytest

from stochvolmodels.products import impermanent_loss as il


RANGES = ((1.0, 0.9, 1.1), (2000.0, 1500.0, 2500.0),
          (60000.0, 30000.0, 90000.0), (2000.0, 1990.0, 2020.0))


def inventory_il(price: np.ndarray | float, p0: float, pa: float, pb: float,
                 borrowed: bool) -> np.ndarray | float:
    """Independent benchmark from AMM token balances, per unit initial notional."""
    p = np.asarray(price, dtype=float)
    c = np.clip(p, pa, pb)
    x, y = 1/np.sqrt(c)-1/np.sqrt(pb), np.sqrt(c)-np.sqrt(pa)
    x0, y0 = 1/np.sqrt(p0)-1/np.sqrt(pb), np.sqrt(p0)-np.sqrt(pa)
    v0 = p0*x0+y0
    return (p*x+y-(p*x0+y0 if borrowed else v0))/v0


@pytest.mark.parametrize("p0,pa,pb", RANGES)
@pytest.mark.parametrize("borrowed", [False, True])
def test_v3_inventory(p0: float, pa: float, pb: float, borrowed: bool) -> None:
    """Compare holdings and decomposition with raw inventory across the boundaries."""
    grid = np.unique(np.r_[np.geomspace(0.25*pa, 3*pb, 101), pa, p0, pb])
    reference = inventory_il(grid, p0, pa, pb, borrowed)
    for kernel in (il.il_payoff, il.il_decomposition):
        assert np.max(np.abs(kernel(grid, p0, pa, pb, borrowed=borrowed) - reference)) < 2e-10


def test_v2_payoffs() -> None:
    """Check both full-range payoffs against the constant-product identity."""
    for p0 in (1.0, 2000.0, 60000.0):
        p = p0*np.geomspace(0.1, 10.0, 101)
        for borrowed in (False, True):
            reference = np.sqrt(p/p0) - (0.5*(p/p0+1) if borrowed else 1)
            assert np.max(np.abs(il.il_payoff(p, p0, borrowed=borrowed) - reference)) < 1e-12


def test_static_hedge() -> None:
    """Check protection at knots and the 50-unit grid error in basis points."""
    p0, pa, pb = 2000.0, 1500.0, 2500.0
    puts, calls = np.arange(pa, p0+1, 50), np.arange(p0, pb+1, 50)
    wp, wc = il.static_hedge(p0, pa, pb, puts, calls)
    knots = np.unique(np.r_[puts, calls])
    strip = il.hedge_payoff(knots, puts, calls, wp, wc)[2]
    assert np.max(np.abs(strip + inventory_il(knots, p0, pa, pb, True))) < 1e-12
    fine = np.linspace(pa, pb, 10001)
    strip = il.hedge_payoff(fine, puts, calls, wp, wc)[2]
    assert np.max(np.abs(strip + inventory_il(fine, p0, pa, pb, True))) * 1e4 < 2.5
