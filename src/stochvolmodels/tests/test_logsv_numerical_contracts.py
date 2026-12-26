"""Independent references for the LogSV generator, volatility paths and display utilities."""

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from stochvolmodels.models.logsv.coefficients import _mma_coefficients
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pde_solvers import Grid1D, TensorGrid2D
from stochvolmodels.pricers.logsv_pricer import simulate_vol_paths
from stochvolmodels.utils.funcs import compute_histogram_data
from stochvolmodels.utils.plots import get_n_sns_colors


def test_mma_bound_applies_to_each_loading():
    """Equality is admissible, but one loading above kappa2 / beta invalidates the grid."""
    grid = TensorGrid2D(Grid1D.uniform(-1, 1, 3), Grid1D.uniform(0, 1, 3))
    params = LogSvParams(kappa2=0.75, beta=0.5)
    eta = np.array([[1.0], [1.5], [0.5]])
    coefficients = _mma_coefficients(params, grid, eta)
    # At sigma = 0.5 the coefficient is half the squared loaded volatility.
    np.testing.assert_array_equal(coefficients.variance_x[:, 1], [0.125, 0.28125, 0.03125])
    eta[1, 0] = 1.75
    with pytest.raises(ValueError, match=r"kappa2 >= eta \* beta on every interval"):
        _mma_coefficients(params, grid, eta)


def test_internal_brownian_draw_is_scaled_by_the_step(monkeypatch):
    """One quarter-year step at equilibrium has log increments -1/8 plus or minus 1/2."""
    def standard_normals(loc, scale, size):
        assert (loc, scale, size) == (0, 1, (1, 2))
        return np.array([[1.0, -1.0]])

    monkeypatch.setattr(np.random, "normal", standard_normals)
    paths, grid = simulate_vol_paths(
        ttm=0.25, v0=0.5, theta=0.5, kappa1=1.0, kappa2=1.0, beta=0.0, volvol=1.0,
        nb_path=2, nb_steps_per_year=2,
    )
    np.testing.assert_array_equal(grid, [0.0, 0.25])
    # The terminal pair is 0.5 * (exp(3/8), exp(-5/8)).
    np.testing.assert_allclose(
        paths, [[0.5, 0.5], [0.7274957073091006, 0.26763071425949514]], rtol=1e-14, atol=0,
    )


def test_histogram_frequencies_include_the_final_edge():
    """A point on the internal edge goes right and the last bin includes its upper edge."""
    grid = np.array([0.0, 0.5, 1.0])
    data = np.array([0.0, 0.5, 0.75, 1.0])
    actual = compute_histogram_data(data, grid, name="volatility")
    expected = pd.Series([0.0, 0.25, 0.75], index=grid, name="volatility")
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


def test_palette_cycles_the_active_colours():
    """A two-colour cycle repeats its first RGB triple for the third series."""
    with mpl.rc_context({"axes.prop_cycle": mpl.cycler(color=["#ff0000", "#0000ff"])}):
        colours = get_n_sns_colors(3)
    np.testing.assert_array_equal(colours, [[1, 0, 0], [0, 0, 1], [1, 0, 0]])
