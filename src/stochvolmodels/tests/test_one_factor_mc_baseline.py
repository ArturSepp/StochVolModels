"""Lock the pre-MC one-factor simulation conventions and reference contracts."""

import numpy as np
import pytest

from stochvolmodels.models.heston import HestonModel, HestonParams
from stochvolmodels.models.heston.kernels import _qe_m_step, _simulate_heston_with_increments
from stochvolmodels.models.logsv import LogSvModel
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.logsv.simulation import (
    get_randoms_for_chain_valuation,
    simulate_logsv_x_vol_terminal,
)
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer
from stochvolmodels.tests import _one_factor_mc_cases as cases

SCHEMES = {
    "euler": "heston_euler_variance_floor_1e-4_left_qvar_v1",
    "qe_m": "heston_qe_m_trapezoidal_qvar_v1",
    "logsv": "logsv_explicit_log_euler_trapezoidal_qvar_v1",
}
CONVENTIONS = {
    "euler": "scaled_Brownian_increments",
    "qe_m": "standard_normals",
    "logsv": "unscaled_standard_normals_kernel_scales_sqrt_dt",
}
LOG_RETURN = "log_zero_drift_return"
AREA = "quadratic_variance"


def _params(scheme, deterministic):
    """Keep the non-flat mean and turn off only the factor shocks."""
    if scheme == "logsv":
        return LogSvParams(
            sigma0=0.26, theta=0.2, kappa1=1.25, kappa2=3.0,
            beta=0.0 if deterministic else -0.55, volvol=0.0 if deterministic else 0.9,
        )
    return HestonParams(
        v0=0.04, theta=0.025, kappa=1.5, rho=-0.6, volvol=0.0 if deterministic else 0.85,
    )


def _check(actual, expected):
    """Disallow broadcasting and nonfinite values even for deterministic paths."""
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12, equal_nan=False)


def test_interval_draws():
    """Pin the complete unscaled stream and the LogSV helper's two matrix boundaries."""
    normals = np.asarray(cases.NORMALS)
    rng = np.random.RandomState(cases.SEED)
    local = rng.standard_normal(normals.shape)
    # RandomState's Gaussian transform can differ by two ULPs across math libraries.
    # The helper must still reproduce the local draw stream bit for bit.
    np.testing.assert_array_max_ulp(local, normals, maxulp=2)
    first, second, dts = get_randoms_for_chain_valuation(
        np.array(cases.TIMES[1:]), nb_path=cases.N_PATHS,
        nb_steps_per_year=cases.STEPS_PER_YEAR, seed=cases.SEED,
    )
    assert tuple(dts) == cases.DTS
    assert tuple(z.shape for z in first) == ((2, 3), (3, 3))
    assert tuple(z.shape for z in second) == ((2, 3), (3, 3))
    np.testing.assert_array_equal(np.vstack((first[0], second[0], first[1], second[1])), local)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("deterministic", [False, True], ids=["stochastic", "zero-noise"])
def test_seeded_observations(scheme, deterministic):
    """Reproduce adapter values and metadata on both sides of an interval boundary."""
    p = _params(scheme, deterministic)
    logsv = scheme == "logsv"
    model = LogSvModel(p) if logsv else HestonModel(p)
    options = {} if logsv else {"mc_scheme": scheme}
    path = model.simulate_paths(
        measure="Q_MMA", observation_times=np.array(cases.TIMES), spot0=cases.SPOT,
        n_paths=cases.N_PATHS, steps_per_year=cases.STEPS_PER_YEAR, seed=cases.SEED, **options,
    )
    assert path.sampling_measure == path.target_measure == "Q_MMA"
    assert path.numeraire == "money_market_account"
    assert path.scheme == SCHEMES[scheme]
    assert path.asset_ids == ("zero_drift_price",)
    assert path.assets.shape == (3, 3, 1)
    np.testing.assert_array_equal(path.observation_times, cases.TIMES)
    assert path.diagnostics["failed_path_count"] == path.diagnostics["qvar_decrease_count"] == 0
    meta = path.provenance
    assert meta["seed"] == cases.SEED
    assert meta["steps_per_year"] == cases.STEPS_PER_YEAR
    assert meta["interval_step_counts"] == cases.COUNTS
    assert meta["interval_dts"] == cases.DTS
    assert meta["observation_partition_dependent"] is True
    assert (meta["generator"], meta["bit_generator"]) == ("numpy.random.RandomState", "MT19937")
    assert meta["normal_convention"] == CONVENTIONS[scheme]
    assert meta["draw_ordering"] == (
        "per_step_variance_then_orthogonal_spot" if scheme == "qe_m"
        else "per_interval_W0_matrix_then_W1_matrix_row_major"
    )
    units = {
        LOG_RETURN: "log return", "sigma": "annualized volatility", AREA: "integrated variance",
    }
    if logsv:
        assert meta["kernel"] == "simulate_logsv_x_vol_terminal"
        assert meta["vol_backbone_eta"] == 1.0
    else:
        units["variance"] = "annualized variance"
        assert meta["variance_floor"] == (0.0 if scheme == "qe_m" else 1e-4)
    assert set(path.states) == set(units)
    assert path.state_units == units

    # The fixture is ordered by observation, state and path. ModelPaths is path first.
    x, native, area = np.asarray(cases.PATHS[scheme, deterministic]).transpose(1, 2, 0)
    returns = np.column_stack((np.zeros(3), x))
    levels = np.column_stack((np.full(3, p.sigma0 if logsv else p.v0), native))
    _check(path.states[LOG_RETURN], returns)
    _check(path.states[AREA], np.column_stack((np.zeros(3), area)))
    _check(path.states["sigma"], levels if logsv else np.sqrt(levels))
    if not logsv:
        _check(path.states["variance"], levels)
    _check(path.assets[:, :, 0], cases.SPOT * np.exp(returns))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("deterministic", [False, True], ids=["stochastic", "zero-noise"])
def test_supplied_increments(scheme, deterministic):
    """Bypass the path adapters and their grid and random helpers for a second replay."""
    p = _params(scheme, deterministic)
    x, area = np.zeros(3), np.zeros(3)
    state = np.full(3, p.sigma0 if scheme == "logsv" else p.v0)
    # Replay the frozen inputs themselves, independently of the local normal transform.
    offset = 0
    for j, (count, dt) in enumerate(zip(cases.COUNTS, cases.DTS, strict=True)):
        rows = np.asarray(cases.NORMALS[offset:offset + 2 * count])
        assert rows.shape == (2 * count, cases.N_PATHS)
        offset += len(rows)
        if scheme == "qe_m":
            for zv, zs in rows.reshape(count, 2, 3):
                _qe_m_step(x, state, area, p.theta, p.kappa, p.rho, p.volvol, dt, zv, zs)
        elif scheme == "euler":
            w0, w1 = np.sqrt(dt) * rows.reshape(2, count, 3)
            x, state, area = _simulate_heston_with_increments(
                x, state, area, p.theta, p.kappa, p.rho, p.volvol, dt, w0, w1,
            )
        else:
            # The explicit LogSV kernel applies sqrt(dt) internally.
            z0, z1 = rows.reshape(2, count, 3)
            x, state, area = simulate_logsv_x_vol_terminal(
                ttm=cases.TIMES[j + 1] - cases.TIMES[j], x0=x, sigma0=state, qvar0=area,
                theta=p.theta, kappa1=p.kappa1, kappa2=p.kappa2, beta=p.beta, volvol=p.volvol,
                nb_path=3, nb_steps_per_year=cases.STEPS_PER_YEAR, W0=z0, W1=z1, dt=dt,
            )
        _check((x, state, area), cases.PATHS[scheme, deterministic][j])
    assert offset == len(cases.NORMALS)


def test_qe_m_mixed_branches():
    """Check the exact zero atom, positive mixture tail and quadratic update together."""
    x, v, area = np.array(cases.QE_INITIAL)
    zv, zs = np.array(cases.QE_NORMALS)
    p = _params("qe_m", False)
    _qe_m_step(x, v, area, p.theta, p.kappa, p.rho, p.volvol, 0.125, zv, zs)
    assert v[0] == 0.0
    assert np.all(v[1:] > 0)
    _check((x, v, area), cases.QE_EXPECTED)


def test_reference_panel():
    """Require both skew directions and a complete set of model inputs."""
    names = {"Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves"}
    assert len(cases.REFERENCE_CASES) == 14
    assert {(c.contract, c.model) for c in cases.REFERENCE_CASES} == {
        (contract, name) for contract in (cases.GLD, cases.SPXW) for name in names
    }
    assert cases.GLD.side == "C" and cases.GLD.strike > 1
    assert cases.SPXW.side == "P" and cases.SPXW.strike < 1


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", cases.REFERENCE_CASES, ids=lambda c: f"{c.contract.market.split()[0]}-{c.model}",
)
def test_reference_iv(case):
    """Cross-check frozen analytical and PDE IVs without importing the study or its files."""
    c = case.contract
    _, vols = OneFactorSVPricer().price_slice(
        case.params, c.ttm, 1.0, np.array([c.strike]), np.array([c.side]),
    )
    assert abs(vols[0] - case.reference_iv) * 100 < 0.005
