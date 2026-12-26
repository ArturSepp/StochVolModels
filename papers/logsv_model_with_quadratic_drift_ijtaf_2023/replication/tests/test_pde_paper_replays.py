"""Repository-only regressions for the stochastic-volatility paper PDE replays."""

from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[4]
pytestmark = [
    pytest.mark.repository_only,
    pytest.mark.slow,
    pytest.mark.skipif(not (ROOT / "papers").is_dir(), reason="requires the paper checkout"),
]


def test_btc_final_fit_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        final_fit_density,
    )

    result = final_fit_density.replay()
    assert result["quote_count"] == 49
    assert result["reference_objective"] == pytest.approx(0.000496641409, abs=2e-8)
    assert result["density_objective"] == pytest.approx(0.0004732673, abs=2e-8)
    assert result["params"]["sigma0"] == pytest.approx(0.8616628659443291, abs=1e-14, rel=0)
    assert [len(row["strikes"]) for row in result["slices"]] == [12, 13, 15, 9]
    assert np.isfinite(result["peak_negative_mass"])


def test_ijtaf_observables(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        figure_density as figures,
    )
    from stochvolmodels.pde_solvers import Grid1D

    axis = Grid1D([0.0, 1.0, 3.0])
    # Control cells have widths 0.5, 1.5, 1.0. Both histogram tails retain mass.
    actual = figures.histogram_probabilities(axis, [0.2, 0.4, 0.3], [0.25, 1.25, 2.5])
    np.testing.assert_allclose(actual, [0.05, 0.35, 0.45, 0.15])
    # Unequal time steps and a jump in eta distinguish integral and discrete means.
    actual = figures.annualized_variance(
        np.array([0.0, 0.25, 1.0]), np.array([1.0, 3.0, 9.0]), np.array([2.0, 0.5])
    )
    np.testing.assert_allclose(actual, [4.0, 8.0, 3.125])


def test_ijtaf_figure3_paper_fixings(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.theory import (
        moments_vol_qvar as paper,
    )
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        figure_density as figures,
    )

    # Drive the unmodified paper plotting routine with known positive volatility paths.
    times = np.linspace(0, 2, 8)
    paths = np.random.default_rng(37).uniform(0.2, 2, (len(times), 7))
    cases = list(figures.figure3_cases().items())[:2]
    monkeypatch.setattr(paper.LogSVPricer, "simulate_vol_paths", lambda *a, **kw: (paths, times))
    fig, ax = plt.subplots()
    try:
        paper.plot_qvar_vs_mc(dict(cases), is_vol=False, nb_path=7, grid_step=2, ax=ax)
        marker, _, (bars,) = ax.containers[0].lines
        means, se = figures.mc_fixings(paths, set(range(0, len(times), 2)))
        np.testing.assert_allclose(marker.get_xdata(), times[::2])
        np.testing.assert_allclose(marker.get_ydata(), means)
        np.testing.assert_allclose(np.asarray(bars.get_segments())[:, 1, 1], means + 3.92 * se)
    finally:
        plt.close(fig)


def test_ijtaf_figure6_terminal_marginals(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        figure_density as figures,
    )

    report = figures.figure6_comparison()
    figures.verify_figure6(report)
    assert set(report["panels"]) == {"log_return", "terminal_volatility"}
    for row in report["panels"].values():
        assert len(row["edges"]) == 200 and len(row["mc"]) == 201
        np.testing.assert_allclose(np.sum(row["fine"]), 1.0, rtol=0, atol=1e-10)


def test_ijtaf_figure3_expected_variance(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        figure_density as figures,
    )

    report = figures.figure3_comparison()
    figures.verify_figure3(report)
    assert [(c["sigma0"], c["kappa2"]) for c in report["cases"]] == [
        (s, k) for s in (1.5, 0.5) for k in (0, 4, 8)
    ]
    for case in report["cases"]:
        assert len(case["ode"]) == len(case["curve_times"]) == 1442
        assert case["grid_indices"] == [*range(0, 1442, 15), 1441]
        np.testing.assert_allclose([case["times"][0], case["times"][-1]], [0.0, 2.0])


def test_review_density_projection_and_objective(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        review_density as review,
    )

    # On a uniform spot grid with equal interior weights, node premiums are quadratic.
    spot = np.linspace(0.5, 1.5, 21)
    weights = np.full(21, 0.05)
    weights[[0, -1]] = 0.025
    strikes = np.array([0.823, 0.98, 1.141, 1.26])
    kinds = np.array(["P", "C", "P", "C"])
    raw, smooth = review._project(spot, weights, strikes, kinds)
    direct = [sum(weights * np.maximum((spot - k) * (1 if side == "C" else -1), 0))
              for k, side in zip(strikes, kinds)]
    np.testing.assert_allclose(raw, direct, rtol=0, atol=1e-15)
    np.testing.assert_allclose(smooth, 0.5 * np.where(kinds == "C", 1.5 - strikes, strikes - 0.5)**2,
                               rtol=0, atol=1e-14)
    bid = [np.array([0.19]), np.full(3, 0.33)]
    ask = [b + 0.02 for b in bid]
    chain = SimpleNamespace(strikes_ttms=[np.ones(1), np.ones(3)], bid_ivs=bid, ask_ivs=ask,
                            get_mid_vols=lambda: [0.5 * (b + a) for b, a in zip(bid, ask)])
    score = review._score([np.array([0.23]), np.full(3, 0.34)], chain)
    assert score["rmse_pp"] == pytest.approx(3.0 / np.sqrt(2))
    assert score["within_bidask_percent"] == 75.0


@pytest.mark.parametrize("case", ["SPXW", "GLD", "TLT", "TLT+"])
def test_local_review_fixed_parameters(monkeypatch, case):
    review_root = ROOT / "papers" / "robust_volatility_models_2026" / "replication"
    manifest = (
        review_root / "calibration_positive_skew_20261031" / "BUNDLE_MANIFEST.json"
        if case == "TLT+"
        else review_root / "calibration_pde_20261029" / "runtime_provenance.json"
    )
    if not manifest.is_file():
        pytest.skip("requires the local review's frozen surfaces")
    monkeypatch.syspath_prepend(str(ROOT))
    from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
        review_density as review,
    )

    report = review.replay(review_root, case)
    count = review.CASES[case][2]
    assert len(report["quotes"]) == count == report["comparison"]["within_review_limits"]
    assert abs(report["reference_score"]["rmse_pp"] - report["density_score"]["rmse_pp"]) < 0.005
    assert all(q["objective_weight"] > 0 for q in report["quotes"])
    assert sum(q["objective_weight"] for q in report["quotes"]) == pytest.approx(1)
