"""Offline contracts for the seven-model paper's paired pricing comparison."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr


PANEL = "papers.robust_volatility_models_2026.replication.calibration_panel_20261217"
pytestmark = pytest.mark.repository_only


@pytest.fixture(scope="module")
def study():
    """The wheel does not distribute the paper or its market data."""
    path = Path(__file__).resolve().parents[3].joinpath(*PANEL.split("."), "monte_carlo.py")
    if not path.is_file():
        pytest.skip("the comparison requires a source checkout")
    return import_module(PANEL + ".monte_carlo")


@pytest.fixture
def example(tmp_path, study):
    """Synthetic quotes with a different forward and discount at every expiry."""
    quotes = []
    for j, t in enumerate((.04, .09, .16, .25)):
        f = 100.+j
        for k, cp in ((.96, "P"), (1., "C"), (1.04, "C"), (2., "C")):
            quotes.append(("demo", f"{j}-{k}", t, f, k*f, 1.-.01*j, cp, .19, .21))
    pd.DataFrame(quotes, columns=study.core.COLUMNS).to_csv(tmp_path / "quotes.csv", index=False)
    s = study.core.surface(tmp_path, "demo")
    q = s.selected
    k = (q.strike/q.forward_price).to_numpy()
    sd = .2*np.sqrt(q.ttm.to_numpy())
    d = -np.log(k)/sd + sd/2
    price = q.discount.to_numpy()*(ndtr(d)-k*ndtr(d-sd)+np.where(q.optiontype == "P", k-1, 0))
    return dict(market="demo", model="Gaussian", date="2026-01-01", asset="demo", quotes=12,
                physical={"kappa": 4.}, x=[.2, .2, -.4, .5], rmse_pp=0., grids=[[32, 2.]],
                iv=np.full(12, .2), prices=price)


def test_units_screen_weights_and_group_errors(study, example, monkeypatch, tmp_path):
    """Independent Black prices exercise the whole adapter with known simulation errors."""
    r = example
    shift = np.tile([1.e-5, -2.e-5, 4.e-5], 4)

    def cheb(self, chain, params, *, method, settings):
        assert method == study.SVMethod.CHEBYSHEV and settings.grid.degree == 32
        assert params.kappa == 4.
        return list(np.split(r["prices"], 4))

    def simulate(self, chain, params, *, diagnostics, **kwargs):
        assert kwargs["antithetic"] and kwargs["estimator"] == "conditional" and kwargs["capped"]
        assert kwargs["nb_path"] == 16 and kwargs["refinement"] == 2
        assert params.kappa == 4. and np.all(chain.forwards == 1.)
        diagnostics.update(groups=8, group_size=2, scheme="demo", noninvertible=(),
                           interval_steps=(4, 8, 12, 12))
        return list(np.split(r["prices"]+shift, 4)), [np.full(3, 1.e-5) for _ in range(4)]

    monkeypatch.setattr(study.OneFactorSVPricer, "price_chain", cheb)
    monkeypatch.setattr(study.OneFactorSVPricer, "model_mc_price_chain", simulate)
    row, q = study.compare(tmp_path, r, study.Simulation(paths=16, refinement=2), True)
    assert len(q) == 12 and row["outside_3se"] == 4 and row["groups"] == 8
    np.testing.assert_allclose(q.groupby("ttm").weight.sum(), .25)
    np.testing.assert_allclose(q.error_bp, 1e4*shift)
    np.testing.assert_allclose(q.se_bp, .1)
    assert row["price_rmse_bp"] == pytest.approx(np.sqrt(q.weight @ (1e4*shift)**2))
    assert row["mc_fit_pp"] == pytest.approx(row["iv_rmse_pp"], abs=1e-6)


def test_mismatched_archived_prices_fail_before_sampling(study, example, monkeypatch, tmp_path):
    """A shifted premium cannot be paired with the original archived IV."""
    example["prices"][1] *= .99
    monkeypatch.setattr(study.OneFactorSVPricer, "model_mc_price_chain",
                        lambda *args, **kwargs: pytest.fail("sampled a broken archive"))
    with pytest.raises(ValueError, match="Chebyshev IV replay"):
        study.compare(tmp_path, example, study.Simulation(), False)


def test_changed_quote_file_is_rejected(study, tmp_path):
    (tmp_path / "quotes.csv").write_text("modified", encoding="utf-8")
    study.core.save(tmp_path / "fits.json", dict(delta_min=.05, fingerprint={"quotes.csv": "old"}))
    with pytest.raises(ValueError, match="differs from the calibration"):
        study.load_fits(tmp_path)


def test_equal_surface_aggregation(study):
    """Pool squared discrepancies but take arithmetic means of market-fit scores."""
    rows = pd.DataFrame(dict(
        model=["Linear", "Linear"], market=["a", "b"], quotes=[12, 80],
        bias_bp=[-1., 3.], price_rmse_bp=[3., 4.], rms_se_bp=[4., 3.], outside_3se=[2, 1],
        iv_rmse_pp=[.03, .04], max_abs_iv_pp=[.06, .09], cheb_fit_pp=[.2, .4], mc_fit_pp=[.21, .43],
    ))
    model = study.summarise(rows).iloc[0]
    assert model.quotes == 92 and model.outside_3se == 3 and model.surfaces == 2
    assert model.bias_bp == 1. and model.price_rmse_bp == pytest.approx(np.sqrt(12.5))
    assert model.iv_rmse_pp == pytest.approx(.01*np.sqrt(12.5))
    assert model.cheb_fit_pp == pytest.approx(.3) and model.mc_fit_pp == pytest.approx(.32)
