"""Source-only checks of the monthly sign table using synthetic observations."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE = "papers.robust_volatility_models_2026.replication.skew_panel_20261220.cboe_panel"
pytestmark = pytest.mark.repository_only


@pytest.fixture(scope="module")
def panel():
    path = Path(__file__).resolve().parents[3].joinpath(*MODULE.split(".")).with_suffix(".py")
    if not path.is_file():
        pytest.skip("paper replication needs the source checkout")
    return import_module(MODULE)


def example(panel):
    """One observation per direct root plus rows which must never enter a denominator."""
    direct, stocks = [], []
    for group, asset, series, root in panel.SERIES:
        row = dict(symbol=root, date="2024-01-31", beta=0.5, low=0.1, high=0.9)
        row.update(dict.fromkeys(panel.SKEWS, 1.0))
        if group == "C":
            stocks.append(row)
        else:
            row.update(index=series, reference=asset, proxy=False, slope_label="2024-01-31")
            if group == "B":
                row.update(slope_label="2024-01-30", timestamp="2024-01-31 08:00:00+00:00")
            direct.append(row)
    direct.append(dict(direct[1], proxy=True, symbol="IWM"))
    stocks.extend(dict(stocks[0], symbol=s) for s in ("AAPL", "AMZN", "IBM", "GS", "GOOG"))
    return pd.DataFrame(direct), pd.DataFrame(stocks)


def test_signs_and_own_history(panel):
    indices, stocks = example(panel)
    first = stocks.iloc[0].to_dict()
    stocks = pd.concat(
        [
            stocks,
            pd.DataFrame(
                [
                    dict(first, date="2024-02-29", low=0.0),
                    dict(first, date="2024-03-28", skew4_pp=0.0),
                    dict(first, date="2024-04-30", low=-0.5, beta=0.0),
                    dict(first, date="2024-05-31", skew2_pp=np.nan),
                    dict(first, date="2024-06-28", beta=np.nan, low=np.nan, high=np.nan),
                ]
            ),
        ],
        ignore_index=True,
    )
    monthly = panel.observations(indices, stocks)
    table = panel.summarize(monthly)
    assert len(table) == 19 and table.N.sum() == 22
    assert table.groupby("panel").size().to_dict() == {"A": 12, "B": 2, "C": 5}
    assert set(table.loc[table.panel.eq("C"), "asset"]) == {"AMD", "META", "MSFT", "NVDA", "TSLA"}
    assert table.loc[table.asset.eq("AAPL"), "iv_series"].item() == "VXAPL"
    stock = table.loc[table.asset.eq("AMD")].iloc[0]
    assert (stock.first_month, stock.last_month, stock.N) == ("2024-01", "2024-04", 4)
    assert (stock.beta_positive_n, stock.skew_positive_n) == (3, 3)
    assert (stock.both_positive_n, stock.strict_positive_n) == (2, 1)
    assert "AMD & ATM IV & 01/24--04/24 & 4 & 3 (75.0) & 3 (75.0) & 2 (50.0) & 1 (25.0)" in (
        panel.render(table)
    )


@pytest.mark.parametrize("error", ["duplicate", "proxy", "close", "hour", "empty", "band"])
def test_reject_invalid_observations(panel, error):
    indices, stocks = example(panel)
    if error == "duplicate":
        stocks.loc[len(stocks)] = dict(stocks.iloc[0], date="2024-01-30")
    elif error == "proxy":
        indices = indices[indices.symbol.ne("RUTW")]
    elif error == "close":
        indices.loc[indices.symbol.eq("BTC"), "slope_label"] = "2024-01-31"
    elif error == "hour":
        indices.loc[indices.symbol.eq("ETH"), "timestamp"] = "2024-01-31 09:00:00+00:00"
    elif error == "empty":
        stocks.loc[stocks.symbol.eq("TSLA"), "skew1_pp"] = np.nan
    else:
        stocks.loc[stocks.symbol.eq("NVDA"), "low"] = 1.5
    with pytest.raises(ValueError):
        panel.observations(indices, stocks)


def test_check_uses_independent_table(panel, tmp_path):
    tex = panel.render(panel.summarize(panel.observations(*example(panel))))
    path = tmp_path / "paper.tex"
    path.write_text("before\n" + tex + "\nafter", encoding="utf-8")
    panel.check_manuscript(tex, path)
    stale = tex.replace("1 (100.0)", "0 (0.0)", 1)
    path.write_text(stale, encoding="utf-8")
    with pytest.raises(ValueError, match="tab:cboe-panel"):
        panel.check_manuscript(tex, path)
    assert path.read_text(encoding="utf-8") == stale


def test_frozen_class_is_a_check_on_strict_only(panel):
    indices, stocks = example(panel)
    stocks["class"] = "positive"
    stocks.loc[0, "low"] = 0
    with pytest.raises(ValueError, match="Strict"):
        panel.observations(indices, stocks)
    stocks.loc[0, "class"] = "mixed"
    monthly = panel.observations(indices, stocks)
    amd = monthly.loc[monthly.asset.eq("AMD")].iloc[0]
    assert amd.both_positive and not amd.strict_positive


def test_missing_month_end_does_not_use_an_earlier_slope(panel):
    pytest.importorskip("pyarrow")
    scan = import_module(panel.__package__ + ".scan")
    dates = pd.date_range("2016-01-01", "2026-10-28", freq="B")
    daily = pd.DataFrame({"beta": 1.0, "low": 0.5, "high": 1.5}, index=dates)
    daily.iloc[-1] = np.nan
    months = scan.month_ends("ATM IV", daily)
    assert months.index[-1] == dates[-1]
    row = scan.observe("AMD", "ATM IV", dates[-1], months.iloc[-1], pd.DataFrame(), 0.03)
    assert row["class"] == "unavailable" and pd.isna(row["beta"])
