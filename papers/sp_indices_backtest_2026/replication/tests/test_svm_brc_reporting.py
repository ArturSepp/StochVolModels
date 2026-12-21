import numpy as np
import pandas as pd
import pytest

from svm_brc_reports import (
    benchmark_intervals,
    dealer_comparison,
    noise_adjustment,
    tracking,
)


def test_daily_fee_compounded_across_missing_benchmark_quotes():
    dates = pd.to_datetime(
        ["2024-08-29", "2024-08-30", "2024-09-02", "2024-09-03", "2024-09-04"]
    )
    nav = np.array([98.0, 100.0, 101.0, 99.0, 103.0])
    frame = pd.DataFrame(
        dict(
            nav=nav,
            contractual_nav=nav,
            lines=12,
            cumulative_coupon=0.0,
            cumulative_redemption_pnl=nav - 100,
        ),
        index=dates,
    )
    benchmark = pd.Series([999.0, 100.0, np.nan, 101.0, 103.0], index=dates)
    matched = benchmark_intervals(frame, benchmark)
    assert len(matched) == 2
    row = matched.iloc[0]
    assert row.previous_day == dates[1] and row.joint_days == 2
    assert row.proxy_net_return == pytest.approx(
        (1.01 - 0.03 / 365) * (99 / 101 - 0.01 / 365) - 1
    )
    assert row.sspa_return == pytest.approx(0.01)
    assert row.redemption_contribution == pytest.approx(-0.01)
    assert tracking(matched)["eligible_one_session_intervals"] == 1
    frame.loc[dates[2], "nav"] = np.nan
    gap = benchmark_intervals(frame, benchmark).iloc[0]
    assert not gap.priced and pd.isna(gap.proxy_net_return)
    frame.loc[dates[3], "lines"] = 11
    assert (
        tracking(benchmark_intervals(frame, benchmark))[
            "eligible_one_session_intervals"
        ]
        == 0
    )


def test_independent_seed_revalues_only_existing_units():
    held = pd.DataFrame(
        [
            dict(
                day="2025-06-30",
                label="medium_70",
                issue=i,
                payment=p,
                units=u,
                redemption_pv=0.85,
            )
            for i, p, u in [
                ("2025-05-30", "2026-05-29", 4.0),
                ("2025-06-30", "2026-06-30", 8.0),
                ("2024-06-28", "2025-06-30", 16.0),
            ]
        ]
    )
    alt = [
        dict(label="medium_70", issue=i, status="ok", redemption=0.86)
        for i in held.issue
    ]
    assert noise_adjustment(held, alt)["medium_70"] == pytest.approx(0.04)
    alt[0]["status"] = "tolerance_exhausted"
    assert np.isnan(noise_adjustment(held, alt)["medium_70"])


def test_dealer_quotes_require_same_terms(tmp_path):
    contract = dict(
        day="2024-10-31", label="maturity_70", fixing="2025-10-31", payment="2025-10-31"
    )
    issues = pd.DataFrame([{**contract, "issued": True, "coupon": 0.10}])
    quote = dict(
        **contract,
        basket="SPX/SX5E/NKY",
        currency="USD",
        strike=1.0,
        barrier=0.70,
        monitoring="maturity",
        coupon_timing="maturity",
        dealer_coupon=0.11,
    )
    path = tmp_path / "quotes.csv"
    pd.DataFrame(
        [quote, {**quote, "monitoring": "continuous"}, {**quote, "currency": "CHF"}]
    ).to_csv(path, index=False)
    compared = dealer_comparison(path, issues)
    assert compared.dealer_less_model.iloc[0] == pytest.approx(0.01)
    assert compared.dealer_less_model.iloc[1:].isna().all()


def test_qis_tracking_error_uses_only_consecutive_certified_pairs():
    dates = pd.bdate_range("2025-02-03", periods=6)
    nav = np.array([100.0, 102.0, 101.0, 103.0, 102.0, 105.0])
    frame = pd.DataFrame(
        dict(
            nav=nav,
            contractual_nav=nav,
            lines=[12, 12, 12, 11, 12, 12],
            cumulative_redemption_pnl=nav - 100,
            cumulative_coupon=0.0,
        ),
        index=dates,
    )
    index = pd.Series([100.0, 101.0, 100.0, 103.0, 104.0, 104.5], index=dates)
    matched = benchmark_intervals(frame, index)
    measured = tracking(matched)
    full = matched.loc[matched.twelve_lines, "active_return"].to_numpy()
    assert measured["tracking_error"] == pytest.approx(
        np.std(full, ddof=1) * np.sqrt(252)
    )
    assert measured["tracking_error_including_uninvested_cash"] == pytest.approx(
        matched.active_return.std() * np.sqrt(252)
    )
