"""Point-in-time identities, deterministic pricing noise and masked performance statistics."""

from dataclasses import replace

import numpy as np
import pandas as pd

from accumulator_history_pricing import key_for
from accumulator_history_report import reporting_tables
from funded_accounts import consecutive_returns
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
from stochvolmodels.tests.test_accumulator_pde import contract, flat_market


def test_quote_mark_checkpoint_inputs():
    t = contract(AccumulatorDirection.ACCUMULATOR)
    m = flat_market(0.03)
    s = AccumulatorState.at_issue(t, m.asof)
    f = np.exp(-0.03 * t.payment_times)
    task = ("mark", t, s, m, f, 0.98)
    key = key_for(task, "wheel")
    variants = [
        ("quote", t, s, m, f, None),
        ("mark", replace(t, barrier=t.barrier * 1.01), s, m, f, 0.98),
        ("mark", t, replace(s, history_complete=False), m, f, 0.98),
        ("mark", t, s, replace(m, forward_levels=m.forward_levels * 1.001), f, 0.98),
        ("mark", t, s, m, f * 0.99, 0.98),
        ("mark", t, s, m, f, 0.99),
    ]
    assert key == key_for(task, "wheel") and key != key_for(task, "other wheel")
    assert all(key_for(v, "wheel") != key for v in variants)


def test_qis_masks_and_independent_seed_convention():
    import qis

    dates = pd.bdate_range("2020-01-01", periods=8)
    nav = pd.Series([100, 102, np.nan, 101, 99, 100, 101, 100], index=dates)
    # The strict portfolio skipped issuance and earns zero on its idle slot.
    rows = []
    for policy, levels in (("individual", nav), ("all_three", pd.Series(100.0, index=dates))):
        rows.append(
            pd.DataFrame(
                dict(
                    date=dates,
                    nav=levels.to_numpy(),
                    cash=100.0,
                    composition=policy,
                    live_legs=int(policy == "individual"),
                    funded_legs=int(policy == "individual"),
                    side="accumulator",
                    tier="medium",
                    daily_return=consecutive_returns(levels).to_numpy(),
                )
            )
        )
    tables = reporting_tables({"daily": pd.concat(rows)})
    tracker = tables["composition_tracking"].iloc[0]
    known = np.array([0.02, 99 / 101 - 1, 100 / 99 - 1, 0.01, 100 / 101 - 1])
    assert tracker.paired_returns == len(known)
    np.testing.assert_allclose(tracker.annualized_te, np.std(known, ddof=1) * np.sqrt(252))
    stats = tables["statistics"].query("window=='sample' and composition=='individual'").iloc[0]
    np.testing.assert_allclose(stats.worst_observed_drawdown, 99 / 102 - 1)
    assert stats.priced == 7 and stats.return_pairs == 5
    # Paired independent MC estimates have twice the single-seed noise variance.
    observed = consecutive_returns(nav)
    first = observed + np.random.default_rng(47).normal(0, 0.001, len(dates))
    second = observed + np.random.default_rng(181).normal(0, 0.001, len(dates))
    seed_difference = (first - second).to_frame("a")
    te, _ = qis.compute_te_ir_errors(seed_difference)
    np.testing.assert_allclose(
        te.iloc[0] / np.sqrt(2), np.std(seed_difference.a.dropna(), ddof=1) * np.sqrt(252 / 2)
    )
