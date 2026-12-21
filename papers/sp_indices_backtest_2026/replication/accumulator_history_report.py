"""SAA series, coverage and independent reconstruction of the rolling USD portfolios."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_funding import LEVERAGE
from svm_brc_inputs import file_hash


def reporting_tables(tables):
    import qis

    daily = tables["daily"].copy()
    daily["series"] = daily.side + "_" + daily.tier
    base = daily[daily.composition == "individual"]
    levels = base.pivot(index="date", columns="series", values="nav")
    returns = base.pivot(index="date", columns="series", values="daily_return")
    six = levels.add_suffix("_nav").join(returns.add_suffix("_return"))
    # QIS relative returns require positive endpoints. The ledger preserves a closing deficit.
    qret = qis.to_returns(levels, ffill_nans=False).where(levels.shift().gt(0))
    np.testing.assert_allclose(qret, returns.where(levels.gt(0)), equal_nan=True, atol=2e-14)
    summaries = []
    windows = [
        ("sample", daily.date.min(), daily.date.max()),
        ("covid", "2020-01-31", "2020-03-31"),
        ("equity_rally", "2024-01-31", "2025-01-31"),
    ]
    for (name, composition), part in daily.groupby(["series", "composition"]):
        series = part.set_index("date").sort_index()
        for window, first, last in windows:
            s = series.loc[first:last]
            if s.empty:
                continue
            ok = s.nav.notna()
            # Observed-peak drawdown. Leave unpriced reporting dates missing.
            dd = qis.compute_rolling_drawdowns(s.nav).where(ok)
            fully = s[s.live_legs > 0]
            summaries.append(
                dict(
                    series=name,
                    composition=composition,
                    window=window,
                    sessions=len(s),
                    priced=int(ok.sum()),
                    return_pairs=int(s.daily_return.notna().sum()),
                    first_valued=s.nav.first_valid_index(),
                    first_funded=s.index[s.funded_legs.gt(0)].min(),
                    last_valued=s.nav.last_valid_index(),
                    first_nav=s.nav.dropna().iloc[0] if ok.any() else np.nan,
                    last_nav=s.nav.dropna().iloc[-1] if ok.any() else np.nan,
                    worst_observed_drawdown=dd.min(),
                    trough=dd.idxmin() if ok.any() else pd.NaT,
                    min_live_legs=s.live_legs.min(),
                    max_live_legs=s.live_legs.max(),
                    mean_live_legs=s.live_legs.mean(),
                    live_sessions=len(fully),
                    mean_cash_to_nav=(s.cash / s.nav.where(s.nav > 0)).mean(),
                    first_observed_nav=s.nav.iloc[0],
                    last_observed_nav=s.nav.iloc[-1],
                    endpoint_return=s.nav.iloc[-1] / s.nav.iloc[0] - 1
                    if s.nav.iloc[0] > 0
                    else np.nan,
                )
            )
    strict = daily[daily.composition == "all_three"].pivot(
        index="date", columns="series", values="daily_return"
    )
    diffs = returns - strict
    eligible = diffs.count() >= 2
    metrics = pd.DataFrame(
        {"paired_returns": diffs.count(), "annualized_te": np.nan, "information_ratio": np.nan}
    )
    if eligible.any():
        te, ir = qis.compute_te_ir_errors(diffs.loc[:, eligible])
        metrics.loc[eligible, "annualized_te"] = te
        metrics.loc[eligible, "information_ratio"] = ir
    return dict(
        indices=six.rename_axis("date").reset_index(),
        statistics=pd.DataFrame(summaries),
        composition_tracking=metrics.rename_axis("series").reset_index(),
    )


def grouped(values, keys):
    g = values.groupby(keys)
    return g.sum().where(g.count() == g.size())


def scale_amount(amount, scale):
    return (amount * scale).mask((amount == 0) | (scale == 0), 0.0)


def verify(path: Path):
    manifest = json.loads((path / "run_manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if file_hash(path / name) != digest:
            raise ValueError(f"File hash differs: {name}")
    q = pd.read_csv(path / "issues.csv").sort_values(["issue", "name"])
    marks = pd.read_csv(path / "marks.csv")
    p = pd.read_csv(
        path / "payments.csv",
        dtype={name: float for name in ("known", "known_payment", "expected", "payment")},
    )
    d = pd.read_csv(path / "daily.csv").sort_values("date")
    a = pd.read_csv(path / "allocations.csv")
    totals = grouped(p.expected, p.trade_id)
    np.testing.assert_allclose(p.payment, p.expected, atol=1e-10, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(p.known_payment, p.known, atol=1e-10, rtol=1e-12, equal_nan=True)
    checked = 0
    evidence = []
    first_maturity = q.loc[q.issue.eq(q.issue.min()), "maturity"].max()
    for (side, tier, policy), hist in d.groupby(["side", "tier", "composition"]):
        hist = hist.set_index("date").sort_index()
        balances = np.full(12, 100.0 / 12)
        scales = {}
        for day, qs in q[q.side == side].groupby("issue"):
            slot = int(day[5:7]) - 1
            opening = balances[slot]
            for row in qs.itertuples():
                funded = row.issued and (policy == "individual" or qs.issued.all())
                weight = 0.0
                if funded and not opening <= 0:
                    weight = opening / 3 * LEVERAGE[tier] / row.notional
                scales[row.trade_id] = weight
                cash = totals.get(row.trade_id, 0.0)
                if weight != 0 and cash != 0:
                    balances[slot] += weight * cash
        scale = pd.Series(scales, dtype=float)
        observed = a[(a.side == side) & (a.tier == tier) & (a.composition == policy)].set_index(
            "trade_id"
        )
        expected_notional = scale * q.set_index("trade_id").notional.reindex(scale.index)
        np.testing.assert_allclose(
            observed.issued_notional.sort_index(),
            expected_notional.sort_index(),
            rtol=1e-12,
            atol=1e-10,
            equal_nan=True,
        )
        held = p[p.trade_id.isin(scale.index)]
        cash = grouped(scale_amount(held.expected, held.trade_id.map(scale)), held.payment_date)
        payments = cash.reindex(hist.index, fill_value=0.0).astype(float)
        balance = 100.0 + payments.cumsum(skipna=False)
        part = marks[marks.trade_id.isin(scale.index)]
        pv = grouped(scale_amount(part.value, part.trade_id.map(scale)), part.date).reindex(
            hist.index, fill_value=0.0
        )
        np.testing.assert_allclose(hist.paid, payments, atol=1e-10, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(hist.cash, balance, atol=1e-10, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(hist.nav, balance + pv, atol=1e-10, rtol=1e-12, equal_nan=True)
        for window, start, end in (
            ("sample", manifest["first"], manifest["cutoff"]),
            ("first_vintage_life", manifest["first"], first_maturity),
            ("covid", "2020-01-31", "2020-03-31"),
        ):
            s = hist.loc[start:end]
            if len(s):
                dates = s.index
                error = s.nav - (balance.loc[dates] + pv.loc[dates])
                evidence.append(
                    dict(
                        window=window,
                        side=side,
                        tier=tier,
                        composition=policy,
                        first=dates[0],
                        last=dates[-1],
                        sessions=len(s),
                        priced=int(s.nav.count()),
                        max_abs_nav_error=error.abs().max(),
                        max_abs_cash_error=(s.cash - balance.loc[dates]).abs().max(),
                    )
                )
        prev = hist.nav.shift()
        np.testing.assert_allclose(
            hist.daily_return, (hist.nav - prev) / prev.where(prev > 0), equal_nan=True, atol=2e-14
        )
        checked += len(hist)
    print(
        f"Verified {len(p)} monthly settlements, {len(a)} allocations "
        f"and {checked} portfolio NAV/cash observations.",
        flush=True,
    )
    return pd.DataFrame(evidence)
