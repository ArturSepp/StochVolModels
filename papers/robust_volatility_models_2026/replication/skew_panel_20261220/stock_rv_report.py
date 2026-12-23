"""Compare the five-minute RV refit with the frozen return and ATM-only stock study."""

from __future__ import annotations

from enum import Enum
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from . import atm30, stock_history as hist, stock_realized as rv, stock_report as report
from .stock_bars import DATES, ZONE, months
from .joint_atm30 import SPLITS
from ..one_factor_sv import study as core

OUT = rv.OUT
OLD = hist.OUT / "returns_atm"
NAMES = {"historical": "Estimated pair", "equal_split": "Equal split"}


def read(folder, name):
    return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")


def audit(symbol):
    """Replay from observed trades without previous-tick filling and verify the input files."""
    h = core.read(OUT / f"{symbol}_history.json")
    old = core.read(OLD / f"{symbol}_history.json")
    assert h["rv_used"] and not h["rv_annualized"]
    assert h["date"] == DATES[symbol] and h["end"] < h["date"]
    for k in ("start", "end", "n", "index_n", "mean_return", "index"):
        assert old[k] == h[k]
    for file, digest in h["hashes"].items():
        path = (atm30.OUT if file == "daily_detail.csv" else OUT) / file
        assert hist.physical.sha(path) == digest
    manifest = read(OUT, f"{symbol}_sources").set_index("file")
    daily = read(OUT, f"{symbol}_rv").set_index("date")
    assert daily.index[-1] == h["date"] and daily.index[-2] == h["end"]
    assert daily.used_in_fit.sum() == h["rv_n"] and not daily.used_in_fit.iloc[-1]
    assert len(daily) == h["n"] + 1
    chunks = []
    for _, _, path in months(symbol):
        assert hist.physical.sha(path) == manifest.loc[path.name, "sha256"]
        chunks.append(pd.read_parquet(path))
    assert len(chunks) == len(manifest)
    raw = pd.concat(chunks, ignore_index=True)
    assert len(raw) == manifest.rows.sum()
    # Independent replay using only traded bars, local time and session lengths.
    local = raw.timestamp.dt.tz_convert(ZONE)
    raw["date"] = local.dt.strftime("%Y-%m-%d")
    minute = local.dt.hour * 60 + local.dt.minute - 570
    sample = raw[
        (minute >= 0) & (minute < 5 * raw.date.map(daily.expected)) & (raw["count"] > 0)
    ].copy()
    assert (sample.close > 0).all() and sample.timestamp.is_monotonic_increasing
    first = sample.groupby("date").cumcount().eq(0)
    previous = sample.groupby("date").close.shift().mask(first, sample.open)
    sample["square"] = np.log(sample.close / previous) ** 2
    replay = sample.groupby("date").square.sum().reindex(daily.index)
    np.testing.assert_allclose(replay, daily.rv, rtol=1e-10, atol=1e-15, equal_nan=True)
    pre = daily.iloc[:-1]
    used = pre[pre.used_in_fit]
    assert len(used) > 0 and used.expected.isin([42, 78]).all()
    bars = used.expected.sum()
    # Intraday returns do not span splits. For the close comparison use the same
    # share basis as the split-adjusted daily return history.
    panel = read(atm30.OUT, "daily_detail")
    close = panel.loc[panel.symbol == symbol].set_index("date").spot.reindex(used.index)
    adjusted = used.closing.copy()
    for ex_date, factor in SPLITS.get(symbol, {}).items():
        adjusted.loc[adjusted.index < ex_date] /= factor
    discrepancy = abs(np.log(adjusted / close))
    assert discrepancy.notna().all() and discrepancy.max() < 0.05
    p = h["parameters"]
    return dict(
        symbol=symbol,
        months=len(chunks),
        sessions=h["n"],
        usable=h["rv_n"],
        short_sessions=used.expected.eq(42).sum(),
        intervals=bars,
        zero_trade_bins=int(used.empty_intervals.sum()),
        affected_sessions=int(used.empty_intervals.gt(0).sum()),
        missing_dates=", ".join(pre.index[~pre.used_in_fit]),
        annualized_rms_pct=100 * np.sqrt(252 * used.rv.mean()),
        max_replay_gap=(replay - daily.rv).abs().max(),
        median_close_gap_bp=1e4 * discrepancy.median(),
        max_close_gap_bp=1e4 * discrepancy.max(),
        max_close_gap_date=discrepancy.idxmax(),
        historical_moment_ratio=(1.5 * p["v"] ** 2 / p["kappa1"] if p["kappa2"] == 0 else np.nan),
        nll_spread=np.ptp([x["mean_nll"] for x in h["runs"]]),
        grid_excursion=h["max_grid_excursion"],
    )


def zero_curvature(symbol):
    """Refit the same historical filter at kappa2 = 0 for a likelihood comparison."""
    from scipy.optimize import minimize

    f = hist.physical
    h = core.read(OUT / f"{symbol}_history.json")
    x = np.array(min(h["runs"], key=lambda r: r["mean_nll"])["x"])
    if x[2] == 0:
        return dict(symbol=symbol, linear_kappa1=x[1], log_likelihood_gain=0.0)
    panel = read(atm30.OUT, "daily_detail")
    d = panel[panel.symbol == symbol].set_index("date").loc[: h["end"]]
    vol = read(OUT, f"{symbol}_rv").set_index("date").loc[: h["end"]]
    assert d.index[1:].equals(vol.index)
    ret = np.log(d.spot).diff().iloc[1:].to_numpy() - h["mean_return"]
    logrv = np.log(vol.rv.to_numpy())
    logiv = np.log(d.atm30.iloc[1:].to_numpy())
    scale = np.array([0.2, 5, 5, 1, 1, 2, 1, 1, 0.1])
    nodes, weights = np.polynomial.hermite.hermgauss(7)

    def score(y):
        par = y * scale
        p = f.parameters(par)
        z, g = f.vix_map(p, p["historical_CQ"], 301, 48)
        path, ok = f.filter_path(
            ret, logrv, logiv, par, z, g, nodes * np.sqrt(2), weights / np.sqrt(np.pi), f.DT
        )
        return -path[:, 2].mean() if ok and np.isfinite(path).all() else 1e8

    np.testing.assert_allclose(score(x / scale), -h["mean_score"], rtol=0, atol=1e-10)
    bounds = np.array(f.BOUNDS, dtype=float) / scale[:, None]
    bounds[2] = 0.0
    x[1] += x[2]
    x[2] = 0.0
    result = minimize(
        score,
        x / scale,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 240, "ftol": 3e-11, "gtol": 1e-6, "maxls": 35},
    )
    assert result.success and np.isfinite(result.fun) and result.fun < 1e8
    return dict(
        symbol=symbol,
        linear_kappa1=result.x[1] * scale[1],
        log_likelihood_gain=h["n"] * (result.fun + h["mean_score"]),
    )


def paired():
    summary, expiry, quotes = report.collect(OUT)
    prior = read(OLD, "calibrations")
    old_quotes = read(OLD, "contracts")
    cols = [
        "market",
        "contract",
        "ttm",
        "forward_price",
        "strike",
        "discount",
        "optiontype",
        "bid_iv",
        "ask_iv",
        "mid_iv",
        "delta",
        "vega",
        "weight",
    ]
    pd.testing.assert_frame_equal(quotes[cols], old_quotes[cols], check_exact=True)
    assert (quotes.delta.abs() > 0.05).all()
    np.testing.assert_allclose(quotes.groupby(["market", "ttm"]).weight.sum(), 0.25)
    assert (summary.beta_Q <= summary.kappa2_Q).all()
    linear = summary[summary.kappa2_Q == 0]
    assert (1.5 * linear.v_Q**2 < linear.kappa1_Q).all()
    for frame in (summary, prior):
        for a in frame.itertuples():
            assert a.quotes == (quotes.market == a.symbol).sum()
    comparison = prior.merge(
        summary, on=["symbol", "date", "mode"], suffixes=("_old", "_rv"), validate="one_to_one"
    )
    assert len(comparison) == len(summary) == len(prior)
    for col in ["rmse_pp", "relative_pct", "coverage_pct", "within_expiry_rmse_pp", "speed_P"]:
        comparison[col + "_change"] = comparison[col + "_rv"] - comparison[col + "_old"]
    comparison.to_csv(OUT / "comparison.csv", index=False)
    ekeys = [
        "symbol",
        "date",
        "mode",
        "days",
        "quotes",
        "market_skew_pp",
        "near_atm_market_pct",
        "call_delta",
        "put_delta",
    ]
    by_expiry = read(OLD, "expiry_comparison").merge(
        expiry, on=ekeys, suffixes=("_old", "_rv"), validate="one_to_one"
    )
    assert len(by_expiry) == len(expiry)
    by_expiry.to_csv(OUT / "expiry_changes.csv", index=False)
    return comparison, by_expiry, quotes, old_quotes


def plot(q, old, by_expiry):
    navy, teal, copper, band = report.NAVY, report.TEAL, report.OCHRE, report.BAND
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.35), facecolor="white")
    fig.subplots_adjust(top=0.755, bottom=0.136, left=0.057, right=0.988, wspace=0.24, hspace=0.67)
    fig.text(
        0.05,
        0.927,
        "LogSV fits before and after adding realized variance",
        fontsize=19,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.05,
        0.876,
        (
            "LogSV with the estimated drift coefficients held fixed   /   "
            "Implied volatility in percent"
        ),
        fontsize=11,
        color="#445f72",
    )
    handles = [
        Patch(color=band, label="Bid–ask IV"),
        Line2D([], [], ls="", marker="o", color=navy, ms=4, label="Market mid"),
        Line2D([], [], ls="--", lw=1.9, color=copper, label="Returns and ATM IV"),
        Line2D([], [], lw=2.1, color=teal, label="Returns, ATM IV and realized variance"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.862),
        fontsize=10.6,
        columnspacing=2.5,
    )
    for row, (symbol, day) in enumerate(DATES.items()):
        sub = q[q.market == symbol]
        data = by_expiry[(by_expiry.symbol == symbol) & (by_expiry["mode"] == "historical")]
        for i, (t, g) in enumerate(sub.groupby("ttm")):
            ax = axes[row, i]
            e = data.loc[data.days.eq(365 * t)].iloc[0]
            x = g.log_moneyness_pct.to_numpy()
            ax.axvline(0, color="#ccd7dd", lw=0.9, ls=":", zorder=0)
            ax.fill_between(x, 100 * g.bid_iv.to_numpy(), 100 * g.ask_iv.to_numpy(), color=band)
            ax.plot(x, 100 * old.loc[g.index, "historical_iv"], color=copper, lw=1.9, ls="--")
            ax.plot(x, 100 * g.historical_iv, color=teal, lw=2.1)
            ax.scatter(
                x, 100 * g.mid_iv, color=navy, s=16, edgecolor="white", linewidth=0.45, zorder=5
            )
            ax.set_title(
                f"{symbol}   {e.days:.1f} d",
                loc="left",
                fontsize=12,
                color=navy,
                weight="bold",
                pad=8,
            )
            ax.set_title(
                f"{e.rmse_pp_old:.2f} → {e.rmse_pp_rv:.2f}",
                loc="right",
                fontsize=10,
                color=teal,
                pad=9,
            )
            ax.set_xticks([-10, 0, 10])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xlim(-15.8, 15.8)
            ax.margins(y=0.13)
            ax.tick_params(length=0, labelsize=9, pad=4, colors="#475e70")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e9ef", lw=0.8)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_ylabel(
                    pd.Timestamp(day).strftime("%d %b %Y"), size=11, weight="bold", color=navy
                )
    fig.text(
        0.523,
        0.061,
        "Log strike relative to forward   ·   100 ln(K/F)",
        ha="center",
        size=11,
        color=navy,
    )
    fig.text(
        0.05,
        0.015,
        (
            "Arrows show vega-weighted RMSE before and after adding realized "
            "variance, in volatility points. Vertical scales vary by expiry."
        ),
        size=9.4,
        color="#475e70",
    )
    fig.savefig(OUT / "historical_comparison.png", dpi=150)
    plt.close(fig)


def number(x):
    return f"{x:.3f}" if abs(x) >= 0.0005 else "0"


def write_note(pairs, exp, quality):
    def column(a, attr):
        return f"{getattr(a, attr + '_old'):.3f} → {getattr(a, attr + '_rv'):.3f}"

    amd = exp[(exp.symbol == "AMD") & (exp["mode"] == "historical")].sort_values("days")
    first, last = amd.iloc[0], amd.iloc[-1]
    lines = [
        "# AMD and Tesla with five-minute realized variance",
        "",
        "The historical filter now uses daily stock returns, OCA 30-day ATM IV and ThetaData "
        "intraday realized variance. The previous run used only returns and ATM IV. "
        "Each option date was selected for positive historical dependence and positive skews "
        "at four expiries. These two cases illustrate sensitivity to estimation inputs.",
        "",
        "**AMD.** The slower historical speed makes the model term structure too flat. "
        f"Near the forward, market IV falls from {first.near_atm_market_pct:.2f}% to "
        f"{last.near_atm_market_pct:.2f}% between the first and last expiries. The refit "
        f"with the estimated pair moves from {first.near_atm_model_pct_rv:.2f}% to "
        f"{last.near_atm_model_pct_rv:.2f}%. Both pricing specifications reach the "
        "lower bounds for the target and the independent volatility loading.",
        "",
        "**Tesla.** A small positive estimate of κ₂ allows some positive return loading. "
        "The fit reaches the martingale limit and understates all four positive skews. "
        "The equal split permits a larger loading and lowers the error further, though "
        "the chosen split is an assumption.",
        "",
        "![Fixed-pair option fits](historical_comparison.png)",
        "",
        "## Historical estimates",
        "",
        "Arrows give the previous value followed by the refit. Speed is the local restoring "
        "slope at the historical target. The half-life uses 252 trading sessions per year.",
        "",
        "| Stock | History through | RV days / returns | ATM days | θP | κ₁ | κ₂ | "
        "Speed | Half-life in sessions | ρP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fixed = pairs[pairs["mode"] == "historical"]
    for a in fixed.itertuples():
        lines.append(
            f"| {a.symbol} | {a.history_end_rv} | {a.rv_obs_rv} / {a.returns_rv} | "
            f"{a.atm_obs_rv} | {column(a, 'theta_P')} | {column(a, 'kappa1_P')} | "
            f"{column(a, 'kappa2_P')} | {column(a, 'speed_P')} | "
            f"{a.half_life_sessions_old:.1f} → {a.half_life_sessions_rv:.1f} | "
            f"{column(a, 'rho_P')} |"
        )
    lines.extend(
        [
            "",
            r"The drift is $(\kappa_1+\kappa_2\sigma)(\theta-\sigma)$. The filter estimates "
            r"$k_P=\kappa_{1P}+\kappa_{2P}\theta_P$, with local half-life $252\log(2)/k_P$. "
            "The option calibration carries over both individual drift coefficients. "
            r"When $\kappa_2=0$, the model has linear drift and the martingale restriction "
            r"$\beta\leq\kappa_2$ precludes positive instantaneous return loading.",
            "",
            "The equal-split sensitivity imposes "
            r"$\kappa_1=k_P/2$ and $\kappa_2=k_P/(2\theta_P)$ before fitting each surface. "
            "It keeps the speed at the historical level, with no additional free option parameter. "
            "The speed at the fitted pricing target can differ.",
            "",
            "## Option fit",
            "",
            "Each expiry receives a quarter of the weight, allocated within expiry by Black "
            "vega at the market midpoint. Both calibration and scoring use these weights. "
            "Coverage is the weighted percentage of fitted IVs between bid and ask. "
            "The count of quotes inside is unweighted.",
            "",
            "| Surface | Drift coefficients | RMSE in vol points | Change | Relative RMSE | "
            "Coverage | Inside with RV |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in pairs.itertuples():
        lines.append(
            f"| {a.symbol} {a.date} | {NAMES[a.mode]} | {column(a, 'rmse_pp')} | "
            f"{a.rmse_pp_change:+.3f} | {a.relative_pct_old:.2f}% → {a.relative_pct_rv:.2f}% | "
            f"{a.coverage_pct_old:.2f}% → {a.coverage_pct_rv:.2f}% | "
            f"{a.inside_rv} / {a.quotes_rv} |"
        )
    lines.extend(
        [
            "",
            "![Two drift specifications after adding realized variance](stock_logsv.png)",
            "",
            "## Estimated pricing parameters with RV",
            "",
            r"The four fitted quantities are $\sigma_0,\theta_Q,\beta,\varepsilon$. "
            r"The total volatility of volatility is $v=(\beta^2+\varepsilon^2)^{1/2}$, "
            r"and $\rho_Q=\beta/v$.",
            "",
            "| Stock | Rule | κ₁ | κ₂ | σ₀ | θQ | β | ε | v | ρQ | Binding limits |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for a in pairs.itertuples():
        limits = a.limits_rv or "None"
        lines.append(
            f"| {a.symbol} | {NAMES[a.mode]} | {a.kappa1_Q_rv:.3f} | {a.kappa2_Q_rv:.3f} | "
            f"{a.sigma0_rv:.2%} | {a.theta_Q_rv:.2%} | {number(a.beta_Q_rv)} | "
            f"{a.epsilon_Q_rv:.3f} | {a.v_Q_rv:.3f} | {number(a.rho_Q_rv)} | {limits} |"
        )
    lines.extend(
        [
            "",
            "The baseline and the refit use identical OCA contracts, bid–ask quotes, forwards, "
            "discounts, deltas and weights. Absolute delta must exceed 0.05. The bounds are "
            r"$[0.025,0.80]$ for initial volatility, $[0.01,1]$ for the target, "
            r"$[-3,\min(3,\kappa_2)]$ for $\beta$ and $[0.20,5]$ for $\varepsilon$. "
            "The finite second moment of variance is enforced on pricing parameters.",
            "",
            "## Per-expiry results using the estimated pair",
            "",
            "The skew is call minus put implied volatility on the same listed strikes nearest "
            "25 absolute market delta. The longest calls are near 34 delta. Differences across "
            "unequally spaced strikes can be nonzero even at zero correlation. All skews and "
            "errors in this table are in volatility points.",
            "",
            "| Stock | Days | Quotes | Market skew | Fitted skew | RMSE | Bias with RV |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for v in exp[exp["mode"] == "historical"].itertuples():
        lines.append(
            f"| {v.symbol} | {v.days:.2f} | {v.quotes} | {v.market_skew_pp:.2f} | "
            f"{column(v, 'model_skew_pp')} | {column(v, 'rmse_pp')} | {v.bias_pp_rv:+.2f} |"
        )
    lines.extend(
        [
            "",
            "## Realized variance and quality checks",
            "",
            "The [ThetaData stock OHLC specification]"
            "(https://thetadata.net/docs/operations/stock_history_ohlc.html) dates a bar at "
            "its opening time. The consolidated UTP/CTA feed is sampled from 09:30 New York "
            "time to the scheduled close. Each session starts with the opening trade and then "
            "uses the closing trade of each five-minute bar, giving 78 returns on full days "
            "and 42 on early closes. A bar stamped at the closing time is outside the session.",
            "",
            r"Daily $RV_t=\sum_{i=1}^{n_t}(\log P_{t,i}-\log P_{t,i-1})^2$ enters the filter "
            "in daily decimal units without annualization or an overnight term. The log-RV "
            "observation equation estimates its own offset and noise. Intraday returns do not "
            "cross share splits. A zero-trade interval within a session retains the last price. "
            "A whole unobserved session has no RV update. No price is carried across sessions.",
            "",
            "| Stock | Monthly files | Short days | Zero-trade intervals on usable days | "
            "Missing RV dates | Annualized intraday RMS |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for a in quality.itertuples():
        lines.append(
            f"| {a.symbol} | {a.months} | {a.short_sessions} | {a.zero_trade_bins} | "
            f"{a.missing_dates or 'None'} | {a.annualized_rms_pct:.2f}% |"
        )
    lines.extend(
        [
            "",
            "The estimation sample starts on 5 January 2016 and ends on the previous trading "
            "day. The option date is included in the daily file for filtering only. The field "
            "used_in_fit identifies the RV observations included in estimation.",
            "",
            "Daily returns retain the original split-adjusted end-of-day stock prices. "
            "Intraday RV ends with the final trade inside the last bar. These prices can "
            "differ from the closing print. The largest difference was on 18 December 2020 "
            "for TSLA, with a last five-minute close of 664.99 and an end-of-day price "
            "of 695.00 before subsequent split adjustment. The closing print was not "
            "appended as an extra return.",
            "",
            f"Recomputing RV directly between traded bars agreed within "
            f"{quality.max_replay_gap.max():.2g} daily variance units. Both historical starts "
            "and all three option starts were checked. The largest Chebyshev versus independent "
            f"PDE discrepancy across {pairs.quotes_rv.sum()} model–contract prices was "
            f"{pairs.reference_gap_pp_rv.max():.3g} vol points. The largest change from the "
            f"optimization grid to the fine grid was {pairs.optimizer_gap_pp_rv.max():.3g} "
            "points. The acceptance threshold is 0.005 points.",
            "",
        ]
    )
    for a in quality.itertuples():
        if a.log_likelihood_gain > 0:
            lines.extend(
                [
                    f"With κ₂ fixed at zero and the other historical parameters refitted, "
                    f"{a.symbol} gives κ₁ = {a.linear_kappa1:.4f}. Allowing curvature gains "
                    f"{a.log_likelihood_gain:.5f} total log quasi-likelihood units over the full "
                    "sample. This comparison concerns the historical filter only.",
                    "",
                ]
            )
        if a.historical_moment_ratio >= 1:
            lines.extend(
                [
                    f"For {a.symbol}, the historical linear-boundary estimate gives "
                    rf"$1.5v_P^2/\kappa_{{1P}}={a.historical_moment_ratio:.3f}$. "
                    "A finite stationary second moment of variance requires a ratio below one. "
                    "The historical likelihood is unrestricted in this respect. The option fit "
                    "uses its own volatility of volatility and satisfies the restriction.",
                    "",
                ]
            )
    lines.extend(
        [
            "[Previous analysis](../returns_atm/stock_logsv.md) · [Paired fits](comparison.csv) · "
            "[By expiry](expiry_changes.csv) · [Contracts](contracts.csv) · "
            "[Checks](rv_checks.csv) · "
            "[AMD RV](AMD_rv.csv) · [TSLA RV](TSLA_rv.csv)",
            "",
            "## Replay",
            "",
            "Use the original stock panel, quotes and previous calibration files. The OCA "
            "interpreter fetches only missing raw months. An offline replay can skip that step.",
            "",
            "~~~powershell",
            r"$py = 'C:\Python\StochVolModels312\Scripts\python.exe'",
            r"$oca = 'C:\Python\OptionChainAnalytics312\Scripts\python.exe'",
            "$env:PYTHONPATH = (Resolve-Path src).Path",
            "$m = 'papers.robust_volatility_models_2026.replication.skew_panel_20261220'",
            "$file = 'papers/robust_volatility_models_2026/replication/skew_panel_20261220'",
            '& $oca -B "$file/stock_bars.py" --prompt',
            '& $py -B -m "$m.stock_history" --theta',
            '& $py -B -m "$m.stock_calibration" --theta',
            '& $py -B -m "$m.stock_rv_report"',
            "~~~",
            "",
        ]
    )
    (OUT / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


class Locals(Enum):
    STOCK_RV_REPORT = 1


def run_local(local: Locals):
    if local is not Locals.STOCK_RV_REPORT:
        raise ValueError(f'Unknown local case: {local}')
    quality = pd.DataFrame([audit(s) for s in DATES])
    restricted = pd.DataFrame([zero_curvature(s) for s in DATES])
    quality = quality.merge(restricted, on="symbol", validate="one_to_one")
    quality.to_csv(OUT / "rv_checks.csv", index=False)
    pairs, exp, q, old = paired()
    report.plot(OUT, read(OUT, "expiry_comparison"), q)
    plot(q, old, exp)
    write_note(pairs, exp, quality)
    print(quality.to_string(index=False))
    print(
        pairs[
            [
                "symbol",
                "mode",
                "rmse_pp_old",
                "rmse_pp_rv",
                "coverage_pct_rv",
                "kappa1_Q_rv",
                "kappa2_Q_rv",
                "limits_rv",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == '__main__':
    run_local(local=Locals.STOCK_RV_REPORT)
