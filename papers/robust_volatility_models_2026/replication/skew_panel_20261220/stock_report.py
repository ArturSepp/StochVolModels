"""Report the stock LogSV fits, with contract-level diagnostics and exact error decomposition."""

from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ..one_factor_sv import study as core
from ..calibration_panel_20261217 import design, study
from . import atm30, stock_history as hist
from .stock_calibration import MODES

LABELS = {"historical": "Historical pair", "equal_split": "Equal split"}
NAVY = "#14324a"
TEAL = "#00766d"
OCHRE = "#c36126"
BAND = "#c4d5e3"


def collect(folder):
    summary, expiry, contracts = [], [], []
    for symbol, day in hist.DATES.items():
        hpath = folder / f"{symbol}_history.json"
        h = core.read(hpath)
        assert h["end"] < day and h["date"] == day
        assert h["hashes"]["daily_detail.csv"] == hist.physical.sha(atm30.OUT / "daily_detail.csv")
        assert all(a["success"] for a in h["runs"])
        row = (
            pd.read_csv(atm30.OUT / "joint_positive_dates.csv")
            .set_index(["symbol", "date"])
            .loc[(symbol, day)]
        )
        assert row.interpolated_class == "positive"
        s = core.surface(hist.OUT, symbol)
        q = s.selected.copy()
        q["date"] = day
        q["days"] = q.ttm * 365
        q["log_moneyness_pct"] = 100 * np.log(q.strike / q.forward_price)
        q["iv_unit"] = "decimal"
        hp = h["parameters"]
        for mode in MODES:
            r = core.read(folder / f"{symbol}_{mode}.json")
            assert r["status"] == "validated" and r["date"] == day and r["symbol"] == symbol
            assert r["history_sha"] == hist.physical.sha(hpath)
            assert r["quotes_sha"] == hist.physical.sha(hist.OUT / "quotes.csv")
            assert max(r[k] for k in study.GAPS) < design.TOL
            assert len(r["iv"]) == len(q)
            runs = r["attempts"][0]["runs"]
            assert len(runs) == 3 and all(a["success"] for a in runs)
            p = r["parameters"]
            assert p["beta"] <= p["kappa2"]
            if mode == "historical":
                assert [p[k] for k in ("kappa1", "kappa2")] == [hp[k] for k in ("kappa1", "kappa2")]
            np.testing.assert_allclose(p["kappa1"] + hp["theta"] * p["kappa2"], hp["kappa"])
            q[mode + "_iv"] = r["iv"]
            q[mode + "_pde_iv"] = r["reference_iv"]
            q[mode + "_price"] = np.array(r["prices"]) * q.forward_price
            err = 100 * (q[mode + "_iv"] - q.mid_iv)
            hit = q[mode + "_iv"].between(q.bid_iv, q.ask_iv)
            total = q.weight @ err**2
            np.testing.assert_allclose(np.sqrt(total), r["rmse_pp"])
            np.testing.assert_allclose(np.sqrt(q.weight @ (err / q.mid_iv) ** 2), r["relative_pct"])
            np.testing.assert_allclose(100 * (q.weight @ hit), r["coverage_pct"])
            assert hit.sum() == r["inside"]
            gap = 100 * (q[mode + "_iv"] - q[mode + "_pde_iv"]).abs().max()
            np.testing.assert_allclose(gap, r["reference_gap_pp"], atol=1e-12)
            level, shape = 0.0, 0.0
            for i, (t, g) in enumerate(q.groupby("ttm")):
                w = g.weight / g.weight.sum()
                e = err.loc[g.index]
                bias = w @ e
                demeaned = w @ (e - bias) ** 2
                level += g.weight.sum() * bias**2
                shape += g.weight.sum() * demeaned
                atm = g.loc[g.log_moneyness_pct.abs().idxmin()]
                deltas = []
                for side in ("C", "P"):
                    part = g.loc[g.optiontype == side]
                    deltas.append(part.loc[(part.delta.abs() - 0.25).abs().idxmin(), "delta"])
                expiry.append(
                    dict(
                        symbol=symbol,
                        date=day,
                        mode=mode,
                        days=t * 365,
                        quotes=len(g),
                        rmse_pp=np.sqrt(w @ e**2),
                        bias_pp=bias,
                        within_expiry_rmse_pp=np.sqrt(demeaned),
                        coverage_pct=100 * (w @ hit.loc[g.index]),
                        near_atm_market_pct=100 * atm.mid_iv,
                        near_atm_model_pct=100 * atm[mode + "_iv"],
                        market_skew_pp=r["skew_pp"][i],
                        model_skew_pp=r["fitted_skew_pp"][i],
                        call_delta=deltas[0],
                        put_delta=deltas[1],
                    )
                )
            np.testing.assert_allclose(total, level + shape, atol=1e-12)
            summary.append(
                dict(
                    symbol=symbol,
                    date=day,
                    mode=mode,
                    history_start=h["start"],
                    history_end=h["end"],
                    returns=h["n"],
                    atm_obs=h["index_n"],
                    rv_obs=h["rv_n"],
                    theta_P=hp["theta"],
                    kappa1_P=hp["kappa1"],
                    kappa2_P=hp["kappa2"],
                    speed_P=hp["kappa"],
                    half_life_sessions=h["half_life_sessions"],
                    rho_P=hp["rho"],
                    kappa1_Q=p["kappa1"],
                    kappa2_Q=p["kappa2"],
                    sigma0=p["sigma0"],
                    theta_Q=p["theta"],
                    beta_Q=p["beta"],
                    epsilon_Q=p["volvol"],
                    v_Q=r["total_volvol"],
                    rho_Q=r["rho"],
                    speed_Q=p["kappa1"] + p["theta"] * p["kappa2"],
                    **{key: r[key] for key in (*core.METRICS, "quotes", "inside", *study.GAPS)},
                    level_mse_pct=100 * level / total,
                    within_expiry_rmse_pp=np.sqrt(shape),
                    start_range_pp=np.ptp([a["loss"] for a in runs]),
                    limits=", ".join(r["active_limits"]),
                )
            )
        contracts.append(q)
    summary = pd.DataFrame(summary)
    expiry = pd.DataFrame(expiry)
    contracts = pd.concat(contracts, ignore_index=True)
    for name, data in (
        ("calibrations", summary),
        ("expiry_comparison", expiry),
        ("contracts", contracts),
    ):
        data.to_csv(folder / f"{name}.csv", index=False)
    return summary, expiry, contracts


def plot(folder, expiry, contracts):
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.35), facecolor="white")
    fig.subplots_adjust(top=0.76, bottom=0.136, left=0.057, right=0.988, wspace=0.24, hspace=0.68)
    fig.text(
        0.055, 0.93, "Positive stock skews and quadratic LogSV", size=21, weight="bold", color=NAVY
    )
    fig.text(
        0.055,
        0.885,
        "Implied volatility (%)   ·   OCA closing quotes   ·   Equal expiry weights with vega "
        "weights within each expiry",
        fontsize=11,
        color="#445f72",
    )
    handles = [
        Patch(color=BAND, label="Bid–ask IV"),
        Line2D([], [], ls="", marker="o", color=NAVY, ms=4, label="Market mid"),
        Line2D([], [], color=OCHRE, ls="--", lw=1.9, label="Fixed historical pair"),
        Line2D([], [], color=TEAL, lw=2.1, label="Quadratic, equal split of historical speed"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        bbox_to_anchor=(0.05, 0.869),
        loc="upper left",
        fontsize=10.6,
        columnspacing=2.4,
    )
    for row, (symbol, date) in enumerate(hist.DATES.items()):
        cases = expiry[(expiry.symbol == symbol) & (expiry["mode"] == "equal_split")]
        q = contracts[contracts.market == symbol]
        for i, (_, g) in enumerate(q.groupby("ttm")):
            ax = axes[row, i]
            e = cases.iloc[i]
            x = g.log_moneyness_pct.to_numpy()
            ax.axvline(0, color="#ccd7dd", lw=0.85, ls=":", zorder=0)
            ax.fill_between(x, 100 * g.bid_iv.to_numpy(), 100 * g.ask_iv.to_numpy(), color=BAND)
            ax.plot(x, 100 * g.historical_iv, color=OCHRE, lw=1.9, ls="--")
            ax.plot(x, 100 * g.equal_split_iv, color=TEAL, lw=2.1)
            ax.scatter(
                x, 100 * g.mid_iv, color=NAVY, s=16, edgecolor="white", linewidth=0.45, zorder=5
            )
            title = f"{symbol}    {e.days:.1f} d"
            ax.set_title(title, loc="left", size=12, weight="bold", color=NAVY, pad=8)
            ax.set_title(f"RMSE  {e.rmse_pp:.2f}", loc="right", size=9.6, color=TEAL, pad=9)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xticks([-10, 0, 10])
            ax.set_xlim(-15.8, 15.8)
            ax.margins(y=0.13)
            ax.tick_params(length=0, labelsize=9, pad=4, colors="#475e70")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e9ef", lw=0.8)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_ylabel(
                    pd.Timestamp(date).strftime("%d %b %Y"), size=11, weight="bold", color=NAVY
                )
    fig.text(
        0.523,
        0.061,
        "Log strike relative to forward   ·   100 ln(K/F)",
        ha="center",
        size=11,
        color=NAVY,
    )
    fig.text(
        0.055,
        0.015,
        "Panel RMSE is in volatility points for the equal-split calibration. Vertical scales "
        "vary by expiry. Lines join priced strikes.",
        size=9.4,
        color="#475e70",
    )
    fig.savefig(folder / "stock_logsv.png", dpi=155)
    plt.close(fig)


def report(folder, s, e):
    fixed = s[s["mode"] == "historical"].set_index("symbol")
    alt = s[s["mode"] == "equal_split"].set_index("symbol")
    lines = [
        "# Quadratic LogSV on two positive stock skews",
        "",
        "Both stocks have four positive listed skews and a positive lower slope bound in the "
        "[seven-stock screen](../../stock_atm30.md). The dates were chosen for this property. "
        "The results describe two surfaces and do not estimate average model performance.",
        "",
        "![Four maturities on each stock](stock_logsv.png)",
        "",
        "## Historical estimates",
        "",
        "The filter uses daily split-adjusted log returns and OCA 30-day forward ATM IV through "
        "the preceding close. It treats ATM IV as a noisy proxy for 30-day variance-swap "
        "volatility. Missing observations are omitted from the corresponding measurement "
        "update. A trading year has 252 sessions.",
        "",
        "| Stock | Surface | History through | Returns | ATM | RV | θP | κ₁P | κ₂P | Speed | "
        "Half-life in sessions | ρP |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in fixed.itertuples():
        lines.append(
            f"| {a.Index} | {a.date} | {a.history_end} | {a.returns} | {a.atm_obs} | {a.rv_obs} "
            f"| {100 * a.theta_P:.2f}% | {a.kappa1_P:.3f} | {a.kappa2_P:.3f} | {a.speed_P:.3f} "
            f"| {a.half_life_sessions:.1f} | {a.rho_P:.3f} |"
        )
    if not s.rv_obs.any():
        lines.extend(
            [
                "",
                "The historical series start on 5 January 2016. No intraday realized variance "
                "entered these estimates. This limits comparability with the paper’s "
                "three-input fits. The long-sample correlation and the recent 65-session slope "
                "measure different things.",
            ]
        )
    lines.extend(
        [
            "",
            "## What is fixed",
            "",
            r"The drift is $(\kappa_1+\kappa_2\sigma)(\theta-\sigma)$. The local restoring "
            r"speed at the historical level is $k_P=\kappa_{1P}+\kappa_{2P}\theta_P$. Its local "
            r"half-life is $252\log(2)/k_P$ sessions.",
            "",
            r"The baseline carries both historical coefficients into option pricing. When "
            r"$\kappa_2=0$, the model reduces to linear drift and the martingale restriction "
            r"$\beta\leq\kappa_2$ rules out positive return loading. The linear boundary also "
            r"requires $1.5(\beta^2+\varepsilon^2)<\kappa_1$ for finite stationary variance of "
            r"variance.",
            "",
            r"The quadratic sensitivity sets $\kappa_1=k_P/2$ and $\kappa_2=k_P/(2\theta_P)$ "
            r"before fitting options. These coefficients are an assumption. They preserve the "
            r"speed at $\theta_P$. At the calibrated target $\theta_Q$ the speed can differ. No "
            r"additional option parameters are fitted.",
            "",
            r"Both runs estimate $\sigma_0,\theta_Q,\beta,\varepsilon$ with bounds "
            r"$[0.025,0.80]$, $[0.01,1]$, $[-3,\min(3,\kappa_2)]$ and $[0.20,5]$, subject to "
            r"the moment constraint. Here $v=(\beta^2+\varepsilon^2)^{1/2}$ and $\rho=\beta/v$. "
            r"Each fit uses three starts.",
            "",
            "| Stock | Rule | κ₁ | κ₂ | σ₀ | θQ | β | ε | v | ρQ | Speed at θQ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in s.itertuples():
        lines.append(
            f"| {a.symbol} | {LABELS[a.mode]} | {a.kappa1_Q:.3f} | {a.kappa2_Q:.3f} | "
            f"{100 * a.sigma0:.2f}% | {100 * a.theta_Q:.2f}% | "
            f"{a.beta_Q if abs(a.beta_Q) > 1e-8 else 0:.3f} | {a.epsilon_Q:.3f} | {a.v_Q:.3f} | "
            f"{a.rho_Q if abs(a.rho_Q) > 1e-8 else 0:.3f} | {a.speed_Q:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Fit and diagnostics",
            "",
            "Each expiry receives 25% of the weight. Within an expiry the weight is "
            "proportional to Black vega at the market midpoint. The same weights apply to the "
            "RMSE, the root mean square of the relative errors and bid–ask coverage. A "
            "volatility point is 0.01 in decimal IV. Absolute market forward delta must exceed "
            "0.05.",
            "",
            "| Stock | Rule | RMSE in points | Relative RMSE | Weighted coverage | Inside / "
            "quotes | Level share of MSE | Within-expiry RMSE |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in s.itertuples():
        lines.append(
            f"| {a.symbol} | {LABELS[a.mode]} | {a.rmse_pp:.3f} | {a.relative_pct:.2f}% | "
            f"{a.coverage_pct:.2f}% | {a.inside} / {a.quotes} | {a.level_mse_pct:.1f}% | "
            f"{a.within_expiry_rmse_pp:.3f} |"
        )
    lines.extend(
        [
            "",
            "Subtracting the vega-weighted mean IV error of each expiry isolates the "
            "within-expiry error. The level share is the mean squared expiry bias divided by "
            "total weighted mean squared error. This decomposition does not refit the options.",
            "",
        ]
    )
    lines.extend(
        [
            "The main residual is the volatility term structure. The quadratic sensitivity "
            "improves the within-expiry fit for both names. AMD has a steep drop after the "
            "first maturity and Tesla has a trough near one month. The model underprices the "
            "first expiry and overprices the second on both dates. The change in AMD coverage "
            "also shows why a lower average squared error alone does not establish a good "
            "trading fit.",
            "",
        ]
    )
    for symbol, a in alt.iterrows():
        b = fixed.loc[symbol]
        lines.append(
            f"- **{symbol}**. The equal split reduces RMSE by "
            f"{100 * (1 - a.rmse_pp / b.rmse_pp):.1f}%. Weighted coverage moves from "
            f"{b.coverage_pct:.2f}% to {a.coverage_pct:.2f}%. "
            + (
                "The fitted target hits its 1% floor. Treat it as a binding constraint when "
                "interpreting the fit."
                if a.theta_Q < 0.010001
                else "The quadratic fit has no active box limit."
                if pd.isna(a.limits) or not a.limits
                else str(a.limits)
            )
        )
    lines.extend(
        [
            "",
            "## Per-expiry comparison",
            "",
            "The skew uses the same listed call and put nearest 25 absolute market delta in "
            "every column. Strike asymmetry can produce a nonzero listed difference even with "
            "zero correlation. Bias is model IV minus mid IV averaged by vega. All errors and "
            "skews are in volatility points.",
            "",
            "The longest-dated calls are near 34 delta because of the strike screen. The "
            "separate full-chain interpolation check in the monthly screen confirms a positive "
            "sign for both dates. The magnitudes below refer only to the selected listed strikes.",
            "",
            "| Stock | Days | Quotes | Call Δ | Put Δ | Market skew | Historical skew | "
            "Equal-split skew | Equal-split bias | Equal-split RMSE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, b in zip(
        e[e["mode"] == "historical"].itertuples(),
        e[e["mode"] == "equal_split"].itertuples(),
        strict=True,
    ):
        assert (a.symbol, a.days) == (b.symbol, b.days)
        lines.append(
            f"| {a.symbol} | {a.days:.2f} | {a.quotes} | {a.call_delta:.3f} | {a.put_delta:.3f} "
            f"| {a.market_skew_pp:.2f} | {a.model_skew_pp:.2f} | {b.model_skew_pp:.2f} | "
            f"{b.bias_pp:+.2f} | {b.rmse_pp:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Numerical checks",
            "",
            f"All {s.quotes.sum()} model–contract prices passed capped-payoff Chebyshev "
            "repricing, premium, shape and independent two-mesh PDE checks. The maximum PDE "
            f"discrepancy was {s.reference_gap_pp.max():.3g} volatility points. The largest "
            f"change between optimization and fine grids was {s.optimizer_gap_pp.max():.3g} "
            "points against the 0.005-point threshold. The maximum range of achieved RMSE "
            f"across starts was {s.start_range_pp.max():.3g} points.",
            "",
            "[Fit data](calibrations.csv) · [Expiry data](expiry_comparison.csv) · [Contract "
            "data](contracts.csv) · [Replay instructions](../../stock_atm30.md)",
            "",
        ]
    )
    (folder / "stock_logsv.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rv", action="store_true")
    folder = hist.OUT / ("risklab" if cli.parse_args().rv else "returns_atm")
    summary, expiry, contracts = collect(folder)
    plot(folder, expiry, contracts)
    report(folder, summary, expiry)
    print(
        summary[
            [
                "symbol",
                "mode",
                "rmse_pp",
                "coverage_pct",
                "level_mse_pct",
                "within_expiry_rmse_pp",
                "start_range_pp",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
