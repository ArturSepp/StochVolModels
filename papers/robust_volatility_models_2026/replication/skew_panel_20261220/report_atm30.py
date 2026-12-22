"""Generate the local seven-stock comparison note and time-series plot."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from . import atm30 as atm
from .joint_atm30 import CBOE


def chart(dest, symbols):
    df = pd.read_csv(dest / "daily_detail.csv", parse_dates=["date"])
    obs = pd.read_csv(dest / "monthly_detail.csv", parse_dates=["date"])
    ink = "#142D40"
    teal = "#006D76"
    copper = "#C7622D"
    accent = "#8F2251"
    fig, axes = plt.subplots(
        4, 2, figsize=(12.5, 10.3), sharex=True, sharey="row", facecolor="white"
    )
    fig.subplots_adjust(top=0.862, bottom=0.085, left=0.06, right=0.977, hspace=0.52, wspace=0.11)
    fig.text(
        0.06, 0.957, "30-day implied volatility across stocks", size=21, color=ink, weight="bold"
    )
    fig.text(
        0.06,
        0.923,
        "Daily annualised volatility in percent   /   January 2016 to 28 October 2026",
        size=11,
        color="#475E70",
    )
    lines = [
        Line2D([0], [0], color=teal, lw=2, label="OCA forward ATM"),
        Line2D([0], [0], color=copper, lw=2, label="Cboe volatility index"),
        Line2D(
            [0],
            [0],
            marker="o",
            ms=6,
            color=accent,
            linestyle="",
            label="Joint positive month using ATM",
        ),
    ]
    fig.legend(
        handles=lines,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.912),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    for ax, s in zip(axes.ravel(), symbols, strict=False):
        d = df.loc[df.symbol.eq(s)]
        m = obs.loc[obs.symbol.eq(s) & obs["class"].eq("positive")]
        label = s
        if s in CBOE:
            label += f"   /   {CBOE[s]}"
            ax.plot(d.date, d.cboe * 100, color=copper, lw=0.78, alpha=0.92)
        ax.plot(d.date, d.atm30_pct, color=teal, lw=0.78)
        if len(m):
            ax.scatter(
                m.date, m.atm30_pct, s=38, color=accent, edgecolor="white", linewidth=0.7, zorder=4
            )
        ax.set_title(label, loc="left", pad=4, size=10, weight="bold", color=ink)
        ax.set_xlim(pd.Timestamp("2016-01-01"), pd.Timestamp("2026-12-31"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=8.5, color="#BDC8CF", labelcolor="#526779", length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.55, color="#D9E1E4")
    axes[2, 1].tick_params(labelbottom=True)
    fig.text(0.54, 0.181, "Joint positive observations", size=12, color=ink, weight="bold")
    counts = obs.loc[obs["class"].eq("positive")].groupby("symbol").size()
    fig.text(
        0.54, 0.145, "     ".join(f"{s}   {v}" for s, v in counts.items()), size=11, color=accent
    )
    fig.text(0.54, 0.11, "All other stocks had zero qualifying months.", size=10, color="#475E70")
    for ax in axes[:, 0]:
        ax.set_ylim(bottom=0)
    for ax in axes.ravel()[len(symbols) :]:
        ax.set_visible(False)
    fig.text(
        0.06,
        0.032,
        "Blanks indicate unavailable observations. Joint positive requires four positive skews "
        "and a positive lower slope bound.",
        size=9.5,
        color="#475E70",
    )
    fig.savefig(dest / "atm30_stocks.png", dpi=165)
    plt.close(fig)


def note(dest):
    summary = pd.read_csv(dest / "joint_summary.csv")
    comp = pd.read_csv(dest / "cboe_comparison.csv")
    coverage = pd.read_csv(dest / "coverage.csv").set_index("symbol")
    checks = pd.read_csv(dest / "checks.csv")
    common = pd.read_csv(dest / "common_summary.csv")
    hits = pd.read_csv(dest / "joint_positive_dates.csv")
    assert set(summary.symbol) == set(atm.SYMS) == set(coverage.index)
    assert set(comp.symbol) == set(CBOE)
    n = int(comp.monthly_N.sum())
    lines = [
        "# Seven stock histories and four-expiry option skews",
        "",
        f"Of {summary.N.sum()} eligible stock-months, {len(hits)} meet the joint positive "
        "criterion. "
        f"AMD and Tesla account for {hits.symbol.isin(['AMD', 'TSLA']).sum()} and Meta for "
        f"{hits.symbol.eq('META').sum()}. "
        f"On the {common.N.iloc[0]} dates shared by all seven stocks, {common.joint_pos.sum()} "
        f"of {common.N.sum()} stock-months are positive.",
        "",
        "![Forward ATM and Cboe levels](atm30_stocks.png)",
        "",
        "## Monthly results",
        "",
        "A joint positive requires positive call-minus-put skews at all four expiries and a "
        "positive lower 95% bound for the slope of ATM volatility changes on stock returns. A "
        "joint negative requires all four skews and the upper bound to be negative. Mixed "
        "includes all other eligible observations. Missing observations are excluded.",
        "",
        "| Stock | Daily ATM quotes | Eligible months | Four positive skews | Positive slope "
        "band | Joint positive | Joint negative | Mixed | Positive months |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in summary.itertuples():
        dates = ", ".join(hits.loc[hits.symbol.eq(v.symbol), "date"].str.slice(0, 7)) or "—"
        lines.append(
            f"| {v.symbol} | {coverage.at[v.symbol, 'quotes']} | {v.N} | {v.skew_pos} | "
            f"{v.band_pos} | {v.joint_pos} | {v.joint_neg} | {v.mixed} | {dates} |"
        )
    lines.extend(
        [
            "",
            f"Of the {len(hits)} joint positives, "
            f"{hits.interpolated_class.eq('positive').sum()} remain positive after "
            f"interpolation to 25 delta. For {hits.interpolated_class.eq('unavailable').sum()} "
            "the listed strikes do not bracket all required deltas.",
            "",
            "## Cboe comparison",
            "",
            "Each comparison keeps the same option skews and changes only the historical "
            "volatility series. The ATM measure samples the centre of the smile. The index uses "
            "a range of strikes. The mean gap is ATM minus index in volatility points.",
            "",
            "| Stock | Index | Mean gap | Level correlation | Change correlation | Joint "
            "negative ATM / index | Three-way agreement |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for v in comp.to_dict("records"):
        lines.append(
            "| {symbol} | {index} | {mean_gap_pp:.2f} | {level_corr:.3f} | {change_corr:.3f} | "
            "{atm_joint_neg} / {cboe_joint_neg} | {cboe_agree} / {monthly_N} |".format(**v)
        )
    lines.extend(
        [
            "",
            f"The two classifications agree in {comp.cboe_agree.sum()} of {n} matched "
            f"observations ({100 * comp.cboe_agree.sum() / n:.1f}%). Re-estimating both slopes "
            f"on common increments raises agreement to {comp.paired_agree.sum()} of {n}. "
            "Neither stock has a joint positive under either series. This comparison cannot "
            "validate detection of positive cases.",
            "",
            "## Data and checks",
            "",
            "The panel runs from January 2016 through 28 October 2026, with the last month "
            "partial. Each OCA snapshot uses its New York trading date. Apple and Amazon use "
            "Bloomberg split-adjusted closes. The other five use OCA closes adjusted for "
            "splits. AMD has fewer observations because early chains often lack a maturity "
            "bracket.",
            "",
            "1. For 7–60 day expiries, retain two-sided OTM quotes within 0.15 absolute "
            "log-forward moneyness and one expiry standard deviation. Require a positive bid, "
            "bid IV above 1%, ask IV below 200% and an IV spread of at most three points.",
            "2. Interpolate midpoint IV in log-forward moneyness to zero, then interpolate "
            "total variance between the closest expiries bracketing 30 calendar days. Use exact "
            "strikes or expiries when available. Do not extrapolate or fill across days.",
            "3. Regress changes in decimal ATM IV on log returns over matching intervals of one "
            "to four calendar days. Use an intercept, exponential span 65, between 65 and 325 "
            "increments and five-lag Newey–West bands.",
            "4. Use the nearest listed absolute forward delta of 0.25 on each side at four "
            "expiries targeting 12, 30, 60 and 90 days. Require the slope on the same date.",
            "",
            "The largest independent regression difference was "
            f"{checks.regression_max_abs_error.max():.2g}. Removing {checks.inverted.sum()} "
            "inverted total-variance observation changed "
            f"{checks.removing_inversions_changed.sum()} classifications.",
            "",
            "[Daily series in volatility points](atm30_vol_points.csv) · [Monthly "
            "detail](monthly_detail.csv) · [Common dates](common_summary.csv) · [Cboe "
            "checks](cboe_comparison.csv) · [Calibration "
            "study](quadratic/returns_atm/stock_logsv.md)",
            "",
            "## Offline replay",
            "",
            "From the repository root use the saved OCA chains, frozen Bloomberg files, monthly "
            "panel and delta checks. Monthly ATM caches are reused.",
            "",
            "~~~powershell",
            r"$py = 'C:\Python\StochVolModels312\Scripts\python.exe'",
            "$env:PYTHONPATH = (Resolve-Path src).Path",
            "$m = 'papers.robust_volatility_models_2026.replication.skew_panel_20261220'",
            "foreach ($step in @('oca_history', 'atm30', 'joint_atm30', 'verify_atm30', "
            "'report_atm30', 'stock_history', 'stock_calibration', 'stock_report')) {",
            '    & $py -B -m "$m.$step"',
            "    if ($LASTEXITCODE) { throw $step }",
            "}",
            "~~~",
            "",
        ]
    )
    (dest / "stock_atm30.md").write_text("\n".join(lines), encoding="utf-8")
    (dest.parent / "oca_history/stock_history.md").write_text(
        "# Stock option coverage\n\n[Seven-stock joint skew study](../atm30/stock_atm30.md) · "
        "[Monthly skew data](stock_months.csv) · [Coverage](stock_summary.csv) · "
        "[Dates with four usable skews on every stock](seven_stock_dates.csv)\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    chart(atm.OUT, ("AAPL", "AMZN", "AMD", "TSLA", "META", "NVDA", "MSFT"))
    note(atm.OUT)
