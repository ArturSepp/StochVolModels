"""Build the historical portfolio tables and figure from a verified Stage 6 result directory."""

import argparse
import os
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from run_accumulator_events import HERE


def fmt(x, spec=".2f"):
    return format(x, spec) if pd.notna(x) else "—"


def leg_coverage(history):
    issues = pd.read_csv(history / "issues.csv", usecols=["trade_id", "issue", "side", "name"])
    marks = pd.read_csv(
        history / "marks.csv", usecols=["trade_id", "date", "remaining_fixings", "status"]
    )
    m = marks.merge(issues, on="trade_id", validate="many_to_one")
    live = m[(m.date > m.issue) & (m.remaining_fixings > 0)]
    counts = live.groupby(["side", "name", "status"]).size().unstack(fill_value=0)
    reported = counts.reindex(
        columns=[
            "ok",
            "uncertified",
            "missing_live_market",
            "missing_discount",
            "unresolved_history",
        ],
        fill_value=0,
    )
    if reported.to_numpy().sum() != len(live):
        raise ValueError("A live contract has an unreported pricing status")
    return reported


def exhibit(history, output, report=None):
    """Keep coverage gaps visible and report the date of each last measured portfolio value."""
    output.mkdir(exist_ok=True, parents=True)
    report = report or output / "historical_results.md"
    report.parent.mkdir(exist_ok=True, parents=True)
    figure = output / "accumulator_indices.png"
    figure_link = Path(os.path.relpath(figure, report.parent)).as_posix()
    prices = pd.read_csv(history / "indices.csv", parse_dates=["date"]).set_index("date")
    stats = pd.read_csv(history / "statistics.csv")
    stats = stats[stats.composition == "individual"].set_index(["series", "window"])
    tracking = pd.read_csv(history / "composition_tracking.csv").set_index("series")
    tiers = [
        ("low", "Low · 0.5×", "#477894", "--"),
        ("medium", "Medium · 1.0×", "#243748", "-"),
        ("high", "High · 1.5×", "#ad4b38", "-"),
    ]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.5, 6.6), layout="constrained")
    lines = [
        "# Funded historical results",
        "",
        f"Gross USD portfolios, {prices.index[0]:%d %B %Y} to {prices.index[-1]:%d %B %Y}.",
        "",
        f"![Funded USD NAVs across the three tiers]({figure_link})",
        "",
        "| Portfolio | Last priced date | Last NAV | Priced closes | Daily returns | "
        "Worst observed drawdown | Trough | Mean live legs | Mean cash / NAV |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    stress, strict = [], []
    for ax, side in zip(axes, ("accumulator", "decumulator"), strict=True):
        for tier, label, color, style in tiers:
            name = side + "_" + tier
            nav = prices[name + "_nav"]
            ax.plot(
                nav.index,
                nav,
                label=label,
                color=color,
                linestyle=style,
                linewidth=1.15,
                marker=".",
                markersize=1.15,
            )
            s = stats.loc[(name, "sample")]
            display = side.capitalize() + " " + tier
            lines.append(
                f"| {display} | {s.last_valued} | {fmt(s.last_nav)} | "
                f"{s.priced:,}/{s.sessions:,} | {s.return_pairs:,} | "
                f"{fmt(s.worst_observed_drawdown, '.2%')} | {s.trough} | "
                f"{fmt(s.mean_live_legs, '.1f')} | {fmt(s.mean_cash_to_nav, '.1%')} |"
            )
            m = tracking.loc[name]
            strict.append(
                f"| {display} | {int(m.paired_returns):,} | "
                f"{fmt(m.annualized_te, '.2%')} | {fmt(m.information_ratio)} |"
            )
            for window, period in (
                ("covid", "31 Jan–31 Mar 2020"),
                ("equity_rally", "Jan 2024–Jan 2025"),
            ):
                if (name, window) in stats.index:
                    w = stats.loc[(name, window)]
                    stress.append(
                        f"| {display} | {period} | {w.priced}/{w.sessions} | "
                        f"{w.return_pairs} | {fmt(w.endpoint_return, '.2%')} | "
                        f"{fmt(w.worst_observed_drawdown, '.2%')} |"
                    )
        ax.axhline(100, color="#8a8a8a", lw=0.55, zorder=0)
        ax.set_title(side.capitalize(), loc="left", fontsize=12)
        ax.set_ylabel("USD NAV")
        ax.grid(axis="y", color="#e4e4e4", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0)
    axes[0].legend(ncols=3, frameon=False, loc="best")
    ticks = mdates.AutoDateLocator(minticks=5, maxticks=12)
    axes[-1].xaxis.set_major_locator(ticks)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(ticks))
    fig.savefig(figure, dpi=220, facecolor="white")
    plt.close(fig)
    if stress:
        lines.extend(
            [
                "",
                "## Stress windows",
                "",
                "Endpoint change requires observed NAVs at both ends of the window. "
                "The drawdown uses observed peaks within that window.",
                "",
                "| Portfolio | Window | Priced closes | Daily returns | Endpoint change | "
                "Worst observed drawdown |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
                *stress,
            ]
        )
    lines.extend(
        [
            "",
            "## Individual-name versus strict issuance",
            "",
            "Tracking error and information ratio use matched daily returns. "
            "QIS applies its daily annualisation factor of 252.",
            "",
            "| Portfolio | Matched returns | Annualised tracking error | Information ratio |",
            "| --- | ---: | ---: | ---: |",
            *strict,
            "",
        ]
    )
    lines.extend(
        [
            "## Live contract-day coverage",
            "",
            "Counts are unique original contracts after the issue close, shared across "
            "portfolio tiers and composition rules.",
            "",
            "| Direction | Name | Certified | PDE rejection | Missing live market | "
            "Missing discount | Unresolved fixing history |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for (side, name), c in leg_coverage(history).iterrows():
        lines.append(
            f"| {side.capitalize()} | {name} | {c.ok:,} | {c.uncertified:,} | "
            f"{c.missing_live_market:,} | {c.missing_discount:,} | "
            f"{c.unresolved_history:,} |"
        )
    lines.append("")
    report.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, default=HERE / "accumulator_results")
    p.add_argument("--output", type=Path, default=HERE / "diagnostics/stage6_prepared")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report is None and args.history.resolve() == HERE / "accumulator_results":
        args.report = HERE.parent / "agents/REPORT_accumulator_history_results.md"
    exhibit(args.history, args.output, args.report)
