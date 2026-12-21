"""Build the reader-facing report from the exported private replay tables."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    "low_60": "60% continuous",
    "medium_70": "70% continuous",
    "high_80": "80% continuous",
    "maturity_70": "70% maturity-only",
}
COLORS = ["#176758", "#27629a", "#b4552e", "#5b3977"]


def percent(value, decimals=2):
    return (
        f"{value:.{decimals}%}"
        if isinstance(value, (int, float)) and np.isfinite(value)
        else "unavailable"
    )


def build_summary(out):
    m = json.loads((out / "run_manifest.json").read_text(encoding="utf8"))
    a = pd.read_csv(out / "daily_attribution.csv", parse_dates=["day"])
    coupons = pd.read_csv(out / "issuance_coupons.csv")
    intervals = pd.read_csv(
        out / "sspa_matched.csv", parse_dates=["day", "previous_day"]
    )
    nav = a.pivot(index="day", columns="label", values="nav")
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), height_ratios=[2, 1], sharex=True, layout="constrained"
    )
    for (label, title), color in zip(LABELS.items(), COLORS):
        series = nav[label]
        axes[0].plot(series, label=title, color=color, linewidth=1.3)
        axes[1].plot(100 * (series / series.cummax() - 1), color=color, linewidth=0.9)
    axes[0].set_ylabel("Gross USD NAV, inception = 100")
    axes[1].set_ylabel("Observed drawdown (%)")
    axes[0].legend(ncol=2, frameon=False)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(out / "proxy_history.png", dpi=160)
    plt.close(fig)
    rows = []
    for label, title in LABELS.items():
        x = a[a.label == label]
        funded = x[x.lines == 12]
        issued = coupons[coupons.label.eq(label)]
        series = nav[label].dropna()
        rows.append(
            f"| {title} | {int(issued.issued.sum())}/{len(issued)} | "
            f"{m['first_twelve_funded'][label] or 'unavailable'} | "
            f"{int(x.daily_return.count())}/{max(0, len(x) - 1)} | {len(funded)} | "
            f"{series.iloc[-1]:.2f} ({series.index[-1].date()}) | "
            f"{percent((series / series.cummax() - 1).min())} | "
            f"{percent(issued.coupon.dropna().median())} |"
            if len(series)
            else f"| {title} | | | | | unavailable | | |"
        )
    metrics = m["sspa"]
    pieces = [
        "# Historical USD barrier reverse convertible proxies",
        f"Four independent USD 100 portfolios from {m['first_eligible_issue']} through {m['asof_end']}. "
        f"The first complete observed three-index 180-day smile in the archive is {m['first_complete_observed_smile']}. "
        "The three continuous series use a synchronized future monitoring clock and native daily lows for realized touches.",
        "![Gross proxy NAV and observed drawdowns](proxy_history.png)",
        "| Knock-in | Issued / scheduled | First 12 lines | Daily returns / possible | Days with 12 lines | Last valued NAV | Observed max drawdown | Median issue coupon |\n"
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |\n" + "\n".join(rows),
        "Gaps in the daily series identify unavailable marks. A skipped issue holds cash in that monthly account. "
        "The reported drawdown uses observed levels and can miss an extremum on an unavailable day.",
        "## SSPA comparison",
        f"The benchmark starts on {m['official_sspa_start']} and deducts 1% ACT/365. "
        f"{m['dealer_comparison']}. The SSPA auction coupon and the proxy's model coupon can differ. "
        "[Official methodology](https://sspa.ch/wp-content/uploads/2025/09/indexrules-solactive_final.pdf)",
    ]
    if len(intervals):
        official = coupons[coupons.label.eq("maturity_70") & coupons.day.ge(m["official_sspa_start"])]
        pieces.append(f"The maturity-only portfolio funded {int(official.issued.sum())} of "
                      f"{len(official)} scheduled issues in the official window. A skipped month-of-year "
                      "account holds zero-interest cash until its next annual roll.")
        pieces.append(f"The first jointly valued level is {m['first_official_sspa_match']} and the last is "
                      f"{m['last_official_sspa_match']}. Of {metrics['official_matched_intervals']} benchmark intervals, "
                      f"{metrics['eligible_one_session_intervals']} had a priced one-session return with all twelve "
                      "proxy lines invested at both ends.")
        if metrics['eligible_one_session_intervals']>1:
            pieces.append(f"Fully invested annualized tracking error is {percent(metrics.get('tracking_error'))} "
                          f"on reporting NAV and {percent(metrics.get('contractual_tracking_error'))} on contractual NAV. "
                          f"The independent-seed noise estimate is {percent(metrics.get('annualized_single_seed_return_noise'))}.")
        else:
            pieces.append("The available pairs are insufficient to estimate fully invested tracking error.")
        pieces.append(
            f"Including the cash held after skipped issues gives {metrics['priced_one_session_intervals_including_cash']} "
            f"valued one-session pairs and annualized net tracking error of "
            f"{percent(metrics.get('tracking_error_including_uninvested_cash'))}. "
            f"Independent-seed return noise on this basis is {percent(metrics.get('annualized_return_noise_including_cash'))} "
            f"from {metrics['seed_pairs_including_cash']} pairs."
        )
        observed = metrics.get("common_observed_levels_including_cash")
        if observed:
            chart = intervals.set_index("day")[["gross_proxy_level","published_level","cash_weight"]].copy()
            day0 = chart[["gross_proxy_level","published_level"]].dropna().index.min()
            if pd.notna(day0):
                chart = chart.loc[day0:]
                fig,axes = plt.subplots(2,1,figsize=(9,5),sharex=True,
                                        height_ratios=[2,1],layout="constrained")
                for field,title,color in [("gross_proxy_level","Gross maturity-only proxy including cash","#5b3977"),
                                          ("published_level","Published SSPA, net of fee","#20252a")]:
                    axes[0].plot(100*chart[field]/chart[field].iloc[0],label=title,color=color,linewidth=1.3)
                axes[0].set_ylabel("Rebased to 100")
                axes[0].legend(frameon=False)
                axes[1].plot(100*chart.cash_weight,color="#27629a",linewidth=1.2)
                axes[1].set_ylabel("Proxy cash (%)")
                for ax in axes:
                    ax.grid(axis="y",alpha=.18)
                    ax.spines[["right","top"]].set_visible(False)
                fig.savefig(out/"sspa_levels.png",dpi=160)
                plt.close(fig)
                pieces.append("![Gross maturity-only proxy, published SSPA and the proxy cash share](sspa_levels.png)")
            pieces.append(
                f"On {observed['count']} common observed levels between {observed['first']} and "
                f"{observed['last']}, the gross proxy including cash returned {percent(observed['gross_proxy_return'])} "
                f"and the published fee-inclusive SSPA index returned {percent(observed['published_sspa_return'])}. "
                f"The corresponding observed drawdowns were {percent(observed['gross_proxy_drawdown'])} and "
                f"{percent(observed['published_sspa_drawdown'])}."
            )
        valid = intervals[intervals.priced & intervals.twelve_lines]
        if len(valid):
            chain_id = valid.groupby("eligible_chain").size().idxmax()
            chain = valid[valid.eligible_chain.eq(chain_id)].set_index("day")
            fig, ax = plt.subplots(figsize=(8.5, 3.7), layout="constrained")
            start = chain.previous_day.iloc[0]
            for col, title, color in [
                ("proxy_net_return", "70% maturity-only, net", "#5b3977"),
                ("sspa_return", "SPBRCUSD", "#20252a"),
            ]:
                index = pd.concat(
                    [
                        pd.Series([100.0], index=[start]),
                        100 * (1 + chain[col]).cumprod(),
                    ]
                )
                ax.plot(index, label=title, color=color, linewidth=1.4)
            ax.set_ylabel("Rebased to 100")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["right", "top"]].set_visible(False)
            fig.savefig(out / "sspa_comparison.png", dpi=160)
            plt.close(fig)
            pieces.extend(
                [
                    f"Longest contiguous fully invested comparison from {start.date()} to "
                    f"{chain.index[-1].date()} across {len(chain)} matched intervals.",
                    "![Fee-adjusted maturity-only proxy and published SSPA benchmark](sspa_comparison.png)",
                ]
            )
        c = a[a.label == "medium_70"].set_index("day")
        e = a[a.label == "maturity_70"].set_index("day")
        paired = c[["daily_return", "lines"]].join(
            e[["daily_return", "lines"]], lsuffix="_c", rsuffix="_e"
        )
        good = paired.lines_c.eq(12) & paired.lines_e.eq(12)
        mask = good & good.shift(1, fill_value=False)
        diff = (
            paired.loc[mask, "daily_return_c"] - paired.loc[mask, "daily_return_e"]
        ).dropna()
        quotes = coupons.pivot(index="day", columns="label", values="coupon")
        spread = (quotes.medium_70 - quotes.maturity_70).dropna()
        pieces.extend(
            [
                "## Continuous versus maturity-only at 70%",
                f"Across {len(spread)} common issues the median continuous coupon premium is "
                f"{percent(spread.median())}. Across {len(diff)} consecutive fully invested paired sessions, "
                f"the annualized volatility of the return difference is {percent(diff.std() * np.sqrt(252))}.",
            ]
        )
    failures = out / "failed_fits.csv"
    if nav.index.min() <= pd.Timestamp("2020-02-01") and nav.index.max() >= pd.Timestamp("2020-03-31"):
        window = nav.loc["2020-02-01":"2020-03-31"]
        funded = a[a.day.isin(window.index)].groupby("label").lines.min()
        rows = []
        for label,title in LABELS.items():
            x = window[label]
            dd = (x/x.cummax()-1).min()
            rows.append(f"| {title} | {x.count()}/{len(x)} | {int(funded[label])} | {percent(dd)} |")
        pieces.extend(["## February–March 2020 stress window",
                       "Drawdowns use the observed high within the window. Missing daily marks can conceal a deeper loss. "
                       "The minimum funded-line count shows how much of the twelve-vintage ladder was in place.",
                       "| Proxy | Valued / scheduled sessions | Minimum funded lines | Observed drawdown |\n"
                       "| --- | ---: | ---: | ---: |\n"+"\n".join(rows)])
    if failures.exists():
        rejected = pd.read_csv(failures)
        if len(rejected):
            counts = rejected[
                rejected.diagnostic.str.startswith("input call arbitrage", na=False)
            ].name.value_counts()
            detail = ", ".join(f"{name} {int(count)}" for name, count in counts.items())
            pieces.extend(
                [
                    "## Calibration coverage",
                    f"Across {m['joint_sessions']} valuation days, {len(rejected)} marginal fits failed on "
                    f"{rejected.day.nunique()} distinct dates. The input call-price arbitrage counts by name are "
                    f"{detail or 'zero'}. [Rejected fits and quote ages](failed_fits.csv)",
                ]
            )
    v = m["vintage_reconciliation"]
    if "payment" in v:
        q = pd.read_csv(out / "one_vintage_70.csv")
        last = q[q.day.eq(v["payment"])].set_index("label")
        pieces.extend(
            [
                "## First reconciled vintage",
                f"The {v['issue']} vintage paid on {v['payment']}. The worst final index ratio was "
                f"{percent(v['terminal_worst_ratio'])}, and the minimum observed native session low was "
                f"{percent(v['minimum_observed_local_low_ratio'])} of its initial fixing. On 100 face the "
                f"continuous note paid {100 * last.loc['medium_70', 'report_value']:.3f} including coupon and the "
                f"maturity-only note paid {100 * last.loc['maturity_70', 'report_value']:.3f}. "
                f"The daily reconciliation records {v['unavailable_daily_marks']} unavailable note marks.",
            ]
        )
    if v.get("single_note_marks_checked"):
        pieces.append(
            f"Standalone fixed-coupon pricing reproduced {v['single_note_marks_checked']} inception and "
            f"subsequent book marks with a maximum discrepancy of "
            f"{v['max_single_note_difference_bp']:.3g} bp of face. [Standalone checks](standalone_marks.csv)"
        )
    audit = m.get("settlement_reconciliation",{})
    if audit.get("payment_events"):
        error = audit.get("max_payment_difference")
        maximum = f"{error:.3g} USD" if error is not None else "unavailable"
        pieces.append(f"Across all four portfolios, {audit['resolved_payments']} of "
                      f"{audit['payment_events']} settlement amounts could be independently determined. "
                      f"The largest absolute booked cash difference was {maximum}. "
                      f"The cash-account check covered {audit['reinvestments_and_initial_issues_checked']} "
                      f"funded issues. [Settlement reconciliation](realized_settlements.csv)")
    sensitivity_file = out / "extrapolation_coupons.csv"
    if sensitivity_file.exists():
        scenarios = pd.read_csv(sensitivity_file)
        if {
            "day",
            "status",
            "label",
            "scenario",
            "coupon_change_bp",
            "paired_se_bp",
        } <= set(scenarios):
            scenarios = scenarios[
                scenarios.status.eq("ok") & scenarios.label.eq("medium_70")
            ]
            wing = scenarios[scenarios.scenario.eq("steeper_wing")].set_index("day")
            tail = scenarios[scenarios.scenario.eq("post_180d_plus_10pct")].set_index(
                "day"
            )
            rows = []
            for day in wing.index.intersection(tail.index):
                rows.append(
                    f"| {day} | {wing.loc[day, 'coupon_change_bp']:+.1f} ± {wing.loc[day, 'paired_se_bp']:.1f} | "
                    f"{tail.loc[day, 'coupon_change_bp']:+.1f} ± {tail.loc[day, 'paired_se_bp']:.1f} |"
                )
            if rows:
                pieces.extend(
                    [
                        "## Model sensitivity of the 70% continuous coupon",
                        "Coupon change in basis points of face, with one paired Monte Carlo standard error. "
                        "The downside extension ties the 60% local volatility to 115% of the 80% value and refits the five observed quotes. "
                        "The time extension increases local volatility by 10% after day 180.",
                        "| Issue | Steeper downside wing (bp) | Higher post-180-day volatility (bp) |\n"
                        "| --- | ---: | ---: |\n" + "\n".join(rows),
                        "[All four coupon sensitivities](extrapolation_coupons.csv) · [Held-out implied-volatility errors](held_out_smiles.csv)",
                    ]
                )
    pieces.extend(
        [
            "[Daily indices](daily_indices.csv) · [Matched returns and attribution](sspa_matched.csv) · "
            "[Coverage and exceptions](coverage.csv) · [Run settings and counts](run_manifest.json) · "
            "[Method and reproduction](../README.md)"
        ]
    )
    (out / "REPORT.md").write_text("\n\n".join(pieces) + "\n", encoding="utf8")
