"""Compare 2%-margin and gross books on matched dates and render the net 60/40 factsheet."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cash_books as cash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from price_fee import CASES, roots

WINDOWS = {
    "full": (None, None),
    "selloff": ("2020-01-31", "2020-03-31"),
    "rally": ("2024-01-31", "2025-01-31"),
}
NAMES = {
    "low_60": "BRC 60% continuous",
    "medium_70": "BRC 70% continuous",
    "high_80": "BRC 80% continuous",
    "maturity_70": "BRC 70% maturity-only",
    **{
        f"{side}_{tier}": f"{side.capitalize()} {multiple}×"
        for side in ["accumulator", "decumulator"]
        for tier, multiple in cash.LEVERAGE.items()
    },
}
INK = "#182f43"
TEAL = "#00746b"
MUTED = "#47606c"


def performance(x, start_capital, partial=False):
    years = (x.index[-1] - x.index[0]).days / 365.25
    growth = x.iloc[-1] / start_capital
    stats = {
        "first": x.index[0],
        "last": x.index[-1],
        "opening_capital": start_capital,
        "opening_nav": x.iloc[0],
        "end_nav": x.iloc[-1],
        "total_return": growth - 1,
        "cagr": growth ** (1 / years) - 1,
    }
    if not partial:
        stats["max_drawdown"] = (x / np.maximum(x.cummax(), start_capital) - 1).min()
        stats["volatility"] = x.pct_change(fill_method=None).std() * np.sqrt(252)
    return stats


def issuance_summary(rep, out):
    rows = []
    for case, archive in roots(rep).items():
        brc = pd.read_parquet(out / case / "brc_issues.parquet")
        for name, quotes in brc.groupby("label"):
            accepted = quotes[quotes.issued]
            rows.append(
                {
                    "scenario": case,
                    "series": name,
                    "term": "coupon_per_face",
                    "scheduled": len(quotes),
                    "accepted": len(accepted),
                    "median_gross": accepted.coupon.median(),
                    "median_net": accepted.fee_coupon.median(),
                    "median_paired_shift_pp": 100
                    * (accepted.fee_coupon - accepted.coupon).median(),
                }
            )
        accrual = pd.read_parquet(out / case / "accrual_issues.parquet")
        events = pd.read_parquet(archive / "accrual_events.parquet").query(
            "event=='fixing' and status=='fixed'"
        )
        events = events.join(
            accrual.set_index("trade_id")[
                ["side", "spot", "gross_strike", "fee_strike"]
            ],
            on="trade_id",
            validate="m:1",
        )
        for side, quotes in accrual.groupby("side"):
            accepted = quotes[quotes.issued]
            obs = events[events.side == side]
            sign = 1 if side == "accumulator" else -1
            norm = obs.native_close / obs.spot
            old = sign * (norm - obs.gross_strike) < 0
            new = sign * (norm - obs.fee_strike) < 0
            assert (~old | new).all()
            rows.append(
                {
                    "scenario": case,
                    "series": side,
                    "term": "strike_ratio_to_spot",
                    "scheduled": len(quotes),
                    "accepted": len(accepted),
                    "median_gross": accepted.gross_strike.median(),
                    "median_net": accepted.fee_strike.median(),
                    "median_paired_shift_pp": 100
                    * (accepted.fee_strike - accepted.gross_strike).median(),
                    "surviving_fixings": len(obs),
                    "gross_doubled_fixings": int(old.sum()),
                    "net_doubled_fixings": int(new.sum()),
                }
            )
    pd.DataFrame(rows).to_csv(out / "issuance_summary.csv", index=False)


def tables(rep, out, partial):
    issuance_summary(rep, out)
    bench = pd.read_csv(
        rep / ".market_cache/SPTGGUT_Index_PX_LAST.csv",
        index_col="date",
        parse_dates=True,
    ).iloc[:, 0]
    official = pd.read_csv(
        rep / ".market_cache/market.csv",
        index_col="date",
        parse_dates=True,
        usecols=["date", "SSPA"],
    ).SSPA
    performance_rows = []
    saa = []
    sspa = []
    covered = []
    exposure = []
    for case in CASES:
        df = pd.read_parquet(
            out / case / ("endpoints.parquet" if partial else "daily.parquet")
        )
        old = (
            rep
            / (
                "validation_candidates/20261128/stage5/estimated_6m_exhibits"
                if case == "estimated_6m"
                else "validation_candidates/20261127/stage5/paired_exhibits"
            )
            / case
        )
        risk = pd.read_csv(
            old / "underlying_returns.csv", index_col="date", parse_dates=True
        )
        equity = 100 * (1 + risk.USD_unhedged_equity.fillna(0)).cumprod()
        for (series, basis, comp), g in df.groupby(["series", "basis", "composition"]):
            g = g.set_index("date").sort_index()
            common = bench.reindex(g.index).dropna()
            stages = {**WINDOWS, "benchmark": (common.index[0], common.index[-1])}
            label = {
                "scenario": case,
                "series": series,
                "basis": basis,
                "composition": comp,
            }
            for window, (start, end) in stages.items():
                sample = g.loc[start:end]
                row = dict(**label, window=window)
                for k, col in (("net", "nav"), ("gross", "gross_nav")):
                    v = sample[col]
                    capital = 100 if window in ("full", "benchmark") else v.iloc[0]
                    row.update(
                        {
                            k + "_" + key: value
                            for key, value in performance(v, capital, partial).items()
                        }
                    )
                row["drag_pp"] = 100 * (row["gross_cagr"] - row["net_cagr"])
                if not partial:
                    row["net_reconstructed_closes"] = int(
                        sample.nav_reconstructed.sum()
                    )
                    row["gross_reconstructed_closes"] = int(
                        sample.gross_nav_reconstructed.sum()
                    )
                    row["net_returns_using_recovery"] = int(
                        sample.return_uses_recovery.iloc[1:].sum()
                    )
                    row["returns_with_estimated_nky_endpoint"] = int(
                        sample.return_endpoint_has_nky_estimate.iloc[1:].sum()
                    )
                    row["closes_with_estimated_issue_outstanding"] = int(
                        sample.funded_contracts_issued_on_estimate.gt(0).sum()
                    )
                performance_rows.append(row)
                if partial:
                    continue
                if window in ("full", "selloff", "rally"):
                    rt = sample.nav.pct_change(fill_method=None).dropna()
                    for factor in [*cash.NAMES, "equal_weight"]:
                        f = risk[factor].reindex(rt.index)
                        assert f.notna().all()
                        exposure.append(
                            dict(
                                **label,
                                window=window,
                                factor=factor,
                                pairs=len(rt),
                                beta=rt.cov(f) / f.var(),
                                correlation=rt.corr(f),
                            )
                        )
                    if (
                        series.startswith("decumulator")
                        and basis == "zero_carry"
                        and comp == "individual"
                    ):
                        v = (equity.reindex(g.index) + g.nav - 100).loc[start:end]
                        covered.append(
                            dict(
                                **label,
                                window=window,
                                **performance(
                                    v, 100 if window == "full" else v.iloc[0]
                                ),
                            )
                        )
            if partial:
                continue
            rb = bench.reindex(g.index).pct_change(fill_method=None).dropna()
            r = g.nav.pct_change(fill_method=None).reindex(rb.index)
            assert r.notna().all() and len(rb) == 3699
            nav = g.nav.loc[common.index]
            stats = performance(nav, 100)
            saa.append(
                dict(
                    **label,
                    **stats,
                    common=len(common),
                    daily_pairs=len(rb),
                    pairs_using_recovery=int(
                        g.return_uses_recovery.loc[rb.index].sum()
                    ),
                    pairs_with_estimated_endpoint=int(
                        g.return_endpoint_has_nky_estimate.loc[rb.index].sum()
                    ),
                    pairs_with_estimated_issue_outstanding=int(
                        (
                            g.funded_contracts_issued_on_estimate.gt(0)
                            | g.funded_contracts_issued_on_estimate.shift().gt(0)
                        )
                        .loc[rb.index]
                        .sum()
                    ),
                    benchmark_cagr=performance(common, common.iloc[0])["cagr"],
                    tracking_error=(r - rb).std() * np.sqrt(252),
                    beta=r.cov(rb) / rb.var(),
                    correlation=r.corr(rb),
                    volatility_adjacent=r.std() * np.sqrt(252),
                )
            )
            if series == "maturity_70":
                # Match the separate SSPA 1% annual charge after changing issue terms.
                dates = official.reindex(g.index).dropna().loc["2024-08-30":].index
                idx = g.index.get_indexer(dates)
                one = np.diff(idx) == 1
                net = (
                    (
                        1
                        + g.daily_return
                        - 0.01 * g.index.to_series().diff().dt.days / 365
                    )
                    .fillna(1)
                    .cumprod()
                )
                strategy = net.reindex(dates).pct_change().iloc[1:]
                market = official.reindex(dates).pct_change().iloc[1:]
                active = (strategy - market)[one]
                assert one.sum() == 508
                sspa.append(
                    dict(
                        **label,
                        first=dates[0],
                        last=dates[-1],
                        single_session=len(active),
                        proxy_return=(1 + strategy).prod() - 1,
                        sspa_return=(1 + market).prod() - 1,
                        tracking_error=active.std() * np.sqrt(252),
                    )
                )
    perf = pd.DataFrame(performance_rows)
    perf.to_csv(
        out / ("endpoint_performance.csv" if partial else "performance.csv"),
        index=False,
    )
    if not partial:
        for name, rows in (
            ("allocation_6040", saa),
            ("sspa", sspa),
            ("underlying_exposures", exposure),
            ("covered_decumulators", covered),
        ):
            pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    return perf


def draw_table(fig, box, headers, rows, widths):
    ax = fig.add_axes(box)
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        bbox=[0, 0, 1, 1],
        colWidths=widths,
        cellLoc="right",
        colLoc="right",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (i, j), cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.4)
        cell.PAD = 0.06
        cell.set_facecolor(
            INK
            if i == 0
            else ("#deeeeb" if i == 1 else "#edf2f3" if i % 2 == 0 else "white")
        )
        cell.get_text().set(
            color="white" if i == 0 else INK,
            weight="bold" if i == 0 else "normal",
            ha="left" if j == 0 else "right",
        )


def page(title, sub):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(
        0.07, 0.946, "STRUCTURED-PRODUCT INDICES", fontsize=9, color=TEAL, weight="bold"
    )
    fig.text(
        0.93, 0.946, "2% EMBEDDED ISSUE MARGIN", ha="right", fontsize=9, color=MUTED
    )
    fig.text(0.07, 0.888, title, fontsize=21, weight="bold", color=INK)
    fig.text(0.07, 0.85, sub, fontsize=10, color=MUTED)
    return fig


def factsheet(rep, out):
    import weekly_factsheets as weekly

    fee = (
        pd.read_parquet(out / "estimated_6m/daily.parquet")
        .query("basis=='zero_carry' and composition=='individual'")
        .copy()
    )
    p = fee.pivot(index="date", columns="series", values="nav")[list(cash.SERIES)]
    bench = pd.read_csv(
        rep / ".market_cache/SPTGGUT_Index_PX_LAST.csv",
        index_col="date",
        parse_dates=True,
    ).iloc[:, 0]
    panel = p.join(bench.rename("60/40")).dropna()
    perf = pd.read_csv(out / "performance.csv").query(
        "basis=='zero_carry' and composition=='individual'"
    )
    risk = (
        pd.read_csv(out / "allocation_6040.csv")
        .query(
            "scenario=='estimated_6m' and basis=='zero_carry' and composition=='individual'"
        )
        .set_index("series")
    )
    ref = perf.query("window=='benchmark' and scenario=='estimated_6m'").set_index(
        "series"
    )
    history = perf.query("window=='full'").set_index(["scenario", "series"])
    pct = lambda v: f"{v:.2%}"
    with PdfPages(
        out / "fee_adjusted_factsheet.pdf",
        metadata={
            "Title": "Structured-product indices vs. 60/40 with a 2% issue margin"
        },
    ) as pdf:
        f = page(
            "Fee-adjusted indices vs. USD 60/40",
            "Estimated six-month Nikkei replay  |  29 Oct 2010 to 10 Sep 2026  |  Zero interest on cash",
        )
        f.text(
            0.07,
            0.799,
            "Value of USD 100 at inception",
            fontsize=13,
            color=INK,
            weight="bold",
        )
        ax = f.add_axes([0.112, 0.598, 0.81, 0.17])
        colors = [INK, TEAL, "#4978ac", "#ad5e3d"]
        for c, color in zip(
            ("60/40", "medium_70", "accumulator_medium", "decumulator_medium"), colors
        ):
            y = panel[c]
            if c == "60/40":
                y = 100 * y / y.iloc[0]
            ax.plot(
                y,
                label=NAMES.get(c, c),
                color=color,
                lw=1.7,
                ls="--" if c == "60/40" else "-",
            )
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.margins(x=0)
        f.legend(
            *ax.get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.565),
            ncol=4,
            frameon=False,
            fontsize=7.8,
        )
        rows = [
            [
                "USD 60/40 benchmark",
                "—",
                pct(risk.iloc[0].benchmark_cagr),
                "—",
                pct((panel["60/40"] / panel["60/40"].cummax() - 1).min()),
                "—",
            ]
        ]
        for s, label in NAMES.items():
            a = ref.loc[s]
            r = risk.loc[s]
            rows.append(
                [
                    label,
                    pct(a.gross_cagr),
                    pct(a.net_cagr),
                    f"{a.drag_pp:.2f}",
                    pct(r.max_drawdown),
                    pct(r.tracking_error),
                ]
            )
        draw_table(
            f,
            [0.07, 0.234, 0.86, 0.278],
            [
                "Index",
                "Gross CAGR",
                "Net CAGR",
                "Drag (pp)",
                "Net drawdown",
                "Tracking error",
            ],
            rows,
            [0.265, 0.15, 0.14, 0.12, 0.165, 0.16],
        )
        f.text(
            0.07,
            0.194,
            "CAGR uses the investor’s initial USD 100. Drawdown uses the daily common closes. Tracking error uses",
            fontsize=8.6,
            color=MUTED,
        )
        f.text(
            0.07,
            0.176,
            "3,699 adjacent joint-session returns. The benchmark is the S&P Target Risk Balanced Total Return Index.",
            fontsize=8.6,
            color=MUTED,
        )
        f.text(
            0.07,
            0.129,
            "BRC coupons and accrual strikes include the margin once at issue. Accruals are marked to their fair value",
            fontsize=8.6,
            color=INK,
        )
        f.text(
            0.07,
            0.111,
            "on the first roll. The frozen 180-day forward is used throughout. The six-month expiry remains unverified.",
            fontsize=8.6,
            color=INK,
        )
        f.text(
            0.07,
            0.079,
            "The daily files distinguish estimated quotes, original recovery flags and any additional valuation refinements.",
            fontsize=8.4,
            color=MUTED,
        )
        pdf.savefig(f)
        plt.close(f)
        f = page(
            "Three Nikkei input scenarios",
            "Annualized USD returns  |  29 Oct 2010 to 24 Nov 2026  |  Zero interest on cash",
        )
        rows = []
        for s, label in NAMES.items():
            rows.append(
                [
                    label,
                    *[pct(history.at[(c, s), "net_cagr"]) for c in CASES],
                    pct(history.at[("estimated_6m", s), "gross_cagr"]),
                    f"{history.at[('estimated_6m', s), 'drag_pp']:.2f}",
                ]
            )
        draw_table(
            f,
            [0.07, 0.50, 0.86, 0.298],
            [
                "Index",
                "Frozen net",
                "90-day net",
                "Est. 6M net",
                "Est. gross",
                "Drag (pp)",
            ],
            rows,
            [0.28, 0.15, 0.15, 0.15, 0.15, 0.12],
        )
        f.text(0.07, 0.45, "Pricing the margin", fontsize=13, weight="bold", color=INK)
        lines = [
            "Each issued BRC pays a lower maturity coupon. Its discounted coupon reduction equals 2% of face.",
            "Each issued accrual contract has an initial model value of −2% of scheduled base notional to the client.",
            "Accumulators buy at a higher strike and decumulators sell at a lower strike. The new strike determines",
            "both the signed fixing cash and when the contractual quantity doubles. A knock-out cancels future fixings.",
            "The index reinvests each sleeve’s cash on its annual roll. Rejected issues incur no margin.",
        ]
        for j, line in enumerate(lines):
            f.text(0.07, 0.412 - j * 0.023, line, fontsize=9, color=INK)
        f.text(
            0.07,
            0.255,
            "Interpreting the returns",
            fontsize=13,
            weight="bold",
            color=INK,
        )
        for j, line in enumerate(
            [
                "Gross and net refer to the same Nikkei inputs. The estimated replay replaces duplicate smiles with six",
                "short carries and 2,891 model estimates over the full sample. Source estimates and recovered marks",
                "are flagged separately. The companion ledgers also report Treasury bill cash backing and accrual books",
                "that require all three names to qualify at the roll.",
            ]
        ):
            f.text(0.07, 0.217 - j * 0.023, line, fontsize=9, color=INK)
        pdf.savefig(f)
        plt.close(f)
        net = panel[["60/40", *cash.SERIES]].rename(columns=cash.SERIES)
        flags = fee.pivot(
            index="date", columns="series", values="nav_reconstructed"
        ).loc[panel.index]
        weekly.TITLES["fee"] = "Estimated six-month Nikkei | 2% embedded issue margin"
        f = weekly.draw(net, flags, "fee", "zero_carry")
        methods = (
            fee.drop_duplicates("date")
            .set_index("date")
            .nky_input_basis.reindex(net.index)
        )
        for name, height, color in [
            ("market_model", 0.045, "#ab7b20"),
            ("carry", 0.08, "#215d9e"),
        ]:
            dates = methods.index[methods.eq(name)]
            f.axes[0].scatter(
                dates,
                np.full(len(dates), height),
                transform=f.axes[0].get_xaxis_transform(),
                marker="|",
                s=12,
                lw=0.7,
                color=color,
            )
        f.text(
            0.016,
            0.0355,
            "Gold and blue ticks identify model estimates and short carries. QIS measures returns from the first observed close. Page 1 includes the first issue cost.",
            fontsize=8,
        )
        pdf.savefig(f)
        plt.close(f)


def write_report(out):
    issued = (
        pd.read_csv(out / "issuance_summary.csv")
        .query("scenario=='estimated_6m'")
        .set_index("series")
    )
    buy, sell = issued.loc["accumulator"], issued.loc["decumulator"]
    full = pd.read_csv(out / "performance.csv").query(
        "window=='full' and basis=='zero_carry' and composition=='individual'"
    )
    table = full.set_index(["scenario", "series"])
    bench = (
        pd.read_csv(out / "allocation_6040.csv")
        .query(
            "scenario=='estimated_6m' and composition=='individual' and basis=='zero_carry'"
        )
        .set_index("series")
    )
    checks = json.loads((out / "replay_checks.json").read_text())
    dated = pd.read_csv(out / "midlife_checks.csv")
    lines = [
        "# Backtests with a 2% embedded issue margin",
        "",
        "3 December 2026. The ten primary structured-product indices run from 29 October 2010 through 24 November 2026. Each Nikkei scenario also includes the six accrual variants that require all three names to qualify. Both zero-interest cash and Treasury bill cash backing are available for every portfolio.",
        "",
        "## Annualized returns",
        "",
        "Gross USD performance before the issue margin and net performance after it are computed from USD 100 of initial investor capital. The table uses zero interest on cash. The final two columns isolate the fee effect within the estimated Nikkei replay.",
        "",
        "| Index | Frozen net | 90-day net | Estimated 6M net | Estimated 6M gross | Reduction (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in NAMES.items():
        r = table.loc[("estimated_6m", key)]
        vals = [f"{table.at[(case, key), 'net_cagr']:.2%}" for case in CASES]
        lines.append(
            "| "
            + " | ".join([label, *vals, f"{r.gross_cagr:.2%}", f"{r.drag_pp:.2f}"])
            + " |"
        )
    lines += [
        "",
        f"Through the last observed 60/40 benchmark close on 10 September 2026, the estimated 70% continuous BRC earned {bench.at['medium_70', 'cagr']:.2%} annualized and the S&P Target Risk Balanced Total Return Index earned {bench.at['medium_70', 'benchmark_cagr']:.2%}. The matching 1× accumulator and decumulator earned {bench.at['accumulator_medium', 'cagr']:.2%} and {bench.at['decumulator_medium', 'cagr']:.2%}. [Multi-asset factsheet](fee_adjusted_factsheet.pdf) · [Allocation and tracking error](allocation_6040.csv)",
        "",
        "## Contract terms and accounting",
        "",
        "For a funded BRC, the maturity coupon falls by 0.02 divided by the issue-date payment discount factor. The coupon reduction has a present value of 2% of face. Redemption, barrier monitoring and the paper’s reporting convention of accruing the locked coupon over time are preserved. For an accrual contract the solver selects the strike giving the client a model value of −2 per USD 100 of scheduled base notional. The client buys at a higher strike or sells at a lower strike. The altered strike drives all native fixings, doubled quantities, payment buckets and post-close marks. Each issue incurs the margin once. Rejected issues leave the relevant capital in cash.",
        "",
        "The accrual model value enters NAV on the issue close. First-close NAVs for the 0.5×, 1× and 1.5× books can therefore be below 100. Full-sample and benchmark-overlap CAGRs include this first issue cost. Stress returns use the actual opening and closing NAVs. The weekly QIS page follows the historical first-close convention. The additional 1% annual index charge belongs only to the SSPA comparison. [Locked terms and doubled fixings](issuance_summary.csv) · [Gross and net performance and stress](performance.csv) · [SSPA comparison](sspa.csv)",
        "",
        f"Within the estimated replay, the median paired accumulator strike rose by {buy.median_paired_shift_pp:.2f} percentage points of issue spot and the decumulator strike fell by {abs(sell.median_paired_shift_pp):.2f}. Doubling occurred on {int(buy.net_doubled_fixings):,} accumulator fixings, up from {int(buy.gross_doubled_fixings):,}, and on {int(sell.net_doubled_fixings):,} decumulator fixings, up from {int(sell.gross_doubled_fixings):,}. These counts refer to original unit trades before allocation across leverage tiers.",
        "",
        "## Valuation and verification",
        "",
        f"The daily ledgers cover {sum(c['histories'] for c in checks)} histories and {sum(c['rows'] for c in checks):,} portfolio closes. Settled cash and capital available at every roll were independently reconstructed. The largest cash discrepancy was {max(c['max_independent_cash_error'] for c in checks):.2g} NAV units. Zero-fee controls reproduce the archived primary histories on both cash bases and the archived all-three histories on the zero-carry basis. Independent two-seed path simulations checked the −2 issue value on two Nikkei pilot dates. Independently rebuilt native states and pricing inputs checked {len(dated)} gross and net post-close values. [Cash and daily return checks](replay_checks.json) · [Issue Monte Carlo checks](independent_mc.csv) · [Post-close checks](midlife_checks.csv) · [Source hashes](input_hashes.json)",
        "",
        "Each scenario directory contains locked BRC coupons, accrual strikes, fee-adjusted settlements, accrual marks, roll notionals and daily portfolio histories. The estimated replay retains the frozen 180-day forward and labels six carried smiles and 2,891 model dates. Its six-month expiry and forward remain unverified. The daily ledgers retain quote-source and estimated-issue fields, original recovery flags and fee-replay recovery flags. The accrual mark file records additional mesh refinements separately. [Estimated daily histories](estimated_6m/daily.parquet) · [Frozen-input net histories](baseline/daily.parquet) · [90-day net histories](substitution_90d/daily.parquet) · [Underlying exposures](underlying_exposures.csv) · [Covered decumulators](covered_decumulators.csv)",
        "",
        "The reproduction script accepts the paper directory, a work directory for resumable pricing checkpoints and a separate output directory. It uses the repository’s external Python 3.12 interpreter, the qualified prepared wheel and the pinned paper dependencies. [Reproduce the run](code/reproduce.ps1)",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["endpoints", "daily", "pdf", "report"])
    p.add_argument("rep", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.step == "report":
        write_report(a.out)
    elif a.step == "pdf":
        factsheet(a.rep, a.out)
    else:
        tables(a.rep, a.out, a.step == "endpoints")
