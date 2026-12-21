"""Compare archived USD simulations with SPBRCUSD. Pass the paper and output directories."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


SCENARIOS = {
    "baseline": "Frozen inputs",
    "substitution_90d": "90-day substitution",
    "estimated_6m": "Estimated six-month",
}
SERIES = {
    "maturity_70": "BRC 70% at maturity",
    "low_60": "BRC 60% continuous",
    "medium_70": "BRC 70% continuous",
    "high_80": "BRC 80% continuous",
    "accumulator_low": "Accumulator 0.5×",
    "accumulator_medium": "Accumulator 1×",
    "accumulator_high": "Accumulator 1.5×",
    "decumulator_low": "Decumulator 0.5×",
    "decumulator_medium": "Decumulator 1×",
    "decumulator_high": "Decumulator 1.5×",
}
STARTS = {"paper": "2024-08-30", "since_launch": "2025-09-02", "archive": "2024-07-31"}
END = "2026-11-20"
RULES = "https://sspa.ch/wp-content/uploads/2025/09/indexrules-solactive_final.pdf"
LAUNCH = "https://sspa.ch/en/medienmitteilung/sspa-benchmark-index-monthly-update-5/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(level, reference, pairs):
    ret = level.pct_change(fill_method=None).loc[pairs]
    ref = reference.pct_change(fill_method=None).loc[pairs]
    growth = level.iloc[-1] / level.iloc[0]
    years = (level.index[-1] - level.index[0]).days / 365.25
    return {
        "total": growth - 1,
        "cagr": growth ** (1 / years) - 1,
        "max_drawdown": (level / level.cummax() - 1).min(),
        "vol": ret.std() * np.sqrt(252),
        "tracking_error": (ret - ref).std() * np.sqrt(252),
        "correlation": ret.corr(ref),
        "gap_pp": 100 * (growth - reference.iloc[-1] / reference.iloc[0]),
    }


def indexed(net):
    charges = 0.01 * net.index.to_series().diff().dt.days / 365
    factors = 1 + net.pct_change(fill_method=None) - charges
    factors.iloc[0] = 1
    assert factors.gt(0).all()
    return 100 * factors.cumprod()


def compare(paper, out):
    rep = paper / "replication"
    base = rep / "validation_candidates/20261203/embedded_fee_2pct"
    m = json.loads((base / "manifest.json").read_text())
    assert m["embedded_issue_margin"] == 0.02
    src = json.loads((base / "input_hashes.json").read_text())
    paths = {rep / ".market_cache/market.csv": src[".market_cache/market.csv"]}
    for rel in [
        "sspa.csv",
        "input_hashes.json",
        *[s + "/daily.parquet" for s in SCENARIOS],
    ]:
        paths[base / rel] = m["output_sha256"][rel]
    for path, expected in paths.items():
        assert digest(path) == expected, path
    market = pd.read_csv(
        rep / ".market_cache/market.csv",
        usecols=["date", "SSPA"],
        parse_dates=["date"],
        index_col="date",
    ).SSPA.dropna()
    assert market.index.is_unique and market.index.is_monotonic_increasing
    assert str(market.index[-1].date()) == END
    prior = pd.read_csv(base / "sspa.csv").set_index(["scenario", "basis"])
    rows = []
    levels = []
    for case in SCENARIOS:
        df = pd.read_parquet(base / case / "daily.parquet")
        df = df.loc[df.date.between(STARTS["archive"], END)]
        for (series, basis, comp), group in df.groupby(
            ["series", "basis", "composition"]
        ):
            group = group.set_index("date").sort_index()
            is_brc = SERIES[series].startswith("BRC")
            for window, start in STARTS.items():
                g = group.loc[start:END]
                assert (
                    g.index.is_unique and g.nav.gt(0).all() and g.gross_nav.gt(0).all()
                )
                observed = market.reindex(g.index).dropna()
                dates = observed.index
                assert dates[0] == pd.Timestamp(start) and dates[-1] == pd.Timestamp(
                    END
                )
                pairs = dates[1:][np.diff(g.index.get_indexer(dates)) == 1]
                outstanding = g.funded_contracts_issued_on_estimate.gt(0)
                row = dict(
                    window=window,
                    scenario=case,
                    basis=basis,
                    composition=comp,
                    series=series,
                    first=start,
                    last=END,
                    common_closes=len(dates),
                    adjacent_pairs=len(pairs),
                    benchmark_open=observed.iloc[0],
                    benchmark_end=observed.iloc[-1],
                    recovered_pairs=int(g.return_uses_recovery.loc[pairs].sum()),
                    estimated_quote_pairs=int(
                        g.return_endpoint_has_nky_estimate.loc[pairs].sum()
                    ),
                    estimated_issue_pairs=int(
                        (outstanding | outstanding.shift(fill_value=False))
                        .loc[pairs]
                        .sum()
                    ),
                    mean_opening_cash_weight=(g.cash / g.nav).shift().loc[pairs].mean(),
                )
                streams = {
                    "sspa": observed,
                    "gross": g.gross_nav.loc[dates],
                    "issue": g.nav.loc[dates],
                }
                if is_brc:
                    funded = g.funded_lines.eq(12)
                    row["fully_funded_pairs"] = int(
                        (funded & funded.shift(fill_value=False)).loc[pairs].sum()
                    )
                    streams["both"] = indexed(g.nav).loc[dates]
                    streams["annual_only"] = indexed(g.gross_nav).loc[dates]
                for label, stream in streams.items():
                    row.update(
                        {
                            label + "_" + k: v
                            for k, v in score(stream, observed, pairs).items()
                        }
                    )
                rows.append(row)
                if series == "maturity_70" and window == "paper":
                    ref = prior.loc[(case, basis)]
                    assert len(dates) == 511 and len(pairs) == 508
                    np.testing.assert_allclose(
                        [
                            row["both_total"],
                            row["both_tracking_error"],
                            row["sspa_total"],
                        ],
                        [ref.proxy_return, ref.tracking_error, ref.sspa_return],
                        rtol=0,
                        atol=2e-12,
                    )
                    panel = pd.DataFrame(
                        {k: 100 * v / v.iloc[0] for k, v in streams.items()}
                    )
                    panel["single_session"] = dates.isin(pairs)
                    panel = panel.join(
                        g[
                            [
                                "nav_reconstructed",
                                "gross_nav_reconstructed",
                                "return_uses_recovery",
                                "nky_input_basis",
                                "nky_estimated",
                                "funded_contracts_issued_on_estimate",
                                "funded_lines",
                            ]
                        ]
                    )
                    panel["cash_weight"] = g.cash / g.nav
                    levels.append(
                        panel.assign(scenario=case, basis=basis)
                        .rename_axis("date")
                        .reset_index()
                    )
    metrics = pd.DataFrame(rows)
    assert len(metrics) == 96 * len(STARTS)
    metrics.to_csv(out / "comparison.csv", index=False)
    curves = pd.concat(levels, ignore_index=True)
    curves.to_parquet(out / "maturity_70_levels.parquet", index=False)
    return metrics, curves, {p.relative_to(rep).as_posix(): h for p, h in paths.items()}


INK, TEAL, MUTED = "#183249", "#007466", "#415b70"


def label(fig, x, y, text, size=9, color=INK, **kwargs):
    fig.text(x, y, text, size=size, color=color, **kwargs)


def page(title, subtitle, number):
    f = plt.figure(figsize=(8.5, 11))
    label(
        f, 0.07, 0.954, "STRUCTURED-PRODUCT INDICES    /    USD", 9, TEAL, weight="bold"
    )
    label(f, 0.93, 0.954, "5 DEC 2026", 9, MUTED, ha="right")
    label(f, 0.07, 0.905, title, 20, weight="bold")
    label(f, 0.07, 0.876, subtitle, 10, MUTED)
    label(f, 0.07, 0.037, "SSPA index guidelines", 8, TEAL, url=RULES)
    label(f, 0.25, 0.037, "SSPA launch history", 8, TEAL, url=LAUNCH)
    label(
        f,
        0.93,
        0.037,
        f"USD research simulations    /    {number}",
        8,
        MUTED,
        ha="right",
    )
    return f


def table(fig, top, bottom, headers, rows, widths, emphasis=()):
    ax = fig.add_axes((0.07, bottom, 0.86, top - bottom))
    ax.axis("off")
    t = ax.table(colLabels=headers, cellText=rows, colWidths=widths, bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    for (i, j), cell in t.get_celld().items():
        cell.PAD = 0.05
        cell.set_edgecolor("white")
        cell.set_linewidth(0.6)
        cell.set_facecolor(
            INK
            if i == 0
            else "#dcf0ec"
            if i in emphasis
            else "#edf2f5"
            if i % 2
            else "white"
        )
        cell.get_text().set(
            ha="left" if j == 0 else "right",
            size=8.4,
            weight="bold" if i == 0 else "normal",
            color=INK if i else "white",
        )


def lines(fig, y, items):
    for i, item in enumerate(items):
        label(fig, 0.07, y - 0.019 * i, item, 8.7, MUTED)


def pct(value):
    return f"{value:.2%}"


def factsheet(metrics, curves, out):
    matched = metrics[metrics.series.eq("maturity_70")].set_index(
        ["scenario", "basis", "window"]
    )
    est = matched.loc[("estimated_6m", "zero_carry", "paper")]
    plt.rcParams["pdf.fonttype"] = 42
    with PdfPages(
        out / "sspa_usd_comparison.pdf",
        metadata={"Title": "USD BRCs versus the SSPA benchmark"},
    ) as pdf:
        f = page(
            "USD BRCs versus the SSPA benchmark",
            "70% barrier at maturity  ·  Estimated six-month Nikkei inputs  ·  Through 20 Nov 2026",
            1,
        )
        label(f, 0.07, 0.816, "Value of USD 100 from 30 August 2024", 12, weight="bold")
        frame = curves.query(
            "scenario=='estimated_6m' and basis=='zero_carry'"
        ).set_index("date")
        ax = f.add_axes((0.108, 0.56, 0.81, 0.227))
        launch = pd.Timestamp(STARTS["since_launch"])
        ax.axvspan(frame.index[0], launch, color="#eef3f5")
        ax.axvline(launch, lw=0.7, ls=":", color=MUTED)
        ax.plot(
            frame.index, frame.sspa, lw=1.4, color=INK, label="SSPA USD as published"
        )
        ax.plot(
            frame.index,
            frame.both,
            lw=1.45,
            color=TEAL,
            label="Model after both charges",
        )
        ax.text(
            launch,
            0.06,
            "  SSPA launch",
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            size=8,
        )
        ax.legend(loc="upper left", frameon=False, fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 5, 9]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.margins(x=0.005, y=0.10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.23)
        ax.tick_params(labelsize=8)
        label(f, 0.07, 0.492, "Cumulative returns by start date", 12, weight="bold")
        rows = []
        for key, s in (
            ("paper", "30 Aug 2024 · paper"),
            ("since_launch", "2 Sep 2025 · launch"),
            ("archive", "31 Jul 2024 · archive"),
        ):
            r = matched.loc[("estimated_6m", "zero_carry", key)]
            rows.append(
                [
                    s,
                    pct(r.sspa_total),
                    pct(r.issue_total),
                    pct(r.both_total),
                    f"{r.both_gap_pp:+.2f}",
                    pct(r.both_tracking_error),
                ]
            )
        table(
            f,
            0.466,
            0.341,
            ["Start", "SSPA", "Issue only", "Both fees", "Gap (pp)", "Track. error"],
            rows,
            [0.26, 0.13, 0.15, 0.15, 0.14, 0.17],
            (1,),
        )
        lines(
            f,
            0.312,
            [
                "Each new BRC coupon includes a 2% issue margin. The model with both fees also deducts 1% a year",
                "on an actual days / 365 basis. SSPA’s published level already includes its annual management charge.",
                "The gap and annualized tracking error compare the model after both fees with SSPA as published.",
            ],
        )
        label(f, 0.07, 0.221, "How closely did the portfolios move?", 12, weight="bold")
        lines(
            f,
            0.192,
            [
                f"On the paper window, annualized volatility was {pct(est.both_vol)} for the model and {pct(est.sspa_vol)} for SSPA. The largest",
                f"drawdowns were {pct(est.both_max_drawdown)} and {pct(est.sspa_max_drawdown)}, respectively. Daily return correlation was {est.both_correlation:.2f}.",
                "The rulebook specifies 30 August 2024 as its start. The cached USD series begins a month earlier.",
                f"We use observed closes, including {est.benchmark_open:.2f} on 30 August and {est.benchmark_end:.2f} at the end. The shade marks pre-launch history.",
                "Returns and drawdowns use common closes. Volatility and tracking error use adjacent joint sessions",
                "and 252 sessions per year. The paper, launch and archive windows contain 508, 278 and 529 pairs.",
            ],
        )
        pdf.savefig(f)
        plt.close(f)

        f = page(
            "Nikkei inputs and portfolio exposure",
            "30 Aug 2024 to 20 Nov 2026  ·  Cumulative USD returns  ·  SSPA MBRC USD – Global Indices",
            2,
        )
        label(f, 0.07, 0.824, "Maturity-only BRC after both charges", 12, weight="bold")
        rows = []
        for case, name in SCENARIOS.items():
            r = matched.loc[(case, "zero_carry", "paper")]
            bills = matched.loc[(case, "cash_backed", "paper")]
            rows.append(
                [
                    name,
                    pct(r.both_total),
                    pct(bills.both_total),
                    pct(r.mean_opening_cash_weight),
                    f"{int(r.recovered_pairs)}",
                    f"{int(r.estimated_quote_pairs)}",
                ]
            )
        table(
            f,
            0.801,
            0.691,
            [
                "Nikkei inputs",
                "Idle cash",
                "T-bills",
                "Cash wt.",
                "Recovered",
                "Estimated",
            ],
            rows,
            [0.26, 0.14, 0.13, 0.14, 0.17, 0.16],
            (3,),
        )
        lines(
            f,
            0.668,
            [
                "Idle cash earns zero. T-bills credit BIL total returns on uninvested balances. Cash weight is the mean",
                "opening weight in the zero-interest portfolio. Issued notes already include USD funding in the coupon.",
                "The last two columns count return pairs with a reconstructed valuation or an estimated quote at either",
                "endpoint. All 508 estimated-scenario pairs had 12 notes, including notes issued using estimated quotes.",
            ],
        )
        label(
            f,
            0.07,
            0.554,
            "Estimated six-month replay with the 2% issue margin only",
            12,
            weight="bold",
        )
        sample = metrics.query(
            "scenario=='estimated_6m' and window=='paper' and composition=='individual'"
        ).set_index(["series", "basis"])
        rows = [
            [
                "SSPA USD as published",
                pct(est.sspa_total),
                "–",
                pct(est.sspa_vol),
                pct(est.sspa_max_drawdown),
            ]
        ]
        for key, name in SERIES.items():
            r = sample.loc[(key, "zero_carry")]
            b = sample.loc[(key, "cash_backed")]
            rows.append(
                [
                    name,
                    pct(r.issue_total),
                    pct(b.issue_total),
                    pct(r.issue_vol),
                    pct(r.issue_max_drawdown),
                ]
            )
        table(
            f,
            0.53,
            0.235,
            ["Index", "Idle cash", "T-bills", "Ann. vol.", "Max. drawdown"],
            rows,
            [0.32, 0.16, 0.14, 0.16, 0.22],
            (1, 2),
        )
        lines(
            f,
            0.205,
            [
                "Risk columns use the zero-interest strategy and the published benchmark. Six-month Nikkei expiry",
                "and forward remain unverified. Continuous barriers and accrual overlays have different payoffs.",
            ],
        )
        lines(
            f,
            0.142,
            [
                "SPBRCUSD tracks one-year worst-of notes on the S&P 500, EURO STOXX 50 and Nikkei 225. SSPA",
                "uses dealer auctions and independent valuations. Our model prices coupons and accrues them linearly.",
                "The 2% issue margin is a model assumption. SSPA’s auction quotes may reflect different dealer costs.",
                "Sources include the frozen Bloomberg index closes and the 3 December 2026 simulation ledgers.",
            ],
        )
        pdf.savefig(f)
        plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data, levels, sources = compare(args.paper, args.out)
    factsheet(data, levels, args.out)
    manifest = {
        "source_paths_relative_to_replication": sources,
        "rulebook": RULES,
        "launch": LAUNCH,
        "code_sha256": digest(Path(__file__)),
        "output_sha256": {
            k: digest(args.out / k)
            for k in (
                "comparison.csv",
                "maturity_70_levels.parquet",
                "sspa_usd_comparison.pdf",
            )
        },
        "definitions": {
            "sspa": "Observed SPBRCUSD Index levels including SSPA's published charges",
            "gross": "Simulated before both costs",
            "issue": "2% embedded issuance margin",
            "both": "2% embedded issuance margin plus 1% annual charge on model returns (BRC only)",
            "annual_only": "1% annual charge on gross model returns (BRC only)",
            "units": "Fractional returns, except gap_pp in percentage points. Volatility and tracking error annualized.",
            "composition": "individual permits each eligible name. all_three requires three eligible names at the roll.",
            "windows": STARTS,
            "end": END,
        },
        "validated_against_prior_sspa_rows": 6,
        "summary_rows": len(data),
        "level_rows": len(levels),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
