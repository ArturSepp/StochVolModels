"""Check the annual fits and draw the rolling MATF research report."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from rolling_matf import FACTORS, FAMILIES, KEYS, digest, weights

INK = "#172f45"
GREEN = "#006c69"
RED = "#a84036"
BLUE = "#2469a2"
MUTED = "#465c6c"
NAMES = dict(
    zip(
        sum(FAMILIES.values(), []),
        [
            "60% continuous",
            "70% continuous",
            "80% continuous",
            "70% at maturity",
            "Accumulator 0.5×",
            "Accumulator 1×",
            "Accumulator 1.5×",
            "Decumulator 0.5×",
            "Decumulator 1×",
            "Decumulator 1.5×",
        ],
        strict=True,
    )
)
FOCUS = ["medium_70", "maturity_70", "accumulator_medium", "decumulator_medium"]
METHODS = ["family_block", "row_group", "no_prior", "equity_only", "wls_10", "wls_11"]


def primary(d):
    return d[
        (d.scenario == "estimated_6m")
        & (d.composition == "individual")
        & (d.basis == "cash_backed")
    ]


def verify(betas, months, factors):
    join = KEYS + ["method", "fit_date"]
    z = months.merge(betas[join + ["monthly_alpha", *FACTORS]], on=join, validate="m:1")
    assert len(z) == len(months) and (z.date.dt.year == z.fit_date.dt.year + 1).all()
    values = factors.loc[z.date, FACTORS].to_numpy()
    fitted = z.monthly_alpha.to_numpy() + np.einsum(
        "ij,ij->i", values, z[FACTORS].to_numpy()
    )
    delta = float(np.max(abs(fitted - z.fitted)))
    assert delta < 1e-12
    assert betas.query("method=='family_block'")["Private Equity"].eq(0).all()
    return delta


def paired_intervals(months):
    # Resample aligned errors in one-year circular blocks, preserving common shocks.
    rng = np.random.default_rng(20261205)
    starts = rng.integers(0, 130, size=(5000, 11, 1))
    samples = ((starts + np.arange(12)) % 130).reshape(5000, -1)[:, :130]
    rows = []
    for name, g in primary(months).groupby("series"):
        common = g[g.method == "family_block"].set_index("date").sort_index()
        assert len(common) == 130
        sse = g.assign(err=(g.excess_log_return - g.fitted) ** 2).pivot(
            index="date", columns="method", values="err"
        )
        denom = (common.excess_log_return - common.mean_only).pow(2).to_numpy()
        assert common.index.equals(sse.index)
        for other in METHODS[1:]:
            diff = (sse[other] - sse.family_block).to_numpy()
            q = np.quantile(
                diff[samples].sum(axis=1) / denom[samples].sum(axis=1), [0.025, 0.975]
            )
            rows.append(
                dict(
                    series=name,
                    comparator=other,
                    r2_difference=diff.sum() / denom.sum(),
                    lo=q[0],
                    hi=q[1],
                )
            )
    return pd.DataFrame(rows)


def label(f, x, y, msg, size=10, color=INK, **kw):
    f.text(x, y, msg, size=size, color=color, **kw)


def lines(f, y, items, size=9.6, step=0.028, x=0.052):
    for i, item in enumerate(items):
        label(f, x, y - i * step, item, size, MUTED)


def page(n, title, sub):
    f = plt.figure(figsize=(12, 8.5), facecolor="white")
    label(
        f, 0.052, 0.95, "STRUCTURED-PRODUCT INDICES   /   MATF", 9, GREEN, weight="bold"
    )
    label(f, 0.948, 0.95, "USD   /   5 DEC 2026", 9, MUTED, ha="right")
    label(f, 0.052, 0.89, title, 21, weight="bold")
    label(f, 0.052, 0.85, sub, 10, MUTED)
    label(
        f,
        0.052,
        0.034,
        "Rosaa production factors   ·   Structured-product research simulations",
        8,
        MUTED,
    )
    label(f, 0.948, 0.034, f"{n}  /  7", 8, MUTED, ha="right")
    return f


def save(pdf, f):
    pdf.savefig(f)
    plt.close(f)


def table(f, box, headers, rows, widths, focus=(), size=9.5):
    ax = f.add_axes(box)
    ax.axis("off")
    tbl = ax.table(
        colLabels=headers, cellText=rows, colWidths=widths, bbox=[0, 0, 1, 1]
    )
    tbl.auto_set_font_size(False)
    for (i, j), c in tbl.get_celld().items():
        c.set_facecolor(
            INK
            if not i
            else "#d8ede9"
            if j in focus
            else "#ecf2f4"
            if i % 2
            else "#f7f9fa"
        )
        c.set_edgecolor("white")
        c.PAD = 0.05
        c.set_linewidth(0.6)
        c.get_text().set(
            ha="left" if not j else "right",
            weight="bold" if not i or j in focus else "normal",
            size=size,
            color=INK if i else "white",
        )


def beta(v):
    return f"{0 if abs(v) < 0.0005 else v:.3f}"


def pct(v):
    return f"{v:.1%}"


def exposure(pdf, main, last, val, cor):
    f = page(
        1,
        "Credit factors absorb much of the measured equity exposure",
        "Estimated six-month Nikkei inputs   ·   2% issue margin   ·   Treasury bill return on idle cash   ·   Years show when each fit applies",
    )
    for j, key in enumerate(["medium_70", "accumulator_medium", "decumulator_medium"]):
        b = main[main.series == key].set_index("year")
        ax = f.add_axes((0.09 + 0.299 * j, 0.537, 0.24, 0.228))
        ax.set_title(
            ("BRC " if j == 0 else "") + NAMES[key],
            size=12,
            color=INK,
            loc="left",
            weight="bold",
        )
        for name, title, c, ls in [
            ("Equity", "Partial equity beta", BLUE, "-"),
            ("implied_equity", "Implied equity beta", GREEN, "-"),
            ("marginal_equity", "Equity-only beta", RED, "--"),
        ]:
            ax.plot(b.index, b[name], color=c, label=title, lw=1.85, ls=ls)
        ax.axhline(0, lw=0.6, c=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xticks([2016, 2019, 2022, 2026])
        ax.set_xlim(2015.9, 2026.1)
        ax.grid(axis="y", alpha=0.22)
        if j == 0:
            f.legend(
                *ax.get_legend_handles_labels(),
                ncol=3,
                loc="center",
                bbox_to_anchor=(0.5, 0.467),
                fontsize=9,
                frameon=False,
            )
    label(
        f,
        0.052,
        0.411,
        "Betas for 2026 from the 30 December 2025 fit",
        12,
        weight="bold",
    )
    rows = []
    for key in FOCUS:
        r = last.loc[key]
        rows.append(
            [
                NAMES[key],
                beta(r.Equity),
                beta(r["Credit IG"]),
                beta(r["Credit HY"]),
                beta(r.implied_equity),
                beta(r.marginal_equity),
                pct(val.loc[(key, "family_block"), "oos_r2"]),
            ]
        )
    table(
        f,
        (0.052, 0.214, 0.896, 0.172),
        [
            "Index",
            "Equity",
            "Credit IG",
            "Credit HY",
            "Implied equity",
            "Equity only",
            "OOS R²",
        ],
        rows,
        [0.21, 0.11, 0.12, 0.12, 0.16, 0.15, 0.13],
        focus=(4,),
    )
    lines(
        f,
        0.175,
        [
            "A partial beta measures a 1% factor move holding the other factors fixed. Implied equity projects the entire fitted return onto MATF",
            "Equity using training-window covariances. Equity only uses the observed strategy return in a one-factor regression.",
            f"In the latest fit, Equity correlates {cor.loc['Equity', 'Credit IG']:.2f} with IG and {cor.loc['Equity', 'Credit HY']:.2f} with HY. Credit loadings capture shared market risk.",
            "Out-of-sample (OOS) R² covers 130 monthly returns from January 2016 to October 2026. Page 5 compares estimators.",
        ],
    )
    save(pdf, f)


def maps(pdf, main, last, val):
    cmap = LinearSegmentedColormap.from_list("beta", [RED, "#f0f4f6", GREEN])
    brief = [
        "Equity",
        "Rates",
        "Credit IG",
        "Credit HY",
        "Credit EM",
        "Carry FX",
        "Inflation",
        "Commodities",
        "Private Equity",
        "Rates Vol",
        "Fx",
    ]
    for pg, (family, members) in enumerate(FAMILIES.items(), 2):
        f = page(
            pg,
            f"{family} betas by holding year",
            "Estimated six-month Nikkei inputs   ·   Treasury bill cash   ·   Each column uses the previous December fit, held fixed for the year",
        )
        for j, key in enumerate(members):
            z = main[main.series == key].set_index("year")[FACTORS].T
            left = 0.142 + 0.461 * (j % 2)
            bottom = 0.492 - 0.362 * (j // 2)
            ax = f.add_axes((left, bottom, 0.345, 0.275))
            ax.imshow(z.to_numpy(), vmin=-0.6, vmax=0.6, cmap=cmap, aspect="auto")
            ax.set_title(NAMES[key], loc="left", color=INK, size=11, weight="bold")
            ax.set_xticks(np.arange(11), z.columns, fontsize=7)
            ax.set_yticks(np.arange(11), brief, fontsize=7.5)
            ax.tick_params(length=0, pad=4)
            for edge in ax.spines.values():
                edge.set_visible(False)
            for (row, col), v in np.ndenumerate(z.to_numpy()):
                if abs(v) >= 0.005:
                    ax.text(
                        col,
                        row,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if abs(v) > 0.47 else "#0e2130",
                        fontsize=7,
                    )
        if len(members) == 3:
            label(f, 0.525, 0.401, "Exposure by scheduled notional", 11, weight="bold")
            rows = []
            for key in members:
                r = last.loc[key]
                t = val.loc[(key, "family_block")]
                rows.append(
                    [
                        NAMES[key].split()[-1],
                        beta(r.implied_equity),
                        pct(t.actual_vol),
                        pct(t.oos_r2),
                    ]
                )
            table(
                f,
                (0.525, 0.217, 0.415, 0.155),
                ["Tier", "Implied equity", "Ann. vol.", "OOS R²"],
                rows,
                [0.15, 0.34, 0.26, 0.25],
                size=9,
            )
            lines(
                f,
                0.181,
                [
                    "Implied equity uses the 2026 fit. Realized excess-return",
                    "volatility and R² use all 130 held-out months.",
                ],
                size=9,
                x=0.525,
            )
        label(
            f,
            0.052,
            0.072,
            "Teal is positive and red is negative. Color saturates at ±0.60. Blank cells have |β| < 0.005. Private Equity is fixed at zero.",
            9,
            MUTED,
        )
        save(pdf, f)


def validation(pdf, v, full, intervals):
    f = page(
        5,
        "How well did the fixed betas explain the following year?",
        "Held-out excess returns   ·   130 months from January 2016 to October 2026   ·   Estimated Nikkei scenario with Treasury bill cash",
    )
    label(f, 0.052, 0.782, "Out-of-sample R² by estimator", 13, weight="bold")
    rows = []
    for key in NAMES:
        r = v.loc[(key, "family_block")]
        rows.append(
            [
                NAMES[key],
                *[pct(v.loc[(key, method), "oos_r2"]) for method in METHODS],
                pct(full.loc[key, "oos_r2"]),
                pct(r.annualized_rmse),
            ]
        )
    table(
        f,
        (0.052, 0.348, 0.896, 0.401),
        [
            "Index",
            "Family",
            "Row",
            "No prior",
            "Equity",
            "WLS 10",
            "WLS 11",
            "120 mo.",
            "RMSE",
        ],
        rows,
        [0.184, 0.10, 0.093, 0.112, 0.099, 0.105, 0.105, 0.11, 0.092],
        focus=(1,),
        size=9.2,
    )
    lines(
        f,
        0.303,
        [
            "Family uses a shared penalty for each factor within the product family. Row uses FactorLasso’s plain group mode. No prior",
            "removes the automatic prior from the family fit. Equity uses just the Equity factor. The unpenalized weighted least squares",
            "(WLS) controls use ten factors excluding Private Equity or all eleven. Every method uses the same samples and decay.",
            "The last two columns show family R² after a full 120-month window became available (70 test months) and family annualized",
            "root mean square error over all 130 months. R² measures the reduction in squared error versus a lagged training mean.",
        ],
    )
    r = intervals.loc[("accumulator_medium", "no_prior")]
    lines(
        f,
        0.135,
        [
            f"For the 1× accumulator, removing the prior raised R² by {-100 * r.r2_difference:.1f} percentage points (paired 95% range {-100 * r.hi:.1f} to {-100 * r.lo:.1f}).",
            "Family shrinkage has no consistent advantage over the row penalty. Unpenalized WLS fits the continuous 70% BRC better",
            "on this sample. These comparisons describe sensitivity to the estimator and use a single historical sequence.",
        ],
    )
    save(pdf, f)


def sensitivities(pdf, all_scores, val, all_fits, last, intervals, cor):
    f = page(
        6,
        "Input quality, unstable loadings and large monthly errors",
        "Matched estimation dates and 2% issue margin throughout   ·   Main results use the estimated six-month scenario and Treasury bill cash",
    )
    label(
        f,
        0.052,
        0.789,
        "Out-of-sample R² across input and cash assumptions",
        12,
        weight="bold",
    )
    z = all_scores.query(
        "method=='family_block' and composition=='individual'"
    ).set_index(["series", "scenario", "basis", "period"])
    cases = [
        ("baseline", "cash_backed", "all"),
        ("substitution_90d", "cash_backed", "all"),
        ("estimated_6m", "cash_backed", "all"),
        ("estimated_6m", "zero_carry", "all"),
        ("estimated_6m", "cash_backed", "no_reconstruction"),
    ]
    rows = []
    for key in FOCUS:
        r = val.loc[(key, "family_block")]
        rows.append(
            [
                NAMES[key],
                *[pct(z.loc[(key, *case), "oos_r2"]) for case in cases],
                f"{r.recovered_pairs} / 130",
            ]
        )
    table(
        f,
        (0.052, 0.576, 0.896, 0.183),
        [
            "Index",
            "Frozen",
            "90-day",
            "Est. 6M",
            "Zero cash yield",
            "Skip recovery",
            "Flagged pairs",
        ],
        rows,
        [0.215, 0.106, 0.107, 0.117, 0.16, 0.15, 0.145],
        focus=(3,),
    )
    lines(
        f,
        0.538,
        [
            "The last three columns use estimated inputs. Skip recovery drops test months with a reconstructed opening or closing NAV,",
            "keeping the same fitted coefficients. All four estimated portfolios had 129 pairs with an estimated quote at an endpoint and",
            "130 with a contract issued on an estimate. The frozen and 90-day BRCs held about 26% in cash on average at month openings.",
        ],
    )
    label(
        f,
        0.052,
        0.413,
        "A stable equity projection can conceal changes in credit attribution",
        12,
        weight="bold",
    )
    b = all_fits[all_fits.year == 2026].set_index(["series", "method"])
    r = b.loc[("medium_70", "no_prior")]
    main = last.loc["medium_70"]
    lines(
        f,
        0.373,
        [
            f"In the latest fit, IG and HY credit have weighted correlation {cor.loc['Credit IG', 'Credit HY']:.3f}. For the 70% continuous BRC, turning off the automatic",
            f"prior changes HY beta from {beta(main['Credit HY'])} to {beta(r['Credit HY'])} and IG from {beta(main['Credit IG'])} to {beta(r['Credit IG'])}. Implied equity moves from {beta(main.implied_equity)} to {beta(r.implied_equity)}.",
            "Use the full factor covariance to assess market risk. The notes’ payoffs reference equity indices, and the regression assigns",
            "shared variation to correlated credit factors. Individual credit coefficients are particularly sensitive to the chosen prior.",
        ],
    )
    label(
        f,
        0.052,
        0.218,
        "The linear model understated the March 2020 loss",
        12,
        weight="bold",
    )
    r = val.loc[("medium_70", "family_block")]
    ci = intervals.loc[("medium_70", "equity_only")]
    lines(
        f,
        0.182,
        [
            f"In March 2020, the 70% continuous BRC lost {abs(r.worst_actual):.2%} in excess log return. The model implied {r.worst_fitted:.2%} with the December 2019 betas.",
            f"Across all months, its R² lead over the equity-only fit was {100 * ci.r2_difference:.1f} points (paired 95% range {100 * ci.lo:+.1f} to {100 * ci.hi:+.1f} points).",
            "The ranges resample paired monthly squared errors in 5,000 circular 12-month block draws. Fits remain fixed. Use the",
            "contract replay to measure losses around knock-ins, knock-outs and doubled fixings.",
        ],
    )
    save(pdf, f)


def methodology(pdf, receipt):
    f = page(
        7,
        "Annual regression protocol",
        "Rosaa production CMA specification   ·   FactorModels 0.6.1   ·   FactorLasso 1.1.0   ·   MOSEK 11.2.3",
    )
    paragraphs = [
        (
            "Responses and currency",
            [
                "Each strategy includes a 2% margin on new issues. Idle capital earns the BIL Treasury bill return in the main fit. The response",
                "is the log NAV change less log(1 + opening USD rate × elapsed days / 365). QIS supplies the Rosaa opening cash convention.",
                "This measures return above cash. The BRC coupon already embeds funding. The separate SSPA index fee applies only to",
                "benchmark comparisons. Accumulation and decumulation are standalone cash-settled strategies, with no equity holding.",
            ],
        ),
        (
            "Factors and measurement dates",
            [
                "Rosaa’s MATF_CUSTOM contains 11 factor indices. We use their log changes in published units, including the dollar index (Fx),",
                "FX carry and long rates volatility. Equity is a risk-targeted global equity factor. The last shared close in each complete month",
                "aligns both legs. The first anchor is 29 October 2010. The last observation is 30 October 2026. November is incomplete.",
                "Historical prices come from the 2 December 2026 factor file. Earlier factor levels may contain revisions or backfills.",
            ],
        ),
        (
            "Annual schedule and weighting",
            [
                "Re-estimate on the last shared December close and freeze intercept and slopes through the next December. Require 60 months",
                "and retain at most 120. The first fit has 62 returns in December 2015. The first full window ends in December 2020.",
                "The production 120-month EWMA span gives a monthly decay of 119/121, a 41.6-month half-life and 91.4 effective observations",
                "at 120 months. The hard lookback and annual schedule are study choices. Production CMA ordinarily updates quarterly.",
            ],
        ),
        (
            "Family penalty and constraints",
            [
                "For each fixed family, minimize mean EWMA squared loss per response plus a penalty for each factor’s vector of deviations",
                "from the prior across family members. Use the L2 norm, group weight √family size, adaptive weights, λ = 0.00001 and zero L1.",
                "Each index’s strongest one-factor weighted R² sets its slope prior. Conditional family signs use date-robust HC1 and |t| ≥ 1.",
                "A nonzero prior can override that screen. Fx is exempt. Private Equity is fixed at zero. Long-only restrictions are off.",
            ],
        ),
        (
            "Validation and interpretation",
            [
                "Model return equals the fitted intercept plus frozen slopes times realized monthly factors. This tests exposure attribution.",
                "OOS R² = 1 − model squared error / lagged EWMA-mean squared error, summed across test months. RMSE scales by √12.",
                f"All {receipt['verified_fm_solves']} FactorModels fits were checked against direct FactorLasso estimates. Quote and NAV recovery flags are independent.",
                "The six-month Nikkei expiry and forward are unverified. Closely related tiers and overlapping fits limit independent evidence.",
            ],
        ),
    ]
    for j, (title, body) in enumerate(paragraphs):
        y = 0.792 - j * 0.148
        label(f, 0.052, y, title, 11, GREEN, weight="bold")
        lines(f, y - 0.029, body, size=9.4, step=0.023)
    save(pdf, f)


def main(out):
    receipt = json.loads((out / "manifest.json").read_text())
    assert digest(Path(__file__).with_name("rolling_matf.py")) == receipt["code_sha256"]
    for name, expected in receipt["output_sha256"].items():
        assert digest(out / name) == expected
    all_fits = pd.read_csv(out / "annual_betas.csv", parse_dates=["fit_date"])
    all_scores = pd.read_csv(out / "validation.csv")
    months = pd.read_parquet(out / "held_out_months.parquet")
    factors = pd.read_parquet(out / "monthly_factors.parquet")
    delta = verify(all_fits, months, factors)
    fits = primary(all_fits).copy()
    fits["year"] = fits.fit_date.dt.year + 1
    fixed = fits[fits.method == "family_block"].sort_values("year")
    last = fixed[fixed.year == 2026].set_index("series")
    test = primary(all_scores)
    val = test[test.period == "all"].set_index(["series", "method"])
    full = test[
        (test.period == "full_120") & (test.method == "family_block")
    ].set_index("series")
    assert full.months.eq(70).all()
    scores = paired_intervals(months)
    scores.to_csv(out / "paired_r2.csv", index=False)
    intervals = scores.set_index(["series", "comparator"])
    latest = factors.loc["2016":"2025", FACTORS]
    cov = np.cov(latest.T, aweights=weights(len(latest)))
    sd = np.sqrt(np.diag(cov))
    cor = pd.DataFrame(cov / sd / sd[:, None], columns=FACTORS, index=FACTORS)
    np.testing.assert_allclose(
        last[FACTORS].to_numpy() @ cov[:, 0] / cov[0, 0],
        last.implied_equity,
        atol=1e-12,
    )
    name = "annual_matf_betas.pdf"
    plt.rcParams["pdf.fonttype"] = 42
    with PdfPages(
        out / name,
        metadata={"Title": "Rolling MATF betas for USD structured-product indices"},
    ) as pdf:
        exposure(pdf, fixed, last, val, cor)
        maps(pdf, fixed, last, val)
        validation(pdf, val, full, intervals)
        sensitivities(pdf, all_scores, val, fits, last, intervals, cor)
        methodology(pdf, receipt)
    receipt["report_code_sha256"] = digest(Path(__file__))
    receipt["max_held_out_projection_error"] = delta
    receipt["held_out_rows"] = len(months)
    for file in [name, "paired_r2.csv"]:
        receipt["output_sha256"][file] = digest(out / file)
    (out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
