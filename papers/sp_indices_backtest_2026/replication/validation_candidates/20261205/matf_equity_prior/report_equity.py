"""Render the matched MATF Equity-prior study. Argument: fit output directory."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from equity_prior import old, display
from report_matf import (
    BLUE,
    GREEN,
    MUTED,
    INK,
    NAMES,
    FOCUS,
    primary,
    page,
    save,
    label,
    lines,
    table,
    pct,
    beta,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def paired(months):
    rng = np.random.default_rng(20261205)
    samples = ((rng.integers(0, 130, (5000, 11, 1)) + np.arange(12)) % 130).reshape(
        5000, -1
    )[:, :130]
    rows = []
    for key, t in months[months.method.eq("family_block")].groupby(old.KEYS):
        t = t.sort_values("date")
        assert len(t) == 130
        y = t.excess_log_return
        den = (y - t.mean_only).pow(2).to_numpy()
        d = ((y - t.automatic_fitted).pow(2) - (y - t.fitted).pow(2)).to_numpy()
        a, b = np.quantile(
            100 * d[samples].sum(axis=1) / den[samples].sum(axis=1), [0.025, 0.975]
        )
        rows.append(
            dict(
                **dict(zip(old.KEYS, key)),
                r2_change_pp=100 * d.sum() / den.sum(),
                lo_pp=a,
                hi_pp=b,
            )
        )
    return pd.DataFrame(rows)


def first(pdf, main, last):
    f = page(
        1,
        "Global equity as the expert prior",
        "Rosaa production MATF   ·   11 factors   ·   2% issue margin   ·   Estimated six-month Nikkei replay with Treasury bill cash",
    )
    for j, key in enumerate(["medium_70", "accumulator_medium", "decumulator_medium"]):
        b = main[main.series.eq(key)].set_index("year")
        ax = f.add_axes((0.094 + 0.299 * j, 0.534, 0.24, 0.24))
        ax.set_title(
            ("BRC " if j == 0 else "") + NAMES[key],
            size=12,
            weight="bold",
            loc="left",
            color=INK,
        )
        for k, title, color, ls in [
            ("Equity", "Equity beta with expert prior", GREEN, "-"),
            ("automatic_equity", "Equity beta with automatic prior", BLUE, ":"),
            ("equity_prior", "Equity-only target", "#b8582a", "--"),
        ]:
            ax.plot(
                b.index,
                b[k],
                lw=2 if k != "equity_prior" else 1.5,
                c=color,
                ls=ls,
                label=title,
            )
        ax.set_xticks([2016, 2019, 2022, 2026])
        ax.tick_params(labelsize=8)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.margins(x=0.02, y=0.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        if j == 0:
            f.legend(
                *ax.get_legend_handles_labels(),
                bbox_to_anchor=(0.5, 0.46),
                loc="center",
                frameon=False,
                ncol=3,
                fontsize=9,
            )
    label(
        f,
        0.052,
        0.404,
        "Equity exposure for 2026 from the 30 December 2025 fit",
        12,
        weight="bold",
    )
    rows = []
    for key in FOCUS:
        r = last.loc[key]
        side = (
            "≥ " + beta(r.equity_lower)
            if r.equity_prior > 0
            else "≤ " + beta(r.equity_upper)
        )
        rows.append(
            [
                NAMES[key],
                beta(r.automatic_equity),
                beta(r.equity_prior),
                beta(r.equity_prior_se),
                side,
                beta(r.Equity),
                beta(r.implied_equity),
            ]
        )
    table(
        f,
        (0.052, 0.205, 0.896, 0.17),
        ["Index", "Auto β", "Target", "HAC SE", "Bound", "Expert β", "Implied β"],
        rows,
        [0.22, 0.13, 0.12, 0.12, 0.14, 0.13, 0.14],
        focus=(5,),
    )
    lines(
        f,
        0.167,
        [
            "Each year identifies when the coefficients apply. Global Equity is the sole named factor. Its target is the slope of the index’s",
            "excess returns on MATF Equity alone. The sign and a one-sided magnitude floor constrain the multifactor equity coefficient.",
            "Expert β and Auto β hold other factors fixed. Implied β projects the full fitted response onto Equity and includes the effect",
            "of correlated factors. For the 1× decumulator, the automatic selector also chose Equity throughout the sample.",
        ],
    )
    save(pdf, f)


def change(n):
    return "0.0" if abs(n) < 0.05 else f"{n:+.1f}"


def comparison(pdf, vals, controls, intervals):
    f = page(
        5,
        "Does naming Global Equity improve the fit?",
        "Held-out monthly excess log returns   ·   January 2016 to October 2026   ·   Estimated Nikkei scenario with Treasury bill cash",
    )
    label(
        f,
        0.052,
        0.781,
        "Out-of-sample R² against the lagged training mean",
        13,
        weight="bold",
    )
    rows = []
    for name in NAMES:
        r = vals.loc[(name, "family_block")]
        ci = intervals.loc[name]
        base = controls.loc[name, "oos_r2"]
        interval = (
            f"{change(ci.lo_pp)} to {change(ci.hi_pp)}"
            if abs(ci.lo_pp) + abs(ci.hi_pp) > 1e-8
            else "0.0"
        )
        rows.append(
            [
                NAMES[name],
                pct(r.oos_r2),
                pct(r.automatic_oos_r2),
                change(r.r2_change_pp),
                interval,
                pct(vals.loc[(name, "row_group"), "oos_r2"]),
                pct(base["no_prior"]),
                pct(base["wls_10"]),
            ]
        )
    table(
        f,
        (0.052, 0.34, 0.896, 0.414),
        [
            "Index",
            "Expert",
            "Auto",
            "Δ (pp)",
            "95% range (pp)",
            "Expert row",
            "No prior",
            "WLS 10",
        ],
        rows,
        [0.19, 0.102, 0.106, 0.096, 0.16, 0.126, 0.11, 0.11],
        focus=(1,),
        size=9.3,
    )
    lines(
        f,
        0.295,
        [
            "The expert and automatic models share the fixed-family penalty. The automatic prior chooses the factor with the highest",
            "one-factor R². Δ is expert minus automatic. The 95% range resamples the same held-out months in both models.",
            "Expert row uses the plain group penalty. No prior retains the family penalty and sign screen. WLS 10 is unpenalized",
            "weighted least squares on the ten eligible factors, with the same training dates and weights.",
        ],
    )
    label(
        f,
        0.052,
        0.145,
        "The prior has a larger effect on attribution than on held-out fit",
        11,
        weight="bold",
    )
    lines(
        f,
        0.11,
        [
            "The paired ranges include zero for every BRC and accumulator. Across the four BRCs, unpenalized WLS has higher R².",
            "For all three accumulators, removing the prior gives higher R². The decumulators already selected Equity in every fit.",
        ],
    )
    save(pdf, f)


def implications(pdf, scores, main, last, auto):
    f = page(
        6,
        "Where the prior matters",
        "Fixed-family regressions   ·   Capital earns Treasury bill returns unless indicated   ·   Risk attribution uses the same factor history",
    )
    label(f, 0.052, 0.781, "Who reaches the equity bound?", 12, weight="bold")
    rows = []
    for family, indices in old.FAMILIES.items():
        g = main.loc[main.series.isin(indices)]
        bound = g.equity_lower.fillna(g.equity_upper)
        at = (g.Equity - bound).abs() < 0.001
        rows.append(
            [
                family,
                f"{int(at.sum())} / {len(g)}",
                f"{int(at[g.year.eq(2026)].sum())} / {len(indices)}",
                f"{int(g.automatic_prior.ne('Equity').sum())} / {len(g)}",
            ]
        )
    table(
        f,
        (0.052, 0.60, 0.896, 0.148),
        [
            "Family",
            "Within 0.001 of bound",
            "Within 0.001 in 2026",
            "Auto prior differed",
        ],
        rows,
        [0.23, 0.27, 0.25, 0.25],
    )
    r = last.loc["medium_70"]
    a = auto.loc["medium_70"]
    lines(
        f,
        0.557,
        [
            f"For the 70% continuous BRC, the 2026 HY credit beta falls from {beta(a['Credit HY'])} to {beta(r['Credit HY'])} and IG rises from {beta(a['Credit IG'])} to {beta(r['Credit IG'])}.",
            f"Implied equity rises from {beta(a.implied_equity)} to {beta(r.implied_equity)}, above the equity-only slope of {beta(r.equity_prior)}. The floor limits how much of",
            "the shared movement in equities and credit the solver can attribute to other factors. The floor is a model constraint.",
        ],
    )
    label(
        f,
        0.052,
        0.433,
        "Held-out R² under different input and cash assumptions",
        12,
        weight="bold",
    )
    t = scores.query("composition=='individual' and method=='family_block'").set_index(
        ["series", "scenario", "basis", "period"]
    )
    cases = [
        ("baseline", "cash_backed", "all"),
        ("substitution_90d", "cash_backed", "all"),
        ("estimated_6m", "cash_backed", "all"),
        ("estimated_6m", "zero_carry", "all"),
        ("estimated_6m", "cash_backed", "full_120"),
        ("estimated_6m", "cash_backed", "no_reconstruction"),
    ]
    rows = []
    for name in FOCUS:
        rows.append([NAMES[name], *[pct(t.loc[(name, *c), "oos_r2"]) for c in cases]])
    table(
        f,
        (0.052, 0.221, 0.896, 0.18),
        [
            "Index",
            "Frozen",
            "90-day",
            "Est. 6M",
            "Zero cash yield",
            "Full window",
            "Skip recovery",
        ],
        rows,
        [0.20, 0.108, 0.108, 0.13, 0.16, 0.14, 0.154],
        focus=(3,),
    )
    s = t.loc[("medium_70", *cases[2])]
    lines(
        f,
        0.18,
        [
            "The last three columns use estimated inputs. Full window tests 70 months after 120 training months first became available.",
            "Skip recovery drops test returns with a reconstructed NAV at either endpoint. The 70% continuous BRC excludes five months.",
            f"In March 2020, that BRC’s excess log return was {s.worst_actual:.2%}, compared with {s.worst_fitted:.2%} implied by the fitted model. Neither",
            "endpoint required NAV reconstruction. Contract-level stress analysis remains important for barrier and doubling events.",
        ],
    )
    save(pdf, f)


def protocol(pdf, m):
    f = page(
        7,
        "How the expert prior enters each annual fit",
        "Rosaa production CMA settings   ·   MATF_CUSTOM   ·   FactorModels 0.6.1   ·   FactorLasso 1.1.0   ·   MOSEK 11.2.3",
    )
    sections = [
        (
            "Return coordinates and sources",
            [
                "Rosaa’s Equity factor tracks risk-targeted global equities. We use the 2 December 2026 MATF factor history and the archived",
                "2% issue-margin portfolios. The model uses factor log changes and log NAV changes over the same last shared monthly closes.",
                "We subtract log(1 + the opening USD rate × actual days / 365) from portfolio log returns. The cash-backed version earns BIL",
                "on idle capital. The annual SSPA management charge belongs only to the separate benchmark study.",
            ],
        ),
        (
            "Rolling window and family definitions",
            [
                "Require at least 60 responses. The first fit uses 62 months through December 2015. After 120 months the window rolls.",
                "The CMA weighting span is 120 months with monthly decay 119/121. Refit each December and freeze the coefficients and",
                "intercept for the next year. Fit the four BRCs and the two three-member accrual families separately. The window cap, fixed",
                "families and annual updates are study choices. October 2026 is the last full month.",
            ],
        ),
        (
            "Named prior and one-sided restriction",
            [
                "The Rosaa selector FactorPrior1 is Equity for every index. FactorPrior2 is blank. Each window estimates a weighted slope b",
                "with an intercept against Equity alone. Its Newey–West standard error s uses three Bartlett lags and a finite-sample correction.",
                "Set the equity penalty centre to b. Require sign(b) × equity beta ≥ max(0, |b| − s). This limits shrinkage toward zero.",
                "Positive targets enter as lower bounds and negative targets as upper bounds. The other ten penalty centres are zero.",
            ],
        ),
        (
            "Multifactor fit",
            [
                "Fit all 11 production coordinates to EWMA-demeaned returns. For each factor, penalize the L2 norm of the deviations from",
                "its prior across members of the fixed family. Use adaptive weights, group scale √family size, λ = 0.00001 and no L1 term.",
                "Conditional sign screening uses |t| ≥ 1 with date-robust HC1. The nonzero named prior takes precedence over the screen.",
                "Fx is exempt from automatic signs. Private Equity is fixed at zero. The decumulators can have negative equity exposure.",
            ],
        ),
        (
            "Evaluation and limits",
            [
                "R² compares squared errors using realized factors and last December’s coefficients with errors using the training EWMA mean.",
                "The paired ranges use 5,000 circular 12-month bootstrap draws and fixed fits. Historical factors may contain revisions.",
                f"All {m['verified_fm_solves']} FactorModels fits matched direct FactorLasso runs. We independently checked {m['verified_hac_targets']:,} slope targets, standard errors and bounds.",
                "Nikkei six-month expiries and forwards remain unverified. Separate flags record estimated inputs and reconstructed NAVs.",
            ],
        ),
    ]
    for j, (title, body) in enumerate(sections):
        y = 0.792 - j * 0.148
        label(f, 0.052, y, title, 11, GREEN, weight="bold")
        lines(f, y - 0.029, body, size=9.35, step=0.023)
    save(pdf, f)


def render(out):
    ref = Path(old.__file__).resolve().parent
    m = json.loads((out / "manifest.json").read_text())
    for name, expected in m["output_sha256"].items():
        assert old.digest(out / name) == expected
    assert old.digest(ref / "manifest.json") == m["sources"]["automatic_manifest"]
    scores = pd.read_csv(out / "validation.csv")
    auto_scores = (
        primary(pd.read_csv(ref / "validation.csv"))
        .query("period=='all'")
        .set_index(["series", "method"])
    )
    vals = primary(scores).query("period=='all'").set_index(["series", "method"])
    fits = pd.read_csv(out / "annual_betas.csv", parse_dates=["fit_date"])
    months = pd.read_parquet(out / "held_out_months.parquet")
    display.verify(fits, months, pd.read_parquet(ref / "monthly_factors.parquet"))
    comp = paired(months)
    comp.to_csv(out / "paired_r2.csv", index=False)
    ci = primary(comp).set_index("series")
    main = primary(fits).query("method=='family_block'").sort_values("holding_year")
    main = main.assign(year=main.holding_year)
    last = main[main.year.eq(2026)].set_index("series")
    auto = (
        primary(pd.read_csv(ref / "annual_betas.csv"))
        .query("method=='family_block' and fit_date=='2025-12-30'")
        .set_index("series")
    )
    name = "global_equity_prior.pdf"
    plt.rcParams["pdf.fonttype"] = 42
    with PdfPages(
        out / name,
        metadata={"Title": "Rolling MATF betas with Global Equity as the expert prior"},
    ) as pdf:
        first(pdf, main, last)
        display.maps(pdf, main, last, vals)
        comparison(pdf, vals, auto_scores, ci)
        implications(pdf, scores, main, last, auto)
        protocol(pdf, m)
    m["report_code_sha256"] = old.digest(Path(__file__))
    m["bound_binding_csv_tolerance"] = 1e-5
    for file in [name, "paired_r2.csv"]:
        m["output_sha256"][file] = old.digest(out / file)
    (out / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
