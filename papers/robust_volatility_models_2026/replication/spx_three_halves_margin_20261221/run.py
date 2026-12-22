"""Render and verify the 3/2 direct-c calibration study for the nine SPX surfaces."""

from __future__ import annotations
from enum import Enum
import argparse
from time import perf_counter

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from .fit import HERE, NAME, MAIN, TEST, MARGINS, hf, check, read, write, location, legacy, utc
from .historical_check import key, read_frame
from .compare import LABELS, verify_hashes

PLOT = HERE / "moment_sensitivity.png"
REPORT = HERE / "REPORT.md"
MANIFEST = HERE / "run_record.json"
A, B = key(MAIN), key(TEST)
BASE = LABELS[0]
RECORDS = ["fit_record", "comparison_record", "history_checks", "boundary_checks", "price_checks"]


def csv(name):
    return read_frame(HERE / (name + ".csv"))


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    )


def figure(estimate, opt, means):
    ink, gray, teal, copper, light = "#193752", "#536979", "#007967", "#B84D24", "#DAE4EA"
    fig, axs = plt.subplots(
        1, 3, figsize=(14.4, 4.8), gridspec_kw={"width_ratios": [1.0, 0.93, 1.3]}
    )
    fig.subplots_adjust(left=0.07, right=0.972, top=0.704, bottom=0.235, wspace=0.57)
    fig.text(
        0.032,
        0.91,
        "SPX   /   The cost of a finite-moment margin in the 3/2 model",
        color=ink,
        size=16,
        weight="bold",
    )
    fig.text(
        0.032,
        0.836,
        "Nine SPX dates, June 2022 to July 2026     •     735 option quotes     •     Each change is measured from the 0.75 historical level ceiling",
        color=gray,
        size=10.5,
    )
    for ax, title in zip(
        axs,
        ["Historical score change", "Dispersion of variance", "Change in option RMSE"],
        strict=True,
    ):
        ax.set_title(title, fontsize=12, pad=14, color=ink, weight="bold", loc="left")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5, labelsize=9.5, colors=gray)
        ax.set_axisbelow(True)
    ax = axs[0]
    ax.grid(axis="y", color=light)
    ax.axhline(0, color=gray, lw=0.8)
    for i, (method, col) in enumerate([(B, teal), (A, copper)]):
        for k, s in enumerate(["P only, ", ""]):
            v = estimate.loc[s + method, "log_gain"]
            x = k + (2 * i - 1) * 0.18
            ax.bar(x, v, width=0.32, color=col)
            ax.text(
                x,
                v + (1.0 if v > 0 else -1.0),
                f"{v:+.2f}",
                va="bottom" if v > 0 else "top",
                ha="center",
                fontsize=9.5,
                color=col,
                fontweight="bold",
            )
    ax.set_ylim(-39, 10)
    ax.set_xticks([0, 1], ["Physical only", "Physical + VIX"])
    ax.set_ylabel("Mean log-score change", fontsize=9.5, color=gray)
    ax = axs[1]
    ax.grid(axis="y", color=light)
    for i, (method, col) in enumerate([(BASE, ink), (B, teal), (A, copper)]):
        v = means.loc[method, "cv_variance"]
        ax.bar(i, v, 0.62, color=col)
        ax.text(i, v + 0.55, f"{v:.2f}", fontsize=10, fontweight="bold", color=col, ha="center")
    ax.set_ylim(0, 26)
    ax.set_xticks([0, 1, 2], ["Old", "2.01", "2.05"])
    ax.set_ylabel("Mean CV of variance under Q", fontsize=9.5, color=gray)
    ax = axs[2]
    ax.grid(axis="x", color=light)
    ax.axvline(0, lw=1.0, color=gray)
    for method, col, marker in [(B, teal, "o"), (A, copper, "D")]:
        rows = opt[opt.case == method].sort_values("date")
        ax.plot(
            rows.delta_rmse_pp,
            np.arange(9),
            ls="none",
            marker=marker,
            color=col,
            ms=6,
            mec=col,
            mfc="white" if marker == "o" else col,
            mew=1.4,
            label=method,
        )
    ax.set_xlim(-0.005, 0.05)
    ax.set_yticks(range(9), pd.to_datetime(rows.date).dt.strftime("%b %Y"))
    ax.set_ylim(8.6, -0.6)
    ax.set_xlabel("Volatility points     •     higher is worse", color=gray, fontsize=9.5)
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.021, 0.013),
        frameon=False,
        fontsize=10,
        handletextpad=0.25,
        columnspacing=1.2,
    )
    fig.text(
        0.265,
        0.055,
        "The coefficient of variation (CV) is the stationary standard deviation divided by the stationary mean.",
        fontsize=9.5,
        color=gray,
    )
    fig.savefig(PLOT, dpi=155, facecolor="white")
    plt.close(fig)


def render(records):
    hm = csv("history_means").set_index("case")
    history = csv("history_comparison")
    opt = csv("options")
    allmodels = csv("model_summary")
    model = allmodels[allmodels.model == NAME]
    spx = model[model.scope == "SPX"].set_index("case")
    panel = model[model.scope == "All"].set_index("case")
    initial = csv("fixed_prices")
    boundary = csv("option_boundary")
    slopes = csv("boundary_scores")
    rankings = csv("rankings")
    reference = rankings.pivot(index=["market", "model"], columns="case", values="rank_rmse_pp")
    check(reference.nunique(axis=1).max() == 1, "Review changed ranks")
    check(len(boundary) == len(initial) == 18 and len(opt) == 45, "Fit count")
    check((slopes[["c_total", "cQ_total"]] < 0).all().all(), "Historical one-sided sensitivities")
    check(
        history[history.case.isin([A, B])][["c_bind", "map_bind"]].all().all(),
        "Historical margin flags",
    )
    check((history["rank"] == 5).all(), "Historical ranks")
    new = opt[opt.margin > 0]
    summary = opt.groupby("case").mean(numeric_only=True)
    stages = initial.merge(
        new[["margin", "market", "rmse_pp"]], on=["margin", "market"], validate="one_to_one"
    )
    stages["refit"] = stages.rmse_pp - stages.apply_floor
    stages.to_csv(HERE / "option_steps.csv", index=False)
    stage = stages.groupby("margin").mean(numeric_only=True)
    close = boundary[boundary.market != "SPX 2022-09-30"]
    away = boundary[boundary.market == "SPX 2022-09-30"]
    check((close.fit_alpha - 2 - close.margin).abs().max() < 2e-5, "Boundary gap")
    check(
        (close.d_rmse_dc > 0).all() and (away.d_rmse_dc < 0).all(), "Option directional derivatives"
    )
    check(set(new[new.delta_rmse_pp < 0].date) == {"2022-09-30"}, "Dates improved")
    two = [read(location(d, l, "history")) for l in legacy.cases() for d in MARGINS]
    rows = opt.pivot(index="date", columns="case", values="rmse_pp")
    rank = opt[opt.case == BASE].set_index("date").rank_rmse_pp
    figure(hm, opt, summary)
    numerical = records["fit_record"]
    lines = [
        "# SPX 3/2 model with a direct drift coefficient and a moment margin",
        "21 December 2026 · Sensitivity study for *What Is a Robust Stochastic Volatility Model?*",
        f"**The margin limits tail risk in the stationary distribution. The data still favour the boundary.** Both historical coefficients reach their lower bounds on all nine dates. The pricing fit is at or very near the margin on eight of nine dates. Mean option RMSE rises from {spx.loc[BASE].rmse_pp:.4f} to {spx.loc[B].rmse_pp:.4f} points at a 2.01 shape floor and {spx.loc[A].rmse_pp:.4f} at 2.05. All seven-model RMSE ranks are unchanged.",
        "![Historical score, stationary dispersion and option error](moment_sensitivity.png)",
        "## Model and constraints",
        r"""For $dV=(aV-cV^2)dt+\nu V^{3/2}dZ$, the stationary variance has an inverse-gamma distribution with shape $\alpha=2+2c/\nu^2$ and scale $2a/\nu^2$. The second moment of $V$ is finite if $\alpha>2$. For a specified margin $\delta$ the constraint is

$$
c\geq \frac{\delta\nu^2}{2},\qquad
\frac{E[V^2]}{E[V]^2}=1+\frac{1}{\alpha-2}\leq 1+\frac{1}{\delta}.
$$

The main run uses $\delta=0.05$, limiting this ratio to 21. The sensitivity uses $\delta=0.01$, limiting it to 101. These are modelling choices. The earlier level cap gave no uniform shape margin across volatility loadings. The stationary RMS volatility is $\sqrt{a/(c+\nu^2/2)}$.""",
        r"""The historical filter fits $c_P$ and a separate $c_Q$ in the VIX mapping, with shared $a,\nu,\rho$. For each option surface the historical $a$ is fixed while $V_0,c_Q,\rho,\nu$ are calibrated anew. The VIX mapping coefficient does not carry over to the surface. In pricing the lower bound also enforces $c_Q\geq\rho\nu-\nu^2/2$. The optimiser searches nonnegative distances above the floors. Saved vectors use native $c$ units. The implied level $\sqrt{a/c}$ is a derived quantity.""",
        "The 21 initial observations update the filter. Each pre-date sample uses its own median VIX in decimal units for initialisation. The original level-dependent initialisation gives the same post-warm-up scores to numerical precision. The old historical level box was removed. For the option fits the former upper level of 5 was removed and the remote lower level of 0.01 retained as an upper bound on c. Other parameter bounds and the two initialisation rules are unchanged, with infeasible starts projected into the new domain.",
        "## Historical results",
        "Each row averages the nine expanding histories. Score changes are differences in total log score per history versus the 0.75 run. The samples overlap. The physical-only controls retain the old VIX-map floor of 0.000001. They are used only to identify the source of the score change.",
        table(
            [
                "Rule",
                "a",
                "Physical c",
                "VIX c",
                "ν",
                "ρ",
                "RMS vol.",
                "Physical α",
                "Score change",
            ],
            [
                [
                    k,
                    f"{r.a:.4f}",
                    f"{r.c:.4f}",
                    f"{r.c_Q:.6f}",
                    f"{r.nu:.3f}",
                    f"{r.rho:.4f}",
                    f"{r.rms:.2%}",
                    f"{r.alpha:.5f}",
                    f"{r.log_gain:+.3f}",
                ]
                for k in LABELS + ["P only, " + B, "P only, " + A]
                for r in [hm.loc[k]]
            ],
        ),
        f"With a 2.05 floor on physical variance only, the score improves by {hm.loc['P only, ' + A].log_gain:.3f}. Adding the same floor to the VIX mapping costs {hm.loc['P only, ' + A].log_gain - hm.loc[A].log_gain:.3f} after re-estimation. At 2.01 this additional cost is {hm.loc['P only, ' + B].log_gain - hm.loc[B].log_gain:.3f}. The historical 3/2 model ranks fifth on each date throughout. Equality of the two estimated c values in the common-margin runs follows from both constraints binding.",
        table(
            ["Common floor", "Return", "RV given return", "VIX given both", "Net"],
            [
                [
                    k,
                    *[
                        f"{hm.loc[k, v]:+.3f}"
                        for v in ["return_gain", "rv_gain", "vix_gain", "log_gain"]
                    ],
                ]
                for k in [B, A]
            ],
        ),
        "This split follows the order of the daily predictive densities. Re-estimating the VIX mapping affects the next filtered state and therefore all three score components.",
        "## Option results",
        "The same 735 contracts span four expiries per surface, with absolute delta above 0.05. Black vega weights sum to one quarter within each expiry. The table averages date-level scores equally. The 38-surface calculation replaces only the nine SPX 3/2 rows. All other fits are held fixed.",
        table(
            [
                "Rule",
                "SPX RMSE",
                "Relative RMSE",
                "Bid–ask coverage",
                "SPX rank",
                "All 38 RMSE",
                "All 38 rank",
            ],
            [
                [
                    k,
                    f"{r.rmse_pp:.5f}",
                    f"{r.relative_pct:.3f}%",
                    f"{r.coverage_pct:.3f}%",
                    int(r.model_rank),
                    f"{panel.loc[k].rmse_pp:.5f}",
                    int(panel.loc[k].model_rank),
                ]
                for k in LABELS
                for r in [spx.loc[k]]
            ],
        ),
        table(
            [
                "Rule",
                "Mean pricing c",
                "Mean ν",
                "Mean ρ",
                "RMS vol.",
                "Mean CV of V",
                "Mean E[V²]",
            ],
            [
                [
                    k,
                    f"{r.c:.4f}",
                    f"{r.nu:.3f}",
                    f"{r.rho:.3f}",
                    f"{r.rms:.2%}",
                    f"{r.cv_variance:.3f}",
                    f"{r.second_moment:.5f}",
                ]
                for k in LABELS
                for r in [summary.loc[k]]
            ],
        ),
        "The only improved date is 30 September 2022, which remains the only 3/2 win on SPX. The model still wins three of the 38 surfaces. Each rank below is the 3/2 rank by vega-weighted RMSE among seven models.",
        table(
            ["Date", *LABELS, "Rank"],
            [
                [date, *[f"{r[k]:.5f}" for k in LABELS], int(rank.loc[date])]
                for date, r in rows.iterrows()
            ],
        ),
        "### Where the RMSE change enters",
        "Starting at the archived 0.75 fit, first change only a, holding the original pricing c fixed. Next increase c only as needed to meet the floor at the old loading. Finally refit all four pricing parameters. These intermediate errors describe that order of changes. Only the first and last columns are optimised fits.",
        table(
            ["Floor", "Original", "Update a", "Apply c floor", "Refit", "Net change"],
            [
                [
                    key(d),
                    *[f"{r[k]:.5f}" for k in ["original", "speed_only", "apply_floor", "rmse_pp"]],
                    f"{r.rmse_pp - r.original:+.5f}",
                ]
                for d in [TEST, MAIN]
                for r in [stage.loc[d]]
            ],
        ),
        "### Boundary and pricing checks",
        f"The strict shape tolerance of 0.0000001 flags {int(new[new.case == B].moment_bind.sum())} of nine option fits at 2.01 and {int(new[new.case == A].moment_bind.sum())} at 2.05. Eight dates at each floor fall within 0.00002 of that floor. Reoptimising the other three coordinates at exact equality changes RMSE by at most {close.change.abs().max():.6f} points on these dates. An increase in c of 0.01 then raises the loss in all 16 cases. September 2022 has an interior optimum at each margin. Forcing equality there costs {away.change.min():.5f} to {away.change.max():.5f} points.",
        f"All 18 new fits passed the option shape and martingale checks. The maximum IV differences against the finer Chebyshev grid and independent analytical prices are {new.grid_gap_pp.max():.7f} and {new.reference_gap_pp.max():.7f} points. The tolerance is 0.005. Both starts converged. The largest absolute difference in their final RMSEs is {new.start_gap.max():.6f} points. The tables retain the better of the two original starts for comparability. The separate exact-boundary fits are diagnostics.",
        f"Across the historical runs the largest daily score discrepancy against the original filter after warm-up is {max(r['max_daily_gap'] for r in two):.2g}. Doubling the map resolution changes total log score by at most {max(abs(r['fine_change']) for r in two):.4f}. The independent log-index check differs by at most {max(r['map_gap'] for r in two):.2g}. All {records['comparison_record']['checks']} coordinate and moment checks passed. All three archived panel summaries were reproduced.",
        "## Interpretation for the paper",
        "Use native c and state the desired second-moment ratio explicitly. Of the two common margins, 2.01 preserves more of the empirical fit. Use 2.05 when limiting the ratio to 21 is important. The estimates show sensitivity to a modelling restriction, with the largest historical cost arising in the VIX mapping. This SPX-only exercise leaves the ranking intact. A common-margin change to the full paper would also need the other assets rerun.",
        "## Replication",
        f"The [historical estimates](history_comparison.csv), [historical score sensitivities](boundary_scores.csv), [option fits](options.csv), [stepwise pricing comparison](option_steps.csv), [boundary refits](option_boundary.csv), [model scores](model_summary.csv) and [rankings](rankings.csv) are local outputs. The [record](run_record.json) contains hashes. The two main-margin runs used {numerical['workers']} pricing workers and took {numerical['seconds']['options']:.1f} seconds for the option stage. The [previous sensitivity](../spx_three_halves_level_20261221/REPORT.md), warm-up inputs, source data and package remain unchanged.",
        r"""From the repository root with the frozen inputs in place, the following PowerShell commands rebuild the comparison. Existing complete fits are reused after validation.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'C:\Python\StochVolModels312\Scripts\python.exe'
$m = 'papers.robust_volatility_models_2026.replication.spx_three_halves_margin_20261221'
& $py -B -m "$m.fit" all
& $py -B -m "$m.historical_check"
& $py -B -m "$m.fixed_prices"
& $py -B -m "$m.boundary"
& $py -B -m "$m.compare"
& $py -B -m "$m.run" report
& $py -B -m "$m.run" verify
~~~""",
    ]
    REPORT.write_text("\n\n".join(lines) + "\n", encoding="utf8")


class Locals(Enum):
    REPORT = "report"
    VERIFY = "verify"


def run_local(local=Locals.REPORT):
    start = perf_counter()
    if local == Locals.REPORT:
        records = {name: verify_hashes(HERE / (name + ".json")) for name in RECORDS}
        render(records)
        inputs = {}
        for rec in records.values():
            inputs.update(rec["inputs"])
        files = hf.digests(
            p
            for p in HERE.rglob("*")
            if p.is_file() and p != MANIFEST and p.suffix in {".md", ".json", ".csv", ".png"}
        )
        inputs = {k: v for k, v in inputs.items() if k not in files} | hf.digests(HERE.glob("*.py"))
        record = dict(
            created=utc(),
            margins=MARGINS,
            environment=records["fit_record"]["environment"],
            seconds={k: v.get("seconds") for k, v in records.items() if "seconds" in v}
            | dict(report=perf_counter() - start),
            inputs=inputs,
            outputs=files,
        )
        record["payload_sha256"] = hf.payload_hash(record)
        write(MANIFEST, record)
    rec = verify_hashes(MANIFEST)
    check(rec.pop("payload_sha256") == hf.payload_hash(rec), "Manifest payload")
    print(
        "Verified",
        len(rec["inputs"]),
        "input and script hashes and",
        len(rec["outputs"]),
        "output hashes",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=[s.value for s in Locals])
    run_local(Locals(cli.parse_args().command))
